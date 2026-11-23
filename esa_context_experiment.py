"""Paired 2x2 context ablations retaining raw ESA evidence, with three seeds."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import hashlib
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from esa_audit import CALIBRATION_START, TEST_START, ESA_DATA
from esa_adaptation import save_json
from esa_context_data import load_context_grid, make_context, feature_groups
from esa_context_evaluation import evaluate_run, summarize
from esa_context_model import ContextMSTF, ContextTransform, context_mask
from esa_experiment import FEATURES, load_channel, window_features, window_tensors
from opssat import ROOT


OUT = ROOT / "outputs/esa_context"
SOURCE = ROOT / "outputs/esa_input_adaptation"
SEEDS = (42, 43, 44)
MODES = {"none": (), "long_history": ("long_history",), "cross_channel": ("cross_channel",),
         "full": ("long_history", "cross_channel")}
EPOCHS = 20


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def heartbeat(**values):
    save_json(OUT / "progress.json", dict(**values, heartbeat_utc=datetime.now(timezone.utc).isoformat()))


def source_directory(stage, channel):
    return SOURCE / stage / channel


def verify_source(stage, channel):
    directory = source_directory(stage, channel)
    manifest = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Source cache changed: {directory}/{name}")
    return manifest


def register(device, grid):
    sources = ["esa_context_experiment.py", "esa_context_data.py", "esa_context_model.py", "esa_context_evaluation.py",
               "esa_experiment.py", "esa_rolling.py", "esa_input_adaptation.py", "mstf.py"]
    parents = [source_directory("development", "channel_41")]
    parents += [source_directory("replay", f"channel_{number}") for number in range(41, 47)]
    plan = dict(schema=1, modes=MODES, seeds=SEEDS, epochs=EPOCHS, device=device, tf32=False,
        primary=dict(model="full", policy="fixed", budget=.001),
        secondary=dict(policies=["fixed", "rolling_quantile", "rolling_median_shift"], budgets=[.001, .005, .01]),
        context="104 columns: own past24h/7d history (14), other five channels current and past summaries (90). Target current and deviation absent.",
        preprocessing="Fit-only context median and p90-p10 scale, SD fallback then1; clip[-20,20]; append missing masks. Disabled groups zero values AND masks.",
        sampling="Reuse exact prior post-365d-warmup fitting examples; all modes/seeds share timestamps and labels.",
        architecture="Original raw temporal/statistical MSTF evidence + context adjustment initialized to zero; raw-head auxiliary BCE .1; adjustment multiplier .5.",
        training=dict(batch_size=256, lr=.001, weight_decay=.0001, scheduler="cosine20", gradient_clip=5.,
                      positive_weight="min(20, fitting negative/positive ratio)", checkpoint="final epoch; no evaluation-based stopping"),
        classical_controls="linear_none/full: same raw-statistic/context information, LogisticRegression C=.1, max_iter1000, same positive weight, one deterministic fit seed42",
        evaluation="Standard event recall unchanged. Also predeclared low-background diagnostic: preceding24h ordinary-normal>=144bins and alarm fraction<=.01.",
        promotion="Primary full must lose no none-fixed event for every seed, reduce mean FPR and false episodes, not increase mean rare hits. Engineering gate additionally retains all std-rolling events and no higher alarm/rare burden.",
        scope="Sequential exploratory development plus replay on previously inspected ESA Mission1, not untouched external validation. Three seeds are not independent missions.",
        development=dict(channel=41, fit_end="2005-01-01", calibration_end="2005-05-01", evaluation_end="2006-10-01"),
        replay=dict(channels=list(range(41, 47)), fit_end="2006-10-01", calibration_end="2007-01-01"),
        source_sha256={name: digest(ROOT / name) for name in sources},
        parent_manifests={str(path.relative_to(ROOT)): digest(path / "complete.json") for path in parents},
        grid_fingerprint=hashlib.sha256(pd.util.hash_pandas_object(grid, index=True).to_numpy().tobytes()).hexdigest())
    path = OUT / "plan.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8")); previous.pop("created_utc", None)
        if previous != json.loads(json.dumps(plan)):
            raise ValueError("Context protocol changed; use a separate output directory")
    else:
        save_json(path, dict(plan, created_utc=datetime.now(timezone.utc).isoformat()))


def prepare(stage, channel, grid):
    manifest = verify_source(stage, channel)
    source = source_directory(stage, channel)
    training = pd.read_parquet(source / "fitting_examples.parquet")
    calibration = pd.read_parquet(source / "calibration.parquet")
    test = pd.read_parquet(source / "evaluation.parquet")
    events = pd.read_parquet(source / "events.parquet")
    fit_end = pd.Timestamp(manifest["fit_end"]); cal_end = pd.Timestamp(manifest["calibration_end"])
    end = pd.Timestamp(manifest["evaluation_end"])
    raw = load_channel(ESA_DATA, channel)
    partitions = (raw[raw.index < fit_end], raw[(raw.index >= fit_end) & (raw.index < cal_end)],
                  raw[(raw.index >= cal_end) & (raw.index < end)])
    # Annotations here reproduce the original benchmark's communication-gap
    # masking and labels only; context itself is built from unlabelled values.
    from esa_audit import load_events
    annotations = load_events(ESA_DATA); annotations = annotations[annotations.Channel.eq(channel)]
    bins = []
    for index, (values, boundary) in enumerate(zip(partitions, (fit_end, cal_end, end))):
        frame, binned = window_features(values, annotations); frame = frame[frame.index < boundary]
        expected = (training, calibration, test)[index]
        pd.testing.assert_frame_equal(frame.loc[expected.index, expected.columns], expected)
        bins.append(binned)
    del partitions, raw
    targets = training.index.append(calibration.index).append(test.index)
    context = make_context(grid, targets, channel).astype(np.float32)
    if not context.index.equals(targets) or context.columns.duplicated().any():
        raise ValueError("Context membership or schema mismatch")
    columns = list(context.columns); groups = feature_groups(channel)
    context_mask(np.ones((1, 2*len(columns))), columns, groups, MODES["full"])
    transform = ContextTransform().fit(context.loc[training.index].to_numpy())
    nominal = training.loc[~training.anomaly, "last"]
    scale = float(nominal.quantile(.75)-nominal.quantile(.25)) or float(nominal.std())
    if scale <= 0:
        raise ValueError("Zero raw training scale")
    statistics = QuantileTransformer(n_quantiles=min(256, len(training)), output_distribution="normal", random_state=42)
    statistics.fit(training[FEATURES].fillna(0))
    pre = dict(scaling=(float(nominal.median()), scale), statistics=statistics,
               context_transform=transform, context_columns=columns, feature_groups=groups)
    sequence, stat = window_tensors(training, bins[0], pre["scaling"], statistics)
    train_context = torch.from_numpy(transform.transform(context.loc[training.index].to_numpy()))
    return training, calibration, test, events, bins, context, pre, (sequence, stat, train_context)


def group_mask(pre, mode):
    return context_mask(np.ones((1, 2*len(pre["context_columns"])), dtype=np.float32),
                        pre["context_columns"], pre["feature_groups"], MODES[mode])[0]


def train_model(inputs, labels, mask, seed, device, run):
    torch.manual_seed(seed)
    model = ContextMSTF(inputs[2].shape[1]).to(device)
    generator = torch.Generator().manual_seed(seed+17)
    loader = DataLoader(TensorDataset(inputs[0], inputs[1], inputs[2]*torch.from_numpy(mask),
                                     torch.tensor(labels, dtype=torch.float32)),
                        batch_size=256, shuffle=True, generator=generator)
    torch.manual_seed(seed+10000)
    weight = min(20., float((len(labels)-labels.sum())/labels.sum()))
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    history = []; started = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train(); total = raw_total = 0.
        for sequence, statistics, context, y in loader:
            if time.perf_counter()-started > 1800:
                raise TimeoutError("Context fit exceeded 30 minutes")
            optimizer.zero_grad(set_to_none=True)
            logits, raw = model(sequence.to(device), statistics.to(device), context.to(device), return_raw=True)
            main_loss = loss_function(logits, y.to(device)); raw_loss = loss_function(raw, y.to(device))
            loss = main_loss+.1*raw_loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite context loss")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += float(main_loss.detach())*len(y); raw_total += float(raw_loss.detach())*len(y)
        scheduler.step(); history.append(dict(epoch=epoch+1, main_loss=total/len(labels), raw_loss=raw_total/len(labels)))
        heartbeat(stage="training", run=run, epoch=epoch+1, epochs=EPOCHS)
    return model.eval(), history, time.perf_counter()-started


def score(model, frame, bins, context, pre, mask, device, run, linear=False):
    chunks = []; started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(frame), 4096):
            selected = frame.iloc[start:start+4096]
            c = pre["context_transform"].transform(context.loc[selected.index].to_numpy())*mask
            if linear:
                stat = pre["statistics"].transform(selected[FEATURES].fillna(0))
                with threadpool_limits(limits=3):
                    values = model.decision_function(np.concatenate([stat, c], axis=1))
            else:
                sequence, stat = window_tensors(selected, bins, pre["scaling"], pre["statistics"])
                values = model(sequence.to(device), stat.to(device), torch.from_numpy(c).to(device)).cpu().numpy()
            chunks.append(values)
            if start % (32*4096) == 0:
                heartbeat(stage="inference", run=run, windows=start, total=len(frame))
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite context predictions")
    return result, time.perf_counter()-started


def valid_completion(directory):
    path = directory / "complete.json"
    if not path.exists():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Context output changed: {directory}/{name}")
    return True


def run_channel(stage, channel, grid, device):
    base = OUT / stage / channel; base.mkdir(parents=True, exist_ok=True)
    specs = [(mode, seed, False) for seed in SEEDS for mode in MODES]
    specs += [("linear_none", 42, True), ("linear_full", 42, True)]
    if all(valid_completion(base / f"{mode}_{seed}") for mode, seed, _ in specs):
        return
    heartbeat(stage="preparing_context", run=f"{stage}/{channel}")
    training, calibration, test, events, bins, context, pre, inputs = prepare(stage, channel, grid)
    (base / "preprocessing.pkl").write_bytes(pickle.dumps(pre))
    save_json(base / "membership.json", dict(source=str(source_directory(stage, channel).relative_to(ROOT)),
        source_manifest_sha256=digest(source_directory(stage, channel) / "complete.json"),
        fit_count=len(training), calibration_count=len(calibration), evaluation_count=len(test),
        fit_max=training.index.max(), calibration_max=calibration.index.max(), evaluation_min=test.index.min(),
        context_columns=pre["context_columns"], feature_groups=pre["feature_groups"],
        context_target_value_excluded=True, context_fitting_uses_labels=False))
    for mode, seed, linear in specs:
        directory = base / f"{mode}_{seed}"
        if valid_completion(directory):
            continue
        directory.mkdir(parents=True, exist_ok=True)
        info_mode = mode.removeprefix("linear_") if linear else mode
        mask = group_mask(pre, info_mode)
        run = f"{stage}/{channel}/{mode}_{seed}"
        if linear:
            started = time.perf_counter()
            weight = min(20., float((len(training)-training.anomaly.sum())/training.anomaly.sum()))
            model = LogisticRegression(C=.1, max_iter=1000, class_weight={0: 1., 1: weight}, random_state=42)
            with threadpool_limits(limits=3):
                model.fit(np.concatenate([inputs[1].numpy(), inputs[2].numpy()*mask], axis=1), training.anomaly)
            training_seconds = time.perf_counter()-started
            (directory / "model.pkl").write_bytes(pickle.dumps(model)); parameters = model.coef_.size+model.intercept_.size
        else:
            model, history, training_seconds = train_model(inputs, training.anomaly.to_numpy(), mask, seed, device, run)
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, directory / "weights.pt")
            pd.DataFrame(history).to_csv(directory / "training_loss.csv", index=False)
            parameters = sum(p.numel() for p in model.parameters())
        cal_scores, cal_seconds = score(model, calibration, bins[1], context, pre, mask, device, run, linear)
        test_scores, test_seconds = score(model, test, bins[2], context, pre, mask, device, run, linear)
        np.savez_compressed(directory / "scores.npz", calibration=cal_scores, evaluation=test_scores)
        rows = evaluate_run(directory, calibration, test, events, cal_scores, test_scores, mode, seed)
        save_json(directory / "cost.json", dict(parameters=int(parameters), training_seconds=training_seconds,
            calibration_inference_seconds=cal_seconds, evaluation_inference_seconds=test_seconds, device="cpu" if linear else device))
        files = [path.name for path in directory.iterdir() if path.is_file()]
        save_json(directory / "complete.json", dict(model=mode, seed=seed, stage=stage, channel=channel,
            sha256={name: digest(directory / name) for name in files}))
        current = rows[rows.policy.eq("fixed") & rows.budget.eq(.001)].iloc[0]
        print(f"{run}: hit={current.anomaly_hit}/{current.anomaly_events} FPR={current.window_fpr:.5f} false/day={current.false_episodes_per_valid_day:.4f}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


def aggregate():
    metrics, events, backgrounds, costs = [], [], [], []
    for number in range(41, 47):
        channel = f"channel_{number}"
        for path in sorted((OUT / "replay" / channel).glob("*/complete.json")):
            directory = path.parent
            if not valid_completion(directory):
                raise ValueError("Incomplete context run")
            for name, collection in (("policy_metrics.csv", metrics), ("event_predictions.csv", events), ("event_background.csv", backgrounds)):
                collection.append(pd.read_csv(directory / name).assign(channel=channel))
            tags = json.loads(path.read_text(encoding="utf-8"))
            cost = json.loads((directory / "cost.json").read_text(encoding="utf-8"))
            costs.append(dict(model=tags["model"], seed=tags["seed"], channel=channel, **cost))
    frame, matched, background = pd.concat(metrics), pd.concat(events), pd.concat(backgrounds)
    mission, unique, unique_background = summarize(frame, matched, background)
    frame.to_csv(OUT / "channel_metrics.csv", index=False)
    matched.to_csv(OUT / "channel_event_predictions.csv", index=False)
    background.to_csv(OUT / "event_background.csv", index=False)
    mission.to_csv(OUT / "mission_metrics.csv", index=False)
    unique.to_csv(OUT / "unique_events.csv", index=False)
    unique_background.to_csv(OUT / "unique_background_events.csv", index=False)
    pd.DataFrame(costs).to_csv(OUT / "costs.csv", index=False)
    print(mission[mission.policy.eq("fixed") & mission.budget.eq(.001)].round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "development", "replay"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    grid, provenance = load_context_grid(ROOT / "outputs/esa_adaptation/replay")
    register(args.device, grid); save_json(OUT / "source_provenance.json", provenance)
    if args.stage in ("all", "development"):
        run_channel("development", "channel_41", grid, args.device)
        save_json(OUT / "development_decision.json", dict(primary="full", parameters_changed=False,
            selection="Primary fixed before development. All four cells retained, no official-replay selection.",
            complete_runs=14))
    if args.stage in ("all", "replay"):
        if not (OUT / "development_decision.json").exists():
            raise ValueError("Complete development before replay")
        for number in range(41, 47):
            run_channel("replay", f"channel_{number}", grid, args.device)
        aggregate()
    heartbeat(status="complete", stage=args.stage)


if __name__ == "__main__":
    main()
