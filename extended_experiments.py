"""Run predeclared independent baselines and development-only sensitivity studies."""
"""	训练和评价补充基线；执行输入长度、学习率、Dropout、正类权重与阈值规则实验"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from baselines import metrics, split_development, threshold_for_fpr
from comparison_models import NEURAL_BASELINES, SequenceBaseline
from experiment import BUDGETS
from mstf import MSTF
from opssat import FEATURES, FILES, ROOT, load_opssat
from preprocessing import SegmentPreprocessor


@dataclass(frozen=True)
class Setting:
    name: str = "reference"
    factor: str = "reference"
    value: str = "reference"
    length: int = 128
    learning_rate: float = .001
    dropout: float = .2
    positive_weight: float = None


def settings():
    baseline = Setting()
    items = [baseline]
    for factor, values in [("length", (256, 512)), ("learning_rate", (.0001, .0005)),
                           ("dropout", (.1, .3)), ("positive_weight", (1., 2., 4., 6.))]:
        for value in values:
            items.append(replace(baseline, name=f"{factor}_{value:g}", factor=factor,
                                 value=str(value), **{factor: value}))
    return items


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def train(kind, setting, inputs, labels, fit_rows, seed, device, epochs, progress):
    torch.manual_seed(seed)
    tensors = tuple(torch.from_numpy(value) for value in inputs)
    target = torch.from_numpy(labels.astype(np.float32))
    loader = DataLoader(TensorDataset(tensors[0][fit_rows], tensors[1][fit_rows], target[fit_rows]),
                        batch_size=64, shuffle=True)
    model = (MSTF(len(FEATURES), "mstf", dropout=setting.dropout) if kind == "mstf"
             else SequenceBaseline(kind, setting.dropout)).to(device)
    fit_labels = labels[fit_rows]
    ratio = (fit_labels == 0).sum() / fit_labels.sum() if setting.positive_weight is None else setting.positive_weight
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio], device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=setting.learning_rate, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history = []
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        loss_total = 0.
        for sequence, statistics, targets in loader:
            if time.perf_counter() - started > 900:
                raise TimeoutError(f"Training exceeded 15 minutes: {kind}, {setting.name}, seed={seed}")
            optimizer.zero_grad(set_to_none=True)
            logits = model(sequence.to(device), statistics.to(device))
            loss = loss_function(logits, targets.to(device))
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss: {kind}, {setting.name}, seed={seed}")
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach()) * len(targets)
        scheduler.step()
        history.append({"epoch": epoch + 1, "loss": loss_total / len(fit_rows)})
        progress(epoch + 1, history[-1]["loss"])
    model.eval()
    if device == "cuda": torch.cuda.synchronize()
    return model, history, time.perf_counter() - started, float(ratio)


def score_model(model, inputs, rows, device):
    scores = []
    with torch.no_grad():
        for start in range(0, len(rows), 128):
            indices = rows[start:start + 128]
            values = [torch.from_numpy(value[indices]).to(device) for value in inputs]
            scores.append(model(*values).cpu().numpy())
    result = np.concatenate(scores)
    if not np.isfinite(result).all(): raise ValueError("Non-finite inference scores")
    return result


def summarize(output):
    frames = []
    for stage in ("validation", "test"):
        paths = [path for path in sorted((output / "runs").glob(f"*/{stage}_metrics.csv"))
                 if not path.parent.name.startswith("mstf_") and (path.parent / "complete.json").exists()]
        if not paths: continue
        frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
        destination = output / stage
        destination.mkdir(exist_ok=True)
        frame.to_csv(destination / "metrics.csv", index=False)
        scored = [path.parent / f"{stage}_predictions.csv" for path in paths]
        pd.concat([pd.read_csv(path) for path in scored], ignore_index=True).to_csv(destination / "predictions.csv", index=False)
        grouped = frame.groupby(["model", "budget"])[["fpr", "recall", "average_precision", "f0_5"]].agg(["mean", "std"])
        grouped.columns = ["_".join(column) for column in grouped.columns]
        grouped.to_csv(destination / "summary.csv")
        frames.append(frame.assign(stage=stage))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def evaluate_scores(kind, seed, stage, frame, calibration, cal_scores, scores, parameters, run_dir, extra):
    results, predictions = [], []
    for budget in BUDGETS:
        threshold = threshold_for_fpr(calibration.anomaly.to_numpy(), cal_scores, budget)
        results.append({"model":kind, "seed":seed, "budget":budget, "parameters":parameters,
                        "calibration_fpr":float((cal_scores[calibration.anomaly.eq(0)] > threshold).mean()),
                        **metrics(frame.anomaly.to_numpy(), scores, threshold), **extra})
        predictions.append(frame[["channel", "anomaly"]].assign(model=kind, seed=seed, budget=budget,
                           score=scores, alert=(scores > threshold).astype(int)))
    pd.DataFrame(results).to_csv(run_dir / f"{stage}_metrics.csv", index=False)
    pd.concat(predictions).to_csv(run_dir / f"{stage}_predictions.csv", index_label="segment")
    return results


def unconstrained_threshold(labels, scores, beta):
    candidates = np.r_[np.nextafter(scores.min(), -np.inf), np.unique(scores)]
    best, chosen = (-1., -1, -1), None
    positive = labels == 1
    for threshold in candidates:
        alerts = scores > threshold
        tp = int((alerts & positive).sum()); fp = int((alerts & ~positive).sum())
        denominator = beta ** 2 * positive.sum() + tp + fp
        fscore = (1 + beta ** 2) * tp / denominator if denominator else 0.
        rank = (fscore, tp, -fp)
        if rank > best: best, chosen = rank, float(threshold)
    return chosen


def threshold_study(seed, calibration, validation, cal_scores, scores, run_dir):
    labels = calibration.anomaly.to_numpy()
    choices = [("default", 0.)]  # The network emits logits, so probability 0.5 means logit 0.
    choices += [("calibration_f1", unconstrained_threshold(labels, cal_scores, 1.)),
                ("calibration_f0_5", unconstrained_threshold(labels, cal_scores, .5))]
    choices += [(f"fpr_{budget:g}", threshold_for_fpr(labels, cal_scores, budget)) for budget in BUDGETS]
    pd.DataFrame([{"seed":seed, "policy":policy,
                   "calibration_fpr":float((cal_scores[labels == 0] > threshold).mean()),
                   **metrics(validation.anomaly.to_numpy(), scores, threshold)}
                  for policy, threshold in choices]).to_csv(run_dir / "threshold_metrics.csv", index=False)


def sensitivity_summary(output):
    paths = [path for path in sorted((output / "runs").glob("mstf_*/validation_metrics.csv"))
             if (path.parent / "complete.json").exists()]
    if not paths: return
    frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    frame.to_csv(output / "sensitivity_metrics.csv", index=False)
    cols = ["configuration", "factor", "value", "budget"]
    summary = frame.groupby(cols, dropna=False)[["fpr", "recall", "average_precision", "f0_5"]].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.reset_index().to_csv(output / "sensitivity_summary.csv", index=False)
    thresholds = sorted((output / "runs").glob("mstf_reference_*/threshold_metrics.csv"))
    if thresholds:
        pd.concat([pd.read_csv(path) for path in thresholds]).to_csv(output / "threshold_metrics.csv", index=False)
    current = frame[frame.budget.eq(.05)]
    reference = current[current.configuration.eq("reference")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    for axis, factor in zip(axes.ravel(), ("length", "learning_rate", "dropout", "positive_weight")):
        selected = pd.concat([reference, current[current.factor.eq(factor)]])
        means = selected.groupby(factor)[["recall", "fpr"]].agg(["mean", "std"]).sort_index()
        x = np.arange(len(means))
        axis.errorbar(x, 100 * means.recall["mean"], yerr=100 * means.recall["std"],
                      color="#307e95", marker="o", capsize=3, label="Recall")
        axis.errorbar(x, 100 * means.fpr["mean"], yerr=100 * means.fpr["std"],
                      color="#b9845e", marker="s", capsize=3, label="False-positive rate")
        axis.set_xticks(x, [f"{value:g}" for value in means.index])
        axis.set(xlabel=factor.replace("_", " "), ylabel="Validation (%)", ylim=(-3, 103))
        axis.grid(alpha=.15); axis.legend(frameon=False, fontsize=8)
    fig.suptitle("MSTF-AD one-factor sensitivity / 3 seeds / 5% calibration budget")
    fig.savefig(output / "sensitivity.png", dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/extended")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    parser.add_argument("--mode", choices=("all", "baselines", "sensitivity"), default="all")
    args = parser.parse_args()
    if args.epochs <= 0 or len(args.seeds) != len(set(args.seeds)): parser.error("Use positive epochs and distinct seeds")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    import sklearn
    import xgboost
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"schema":1, "seeds":args.seeds, "epochs":args.epochs, "device":args.device,
            "split_seed":42, "baselines":["xgboost", *NEURAL_BASELINES],
            "settings":[asdict(item) for item in settings()], "budgets":BUDGETS,
            "protocol":"Fit preprocessing on fitting split only; select thresholds on calibration. Sensitivity and threshold studies evaluate development validation only. Fixed new baselines evaluate both validation and official test; no test-based selection.",
            "xgboost":{"n_estimators":200,"max_depth":3,"learning_rate":.05,"subsample":.9,"colsample_bytree":.9,"reg_lambda":1.,"tree_method":"hist","n_jobs":3,"scale_pos_weight":"fit class ratio"},
            "training":{"batch_size":64,"optimizer":"AdamW","weight_decay":.0001,"scheduler":"CosineAnnealingLR","checkpoint":"last epoch; no early stopping"},
            "architecture":{"cnn":"Conv(4,32,k7)-GN-GELU-Conv(32,48,k5)-GN-GELU-Conv(48,48,k3)-GELU; masked mean/max; MLP(96,48,1)",
                            "lstm":"2-layer unidirectional LSTM, hidden 48; masked mean/max; MLP(96,48,1)",
                            "tcn":"4 causal residual blocks, width 32, two kernel-3 convolutions/block, dilations 1/2/4/8; masked mean/max; MLP(64,48,1)",
                            "transformer":"4-to-48 projection; sinusoidal positions; 2 encoder layers, 4 heads, FFN 96; gap key mask; masked mean/max; MLP(96,48,1)"},
            "per_neural_run_timeout_seconds":900,
            "dataset_md5":FILES,
            "source_sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                             ("extended_experiments.py","comparison_models.py","mstf.py","preprocessing.py","sequences.py","baselines.py")},
            "versions":{"torch":torch.__version__,"numpy":np.__version__,"pandas":pd.__version__,
                        "sklearn":sklearn.__version__,"xgboost":xgboost.__version__,"cuda":torch.version.cuda}}
    plan_path = args.out / "plan.json"
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if {key:value for key,value in existing.items() if key != "created_utc"} != json.loads(json.dumps(plan, default=str)):
            raise ValueError("Existing plan differs. Use a new output directory instead of mixing protocols.")
    else:
        write_json(plan_path, dict(plan, created_utc=datetime.now(timezone.utc).isoformat()))
    features, raw = load_opssat()
    fit, calibration, validation = split_development(features[features.train.eq(1)], 42)
    test = features[features.train.eq(0)]
    assert set(fit.index).isdisjoint(calibration.index) and set(calibration.index).isdisjoint(validation.index)
    pd.concat([frame[["channel","anomaly"]].assign(split=name) for name,frame in
               (("fit",fit),("calibration",calibration),("validation",validation),("test",test))]).sort_index().to_csv(args.out / "split.csv")
    cached = {}
    def inputs_for(length):
        if length not in cached: cached[length] = SegmentPreprocessor(length).fit(fit,raw).transform(features,raw)
        return cached[length]
    jobs = []
    if args.mode in {"all","baselines"}: jobs += [(model,Setting()) for model in ("xgboost",*NEURAL_BASELINES)]
    if args.mode in {"all","sensitivity"}: jobs += [("mstf",setting) for setting in settings()]
    for kind,setting in jobs:
        for seed in args.seeds:
            run = args.out / "runs" / f"{kind}_{setting.name}_{seed}"
            if (run / "complete.json").exists():
                print(f"Reuse {run.name}",flush=True); continue
            run.mkdir(parents=True,exist_ok=True)
            def progress(epoch, loss):
                write_json(args.out / "progress.json", {"run":run.name,"epoch":epoch,"epochs":args.epochs,
                          "loss":loss,"heartbeat_utc":datetime.now(timezone.utc).isoformat()})
            progress(0, None)
            began=time.perf_counter()
            if kind == "xgboost":
                from xgboost import XGBClassifier
                ratio=float(fit.anomaly.eq(0).sum()/fit.anomaly.eq(1).sum())
                parameters=dict(plan["xgboost"],random_state=seed,scale_pos_weight=ratio,
                                objective="binary:logistic",eval_metric="logloss")
                model=XGBClassifier(**parameters).fit(fit[FEATURES],fit.anomaly)
                model.save_model(run / "weights.ubj")
                cal_scores=model.predict_proba(calibration[FEATURES])[:,1]
                scores={stage:model.predict_proba(frame[FEATURES])[:,1] for stage,frame in (("validation",validation),("test",test))}
                n_parameters=None; duration=time.perf_counter()-began; history=[]
            else:
                inputs=inputs_for(setting.length)
                model,history,duration,ratio=train(kind,setting,inputs,features.anomaly.to_numpy(),
                    features.index.get_indexer(fit.index),seed,args.device,args.epochs,progress)
                torch.save({key:value.cpu() for key,value in model.state_dict().items()},run / "weights.pt")
                n_parameters=sum(p.numel() for p in model.parameters())
                cal_scores=score_model(model,inputs,features.index.get_indexer(calibration.index),args.device)
                frames=(("validation",validation),) if kind=="mstf" else (("validation",validation),("test",test))
                scores={stage:score_model(model,inputs,features.index.get_indexer(frame.index),args.device) for stage,frame in frames}
            extra={"configuration":setting.name,"factor":setting.factor,"value":setting.value,
                   "length":setting.length,"learning_rate":setting.learning_rate,"dropout":setting.dropout,
                   "positive_weight":ratio,"training_seconds":duration}
            for stage,values in scores.items():
                frame=validation if stage=="validation" else test
                rows=evaluate_scores(kind,seed,stage,frame,calibration,cal_scores,values,n_parameters,run,extra)
                print(f"{run.name} {stage}: recall={rows[1]['recall']:.4f} FPR={rows[1]['fpr']:.4f} AP={rows[1]['average_precision']:.4f} time={duration:.1f}s",flush=True)
            calibration[["channel","anomaly"]].assign(score=cal_scores).to_csv(run / "calibration_scores.csv")
            if kind=="mstf" and setting.name=="reference": threshold_study(seed,calibration,validation,cal_scores,scores["validation"],run)
            pd.DataFrame(history).to_csv(run / "training_loss.csv",index=False)
            write_json(run / "complete.json",dict(model=kind,seed=seed,setting=asdict(setting),parameters=n_parameters,
                        positive_weight=ratio,training_seconds=duration,finished_utc=datetime.now(timezone.utc).isoformat()))
            if kind!="xgboost": del model; torch.cuda.empty_cache() if args.device=="cuda" else None
            # Publish only completed runs, so interrupted runs cannot enter displayed summaries.
    summarize(args.out)
    sensitivity_summary(args.out)
    write_json(args.out / "progress.json", {"status":"complete","heartbeat_utc":datetime.now(timezone.utc).isoformat()})
    print("Completed all requested runs",flush=True)


if __name__ == "__main__": main()
