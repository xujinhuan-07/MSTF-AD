"""Export a calibrated OPSSAT-AD model and predict labeled benchmark segments."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from baselines import metrics, split_development, threshold_for_fpr
from experiment import BUDGETS, train_network
from mstf import MSTF
from opssat import DATA, FEATURES, FILES, ROOT, load_opssat
from preprocessing import SegmentPreprocessor


ARTIFACT = ROOT / "outputs" / "demo_model"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_model(output, data_dir, device):
    if (output / "manifest.json").exists():
        raise ValueError(f"{output} already contains an exported model. Choose a new --model path.")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    features, raw = load_opssat(data_dir)
    fit, calibration, validation = split_development(features[features["train"].eq(1)], 42)
    preprocessor = SegmentPreprocessor(128).fit(fit, raw)
    inputs = preprocessor.transform(features, raw)
    labels = features["anomaly"].to_numpy()
    args = SimpleNamespace(device=device, epochs=30)
    model = train_network("mstf", inputs, labels, features.index.get_indexer(fit.index), 42, args)
    # Calibrate on the same CPU inference path used by the demo and command line.
    model = model.cpu()
    with torch.no_grad():
        scores = model(*(torch.from_numpy(value) for value in inputs)).numpy()
    cal_scores = scores[features.index.get_indexer(calibration.index)]
    thresholds = {str(budget): threshold_for_fpr(calibration["anomaly"], cal_scores, budget)
                  for budget in BUDGETS}
    test = features[features["train"].eq(0)]
    test_scores = scores[features.index.get_indexer(test.index)]
    output.mkdir(parents=True, exist_ok=True)
    # A completed manifest is written after the model, transforms, and evaluation.
    with TemporaryDirectory(prefix="export-", dir=output) as directory:
        temporary = Path(directory)
        preprocessor.save(temporary / "preprocessing.npz")
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()},
                   temporary / "weights.pt")
        rows = [{
            "budget": budget, **metrics(test["anomaly"], test_scores, thresholds[str(budget)])
        } for budget in BUDGETS]
        pd.DataFrame(rows).to_csv(temporary / "test_metrics.csv", index=False)
        test[["channel", "anomaly"]].assign(score=test_scores).to_csv(
            temporary / "test_predictions.csv"
        )
        assignment = pd.concat([frame[["channel", "anomaly"]].assign(split=name)
                                for name, frame in [("fit", fit), ("calibration", calibration),
                                                    ("validation", validation)]])
        assignment.sort_index().to_csv(temporary / "development_split.csv")
        manifest = {
            "format_version": 1, "variant": "mstf", "seed": 42, "split_seed": 42,
            "length": 128, "epochs": 30, "n_fit": len(fit), "n_calibration": len(calibration),
            "score_type": "logit", "alarm_rule": "score > threshold",
            "feature_names": FEATURES, "thresholds": thresholds, "dataset_md5": FILES,
            "training_device": device, "inference_device": "cpu",
            "torch_version": torch.__version__, "numpy_version": np.__version__,
            "files": {p.name: sha256(p) for p in temporary.iterdir()},
        }
        for path in temporary.iterdir():
            path.replace(output / path.name)
        manifest_path = output / "manifest.json"
        draft = output / "manifest.json.tmp"
        draft.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        draft.replace(manifest_path)
    print(pd.DataFrame(rows)[["budget", "fp", "tp", "fpr", "recall"]].to_string(index=False))


def load_model(directory=ARTIFACT):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format_version"] != 1 or manifest["feature_names"] != FEATURES:
        raise ValueError("The model artifact has an unsupported input format")
    for name, checksum in manifest["files"].items():
        if name != Path(name).name or sha256(directory / name) != checksum:
            raise ValueError(f"The exported artifact failed its checksum check: {name}")
    preprocessor = SegmentPreprocessor.load(directory / "preprocessing.npz")
    model = MSTF(len(FEATURES), manifest["variant"])
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    model.load_state_dict(torch.load(directory / "weights.pt", **options))
    model.eval()
    return model, preprocessor, manifest


def predict_segments(bundle, features, raw, budget=.05):
    model, preprocessor, manifest = bundle
    try:
        threshold = manifest["thresholds"][str(float(budget))]
    except KeyError as error:
        raise ValueError("Use one of the exported calibration budgets") from error
    sequence, statistics = preprocessor.transform(features, raw)
    with torch.no_grad():
        logits = model(torch.from_numpy(sequence), torch.from_numpy(statistics))
    return features[["channel"]].assign(score=logits.numpy(), threshold=threshold,
                                       alert=(logits.numpy() > threshold).astype(int))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ARTIFACT)
    parser.add_argument("--data", type=Path, default=DATA)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("export")
    exporter.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    predictor = commands.add_parser("segment")
    predictor.add_argument("segment", type=int)
    predictor.add_argument("--budget", type=float, choices=BUDGETS, default=.05)
    args = parser.parse_args()
    if args.command == "export":
        export_model(args.model, args.data, args.device)
    else:
        features, raw = load_opssat(args.data)
        if args.segment not in features.index:
            parser.error(f"Unknown segment {args.segment}")
        result = predict_segments(load_model(args.model), features.loc[[args.segment]],
                                  raw[raw["segment"].eq(args.segment)], args.budget)
        print(result.to_json(orient="index", force_ascii=False, indent=2))


if __name__ == "__main__":
    main()
