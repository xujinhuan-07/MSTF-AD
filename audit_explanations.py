"""Check explanation numerics on every supported official test segment."""

import hashlib
import json
import time
from datetime import datetime, timezone

import pandas as pd
import torch

from opssat import ROOT
from server import TelemetryService


def main():
    service = TelemetryService(); out = ROOT / "outputs/explanations"; out.mkdir(parents=True, exist_ok=True)
    rows = []; started = time.perf_counter()
    for position, segment in enumerate(service.test.index):
        result = service.explanation({"id": str(segment)})
        rows.append(dict(segment=segment, channel=result["channel"], reference_segment=result["reference"]["segment"],
            score=result["score"], reference_score=result["reference_score"], attribution_sum=result["attribution_sum"],
            residual=result["residual"], tolerance=result["tolerance"], converged=result["converged"],
            integration_steps=result["integration_steps"], elapsed_ms=result["elapsed_ms"]))
        if position % 50 == 0:
            print(f"Checked {position+1}/{len(service.test)} explanations", flush=True)
    frame = pd.DataFrame(rows); frame.to_csv(out / "validation.csv", index=False)
    summary = dict(checked_utc=datetime.now(timezone.utc).isoformat(), supported_segments=len(frame),
        converged=int(frame.converged.sum()), nonconverged=frame.loc[~frame.converged, "segment"].tolist(),
        max_absolute_residual=float(frame.residual.abs().max()), max_elapsed_ms=float(frame.elapsed_ms.max()),
        mean_elapsed_ms=float(frame.elapsed_ms.mean()), seconds=time.perf_counter()-started,
        no_parameter_gradients=all(parameter.grad is None for parameter in service.bundle[0].parameters()),
        references={channel: reference["segment"] for channel, reference in service.explainer.references.items()},
        reference_scope="Only label-normal fitting rows; no calibration, validation or test references",
        model_weights_sha256=service.manifest["files"]["weights.pt"],
        source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ("explanations.py", "audit_explanations.py")},
        note="Completeness is a numerical integration diagnostic, not proof of causal fault explanation.")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
