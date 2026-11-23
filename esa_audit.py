"""Audit the event annotations for the ESA-ADB Mission 1 lightweight channels."""

import argparse
import json
from pathlib import Path
from zlib import crc32

import pandas as pd

from opssat import ROOT


ESA_DATA = ROOT / "data" / "esa"
ESA_SOURCE = "https://zenodo.org/records/15237121"
CHANNEL_MEMBERS = json.loads((ROOT / "esa_members.json").read_text(encoding="utf-8"))
CHANNELS = tuple(CHANNEL_MEMBERS)
CALIBRATION_START = pd.Timestamp("2006-10-01", tz="UTC")
TEST_START = pd.Timestamp("2007-01-01", tz="UTC")
METADATA = {"labels.csv": 0x372F9603, "anomaly_types.csv": 0xCB4FC8E2}


def verify_channel(path, channel):
    member = CHANNEL_MEMBERS[channel]
    if path.stat().st_size != member["size"]:
        raise ValueError(f"{path} does not match the published size")
    checksum = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum = crc32(block, checksum)
    if checksum != int(member["crc"], 16):
        raise ValueError(f"{path} does not match the Mission 1 v2 checksum")


def load_events(data_dir):
    for name, expected in METADATA.items():
        path = data_dir / name
        if crc32(path.read_bytes()) != expected:
            raise ValueError(f"{path} does not match Mission 1 v2 metadata")
    annotations = pd.read_csv(data_dir / "labels.csv")
    types = pd.read_csv(data_dir / "anomaly_types.csv")
    events = annotations.merge(types, on="ID", how="left", validate="many_to_one")
    if events["Category"].isna().any():
        raise ValueError("An annotation has no event category")
    for column in ["StartTime", "EndTime"]:
        events[column] = pd.to_datetime(events[column], format="ISO8601", utc=True)
    if events["StartTime"].gt(events["EndTime"]).any():
        raise ValueError("An annotation ends before it starts")
    return events


def audit_events(events, channels):
    selected = events[events["Channel"].isin(channels)].copy()
    # Report events by onset, then separately check whether any cross a split.
    selected["split"] = "fit"
    selected.loc[selected["StartTime"].ge(CALIBRATION_START), "split"] = "calibration"
    selected.loc[selected["StartTime"].ge(TEST_START), "split"] = "test"
    selected["crosses_split"] = False
    for boundary in (CALIBRATION_START, TEST_START):
        selected["crosses_split"] |= (
            selected["StartTime"].lt(boundary) & selected["EndTime"].ge(boundary)
        )
    by_channel = selected.groupby(["split", "Channel", "Category"])["ID"].nunique()
    totals = selected.groupby(["split", "Category"])["ID"].nunique()
    return selected, by_channel.unstack(fill_value=0), totals.unstack(fill_value=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ESA_DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "esa_audit")
    args = parser.parse_args()
    events = load_events(args.data)
    selected, by_channel, totals = audit_events(events, CHANNELS)
    args.out.mkdir(parents=True, exist_ok=True)
    by_channel.to_csv(args.out / "channel_event_counts.csv")
    totals.to_csv(args.out / "unique_event_counts.csv")
    selected.to_csv(args.out / "annotated_intervals.csv", index=False)
    summary = {
        "source": ESA_SOURCE,
        "channels": CHANNELS,
        "fit_end": CALIBRATION_START.isoformat(),
        "test_start": TEST_START.isoformat(),
        "annotation_rows": len(selected),
        "unique_event_ids": int(selected["ID"].nunique()),
        "cross_boundary_event_ids": sorted(selected.loc[selected["crosses_split"], "ID"].unique()),
        "unique_events_by_onset": totals.to_dict(orient="index"),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(totals.to_string())


if __name__ == "__main__":
    main()
