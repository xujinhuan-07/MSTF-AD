"""Load and verify the two CSVs in OPSSAT-AD v2."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "opssat"
SOURCE = "https://zenodo.org/records/15108715"
FILES = {
    "dataset.csv": "5246fdc5e4630a4cecbf7fb6bc8b795e",
    "segments.csv": "72f109630abb933a386106897a631188",
}
METADATA = ["segment", "anomaly", "train", "channel", "sampling"]
FEATURES = [
    "duration", "len", "mean", "var", "std", "kurtosis", "skew", "n_peaks",
    "smooth10_n_peaks", "smooth20_n_peaks", "diff_peaks", "diff2_peaks",
    "diff_var", "diff2_var", "gaps_squared", "len_weighted",
    "var_div_duration", "var_div_len",
]
RAW_COLUMNS = METADATA + ["timestamp", "value", "label"]


def checksum(path):
    """Use the file checksum published by Zenodo to identify the release."""
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = data_dir / name
        if target.is_file() and checksum(target) == expected:
            continue
        if target.exists():
            raise ValueError("Move the existing file with the wrong checksum: {}".format(target))
        with NamedTemporaryFile(dir=data_dir, suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with urlopen(f"{SOURCE}/files/{name}?download=1", timeout=60) as response:
                with temporary.open("wb") as stream:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        stream.write(block)
            if checksum(temporary) != expected:
                raise ValueError(f"Downloaded {name} has the wrong checksum")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_file(data_dir, name):
    path = data_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run python audit.py --download.")
    require(checksum(path) == FILES[name], f"{path}: not the published OPSSAT-AD v2 file")
    return path


def verify_metadata(frame):
    require(frame[METADATA].notna().all().all(), "Missing segment metadata")
    require(frame["train"].isin([0, 1]).all(), "Unexpected split flag")
    require(frame["anomaly"].isin([0, 1]).all(), "Unexpected anomaly flag")
    require(np.isfinite(frame["sampling"]).all() and frame["sampling"].gt(0).all(),
            "Invalid sampling metadata")


def load_features(data_dir=DATA):
    path = verified_file(data_dir, "dataset.csv")
    features = pd.read_csv(path, usecols=METADATA + FEATURES)
    verify_metadata(features)
    require(features["segment"].is_unique, "Duplicate segment ID in dataset.csv")
    return features.set_index("segment").sort_index()


def load_opssat(data_dir=DATA):
    """Return indexed segment features and point rows sorted by segment and UTC time."""
    features = load_features(data_dir)
    raw = pd.read_csv(verified_file(data_dir, "segments.csv"), usecols=RAW_COLUMNS)
    verify_metadata(raw)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], format="ISO8601", utc=True)
    require(raw["timestamp"].notna().all(), "Missing raw timestamp")
    raw = raw.sort_values(["segment", "timestamp"], ignore_index=True)
    groups = raw.groupby("segment", sort=True)
    require(groups.size().index.equals(features.index), "Segment IDs differ between files")
    for column in METADATA[1:]:
        require(groups[column].nunique().eq(1).all(), f"Mixed {column} within a segment")
        require(groups[column].first().eq(features[column]).all(),
                f"Inconsistent {column} between files")
    require(groups.size().eq(features["len"]).all(), "Point count differs from published len")
    return features, raw
