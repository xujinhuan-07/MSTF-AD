"""Read the selected files from the original ESA Mission 1 v2 archive."""

import argparse
from pathlib import Path
import shutil
import struct
from tempfile import NamedTemporaryFile
import zipfile
from zlib import crc32

from esa_audit import CHANNEL_MEMBERS, ESA_DATA, METADATA, verify_channel


def copy_verified(source, destination, crc, size=None):
    checksum, written = 0, 0
    with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                written += len(block)
                checksum = crc32(block, checksum)
                file.write(block)
            file.close()
            if checksum != crc or (size is not None and written != size):
                raise ValueError(f"Published checksum or size did not match {destination.name}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def from_archive(archive, output, channel):
    with zipfile.ZipFile(archive) as original:
        for name, crc in METADATA.items():
            with original.open(f"ESA-Mission1/{name}") as source:
                copy_verified(source, output / name, crc)
        member = CHANNEL_MEMBERS[channel]
        with original.open(f"ESA-Mission1/channels/{channel}.zip") as source:
            copy_verified(source, output / f"{channel}.zip", int(member["crc"], 16),
                          member["size"])


def from_parts(parts, output, channel):
    member = CHANNEL_MEMBERS[channel]
    byte_count = member["last"] - member["first"] + 1
    step = 2_000_000
    files = [parts / f"{i:02}.part" for i in range((byte_count + step - 1) // step)]
    for index, path in enumerate(files):
        expected = min(step, byte_count - index * step)
        if not path.is_file() or path.stat().st_size != expected:
            raise ValueError(f"Missing or incomplete archive range {path.name}")
    with NamedTemporaryFile(dir=output, delete=False) as raw:
        path = Path(raw.name)
        try:
            for file in files:
                with file.open("rb") as source:
                    shutil.copyfileobj(source, raw)
            raw.close()
            with path.open("rb") as source:
                header = source.read(30)
                if header[:4] != b"PK\x03\x04":
                    raise ValueError("Expected a ZIP member header")
                method = struct.unpack_from("<H", header, 8)[0]
                name_len, extra_len = struct.unpack_from("<HH", header, 26)
                name = source.read(name_len).decode()
                if name != f"ESA-Mission1/channels/{channel}.zip" or method != 0:
                    raise ValueError(f"Unexpected ZIP member {name}")
                source.seek(extra_len, 1)
                copy_verified(source, output / f"{channel}.zip", int(member["crc"], 16),
                              member["size"])
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--parts", type=Path)
    source.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--channel", choices=CHANNEL_MEMBERS, default="channel_41")
    parser.add_argument("--out", type=Path, default=ESA_DATA)
    args = parser.parse_args()
    if args.verify_existing:
        verify_channel(args.out / f"{args.channel}.zip", args.channel)
    elif args.archive:
        args.out.mkdir(parents=True, exist_ok=True)
        from_archive(args.archive, args.out, args.channel)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        from_parts(args.parts, args.out, args.channel)
    print(f"Verified {args.channel}.zip")


if __name__ == "__main__":
    main()
