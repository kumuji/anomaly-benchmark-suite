"""Unpack fs_lost_found_instance.zip into the flat folder evaluate.py expects."""
import argparse
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(args.archive) as archive:
        for member in archive.namelist():
            if member.endswith("_instanceIds.png"):
                (args.output / Path(member).name).write_bytes(archive.read(member))
                count += 1
    print(f"{count} label images in {args.output}")


if __name__ == "__main__":
    main()
