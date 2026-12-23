"""Fetch only the 100 Lost & Found images that have public OoDIS labels.

The images are inside a 5.8 GB zip on the Hugging Face mirror named in the
README. Zip members can be read one by one with HTTP range requests, so only
about 0.3 GB is transferred. Files that are already complete are skipped.

Usage: python docker/fetch_lost_found_val.py <labels_dir> <images_dir>
"""
import argparse
import io
import time
import zipfile
from pathlib import Path

import requests

URL = (
    "https://huggingface.co/datasets/kumuji/lost_and_found/"
    "resolve/main/leftImg8bit.zip"
)


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file on top of HTTP range requests."""

    def __init__(self, url, retries=8):
        super().__init__()
        self.url = url
        self.retries = retries
        self.pos = 0
        self.transferred = 0
        head = self._get(0, 0)
        self.size = int(head.headers["Content-Range"].split("/")[1])

    def _get(self, start, end):
        for attempt in range(self.retries):
            try:
                reply = requests.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=60,
                )
                reply.raise_for_status()
                if reply.status_code != 206:
                    raise OSError("the server ignored the range request")
                if len(reply.content) != end - start + 1:
                    raise OSError("short read")
                return reply
            except (requests.RequestException, OSError) as error:
                print(f"retry {attempt + 1}: {error}", flush=True)
                time.sleep(2 * (attempt + 1))
        raise OSError(f"could not read bytes {start}-{end}")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}
        self.pos = base[whence] + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size or not len(buffer):
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        data = self._get(self.pos, end).content
        buffer[: len(data)] = data
        self.pos += len(data)
        self.transferred += len(data)
        return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_dir", type=Path)
    parser.add_argument("images_dir", type=Path)
    args = parser.parse_args()

    suffix = "_gtCoarse_instanceIds.png"
    wanted = {
        path.name[: -len(suffix)] for path in args.labels_dir.rglob("*" + suffix)
    }
    args.images_dir.mkdir(parents=True, exist_ok=True)

    remote = HttpRangeFile(URL)
    buffered = io.BufferedReader(remote, buffer_size=1 << 20)
    with zipfile.ZipFile(buffered) as archive:
        members = [m for m in archive.infolist() if m.filename.endswith(".png")]
        print(f"{len(members)} images in the archive, {len(wanted)} wanted")
        found = 0
        for member in members:
            name = Path(member.filename).name
            if name.replace("_leftImg8bit.png", "") not in wanted:
                continue
            found += 1
            target = args.images_dir / name
            if target.exists() and target.stat().st_size == member.file_size:
                continue
            target.write_bytes(archive.read(member))  # zipfile checks the CRC
    print(f"{found} of {len(wanted)} images present")
    print(f"{remote.transferred / 1e6:.1f} MB transferred")
    if found != len(wanted):
        raise SystemExit("some images are missing")


if __name__ == "__main__":
    main()
