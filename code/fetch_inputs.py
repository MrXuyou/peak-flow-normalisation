"""Optional downloader for the public NHANES survey inputs. No files are replaced."""
import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen


def read_range(url, start, end, total):
    req = Request(url, headers={"Range": f"bytes={start}-{end}",
                                "Accept-Encoding": "identity"})
    with urlopen(req, timeout=90) as reply:
        if reply.status == 200:
            data = reply.read(total+1)
            if len(data) == total:
                return data
        elif reply.status == 206:
            expected = f"bytes {start}-{end}/{total}"
            data = reply.read(end-start+2)
            if reply.headers.get("Content-Range") == expected and len(data) == end-start+1:
                return data
    raise ValueError("Unexpected response for " + url)


def fetch(entry, directory):
    name = entry["filename"]
    total = int(entry["bytes"])
    path = directory / name
    url = entry["url"]
    if (Path(name).name != name or not url.startswith("https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/")
            or not url.endswith("/" + name)):
        raise ValueError("Only public NHANES file names and URLs are permitted")
    if path.is_file():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError("Existing file differs, left untouched: " + name)
        print("Verified existing", name, flush=True)
        return
    data = bytearray()
    while len(data) < total:
        block = read_range(url, len(data), min(len(data)+1048576, total)-1, total)
        if len(block) == total:
            data = block
            break
        data.extend(block)
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("Source version differs, no file saved: " + name)
    with path.open("xb") as stream:
        stream.write(data)
    print("Downloaded and verified", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True, help="Folder for the 12 public files")
    args = p.parse_args()
    args.inputs.mkdir(parents=True, exist_ok=True)
    with Path(__file__).with_name("inputs.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fetch(row, args.inputs)
