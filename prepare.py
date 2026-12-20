"""Generate and verify the two COCO conversion subsets without copying images."""

import argparse
import hashlib
import json
from pathlib import Path
import random

SVIT = "d2472c13e667f4ef4c098898faec2e6cbe6c8e01"
DENSE = "b3126505e42883324756c8302b51b69b973534f0195c6d7b2b4f1290581f6c0c"
VAL = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
SUBSETS = {
    1: (1183, 1172, "9c42395dedc61d1433d79eaa95a8c74bdf902aa99a524b6b6ab3879e0702aa9e"),
    10: (11829, 11732, "96a2631a21f372b3fca23cc4fdfae330551942535ce5c86657c0770d57837e38"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file(path, sha):
    if not path.is_file() or digest(path) != sha:
        raise ValueError("Missing file or SHA-256 mismatch: {}".format(path))


def subset_path(coco, pct):
    return coco / "annotations" / f"instances_train2017_{pct}pct_seed0.json"


def subset(data, count):
    images = sorted(data["images"], key=lambda row: row["id"])
    ids = [row["id"] for row in images]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate COCO image ID")
    chosen = set(random.Random(0).sample(ids, count))
    return dict(
        data,
        images=[r for r in images if r["id"] in chosen],
        annotations=[r for r in data["annotations"] if r["image_id"] in chosen],
    )


def serialize(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf8")


def check_images(data, path):
    missing = [
        image["file_name"] for image in data["images"] if not (path / image["file_name"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing images in {path}, first: {missing[0]}")


def prepare(root, percents):
    val = root / "annotations/instances_val2017.json"
    check_file(val, VAL)
    check_images(json.loads(val.read_bytes()), root / "val2017")
    data = None
    for pct in percents:
        count, _, expected = SUBSETS[pct]
        output = subset_path(root, pct)
        if output.exists():
            check_file(output, expected)
            current = json.loads(output.read_bytes())
        else:
            if data is None:
                with (root / "annotations/instances_train2017.json").open(encoding="utf8") as f:
                    data = json.load(f)
                if len(data["images"]) != 118287:
                    raise ValueError("Expected the full COCO train2017 annotations")
            current = subset(data, count)
            content = serialize(current)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(
                    "Unexpected subset bytes. Use original COCO 2017 annotations and Python 3.8."
                )
            with output.open("xb") as f:
                f.write(content)
        check_images(current, root / "train2017")
        print(output, count, "images", expected)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("coco", type=Path)
    ap.add_argument("--subset", nargs="+", type=int, choices=SUBSETS, default=[1, 10])
    args = ap.parse_args()
    prepare(args.coco, args.subset)
