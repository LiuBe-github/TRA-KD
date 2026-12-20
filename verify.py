#!/usr/bin/env python3
"""Verify a V2.0 training run and summarize three fixed-checkpoint COCO evaluations."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

METHODS = (
    "nokd",
    "pkd",
    "fgd",
    "tra_mask_only",
    "tra_full",
    "raw",
    "static",
    "fixed",
    "dynamic",
    "annealed",
)
SEEDS = (0, 1, 2)
METRICS = tuple(
    prefix + suffix
    for prefix in ("bbox_mAP", "segm_mAP")
    for suffix in ("", "_50", "_75", "_s", "_m", "_l")
)
FAILURE = re.compile(r"Traceback|out[\s_-]*of[\s_-]*memory|\bOOM\b|OOMKilled", re.I)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_eval_log(path, expected_seed=None):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if FAILURE.search(text):
        raise ValueError("failure marker in {}".format(path))
    if not re.search(r"(?<!\d)5000/5000(?!\d)", text):
        raise ValueError("missing full val2017 completion marker in {}".format(path))
    seeds = re.findall(r"P4_REPEAT_EVAL_SEED=(\d+)", text)
    if expected_seed is not None and seeds != [str(expected_seed)]:
        raise ValueError("inconsistent eval seed in {}".format(path))
    records = [
        line.strip() for line in text.splitlines() if line.lstrip().startswith("OrderedDict(")
    ]
    if len(records) != 1 or text.count("OrderedDict(") != 1 or not records[0].endswith(")"):
        raise ValueError("expected one complete OrderedDict in {}".format(path))
    # Parse the literal list of pairs without evaluating code or silently
    # collapsing duplicate keys. MMDetection also emits *_mAP_copypaste.
    try:
        pairs = ast.literal_eval(records[0][len("OrderedDict(") : -1])
    except (SyntaxError, ValueError) as exc:
        raise ValueError("invalid OrderedDict in {}".format(path)) from exc
    if not isinstance(pairs, (list, tuple)):
        raise ValueError("expected a list of metric pairs in {}".format(path))
    metrics = {}
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed metric in {}".format(path))
        key, value = pair
        if key not in METRICS:
            continue
        if key in metrics:
            raise ValueError("duplicate {} in {}".format(key, path))
        if type(value) not in (float, int) or not 0 <= value <= 1 or not math.isfinite(value):
            raise ValueError("invalid {} in {}".format(key, path))
        metrics[key] = value
    missing = set(METRICS).difference(metrics)
    if missing:
        raise ValueError("missing {} in {}".format(sorted(missing), path))
    return metrics


def provenance(train_root):
    root = Path(train_root).resolve()
    result_path = root / "run/train_result.json"
    summary_path = root / "summary.json"
    result, summary = load_json(result_path), load_json(summary_path)
    for item in (result, summary):
        if item.get("status") != "PASS" or item.get("max_iters", 0) != 0:
            raise ValueError("expected completed training, smoke runs cannot be evaluated")
        if item.get("checkpoint_reload") != {"missing": [], "unexpected": []}:
            raise ValueError("strict checkpoint reload not verified")
        if item.get("method") not in METHODS:
            raise ValueError("unknown method")
        if type(item.get("seed")) is not int or item["seed"] < 0:
            raise ValueError("invalid training seed")
        if type(item.get("epochs")) is not int or item["epochs"] < 1:
            raise ValueError("invalid epoch count")
        if item["method"] != "nokd":
            teacher = item.get("teacher")
            if not isinstance(teacher, dict) or teacher.get("unchanged") is not True:
                raise ValueError("frozen teacher not verified")
    fields = (
        "method",
        "seed",
        "epochs",
        "dataset_tag",
        "sparsity_tag",
        "effective_keep_ratios",
        "kd_weight",
        "annotation_sha256",
        "teacher",
        "control",
        "ret_beta",
        "sel_weight",
        "fg_alpha",
        "fgd_temp",
        "lr_step",
    )
    for key in fields:
        if result.get(key) != summary.get(key):
            raise ValueError("training records disagree on {}".format(key))
    checkpoint = root / "run" / "epoch_{}.pth".format(result["epochs"])
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError("missing or empty checkpoint {}".format(checkpoint))
    size = checkpoint.stat().st_size
    # P6 put the byte count in summary.json. V2 also records it in train_result.
    summary_size = summary.get("final_checkpoint_bytes")
    for item in (result, summary):
        if Path(item.get("final_checkpoint", "")).resolve() != checkpoint.resolve():
            raise ValueError("checkpoint path mismatch")
        recorded_size = item.get("final_checkpoint_bytes", summary_size)
        if type(recorded_size) is not int or recorded_size != size:
            raise ValueError("checkpoint size mismatch")
    digest = sha256(checkpoint)
    if any(item.get("final_checkpoint_sha256") != digest for item in (result, summary)):
        raise ValueError("checkpoint SHA-256 mismatch")
    return {
        "train_seed": result["seed"],
        "epochs": result["epochs"],
        "method": result["method"],
        "dataset_tag": result.get("dataset_tag"),
        "sparsity_tag": result.get("sparsity_tag"),
        "effective_keep_ratios": result.get("effective_keep_ratios"),
        "checkpoint": {"path": str(checkpoint), "sha256": digest, "bytes": size},
        "train_result_sha256": sha256(result_path),
        "train_summary_sha256": sha256(summary_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    evidence = provenance(args.train_root)
    out = args.eval_root.resolve()
    if out == args.train_root.resolve():
        parser.error("train-root and eval-root must differ")
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "provenance.json"
    if snapshot.exists() and load_json(snapshot) != evidence:
        raise ValueError("training evidence changed since preflight")
    if args.preflight_only:
        write_json(snapshot, evidence)
        print("V2_EVAL_PREFLIGHT_PASS")
        return

    if {p.name for p in out.glob("eval_seed*") if p.is_dir()} != {
        "eval_seed{}".format(s) for s in SEEDS
    }:
        raise ValueError("expected exactly eval_seed0, eval_seed1 and eval_seed2")
    rows = []
    for seed in SEEDS:
        path = out / "eval_seed{}".format(seed) / "eval.log"
        rows.append(
            {"eval_seed": seed, "metrics": parse_eval_log(path, seed), "log_sha256": sha256(path)}
        )
    means = {m: statistics.mean(row["metrics"][m] for row in rows) for m in METRICS}
    summary = {
        "status": "PASS",
        "scope": "v2_fixed_checkpoint_val2017",
        **{
            k: evidence[k]
            for k in (
                "method",
                "train_seed",
                "epochs",
                "dataset_tag",
                "sparsity_tag",
                "effective_keep_ratios",
            )
        },
        "eval_seeds": list(SEEDS),
        "per_seed": rows,
        "provenance": evidence,
        "mean_metrics": means,
        "mean_ap": {m: 100 * means[m] for m in METRICS},
        "pstd_ap": {m: 100 * statistics.pstdev(row["metrics"][m] for row in rows) for m in METRICS},
    }
    write_json(out / "summary.json", summary)
    print("V2_EVAL_SUMMARY_PASS")


if __name__ == "__main__":
    main()
