"""Aggregate verified runs. The statistical unit is one training seed."""

import argparse
import math
from pathlib import Path
from statistics import mean, stdev
import verify


def aggregate_metrics(rows):
    if [r["eval_seed"] for r in rows] != list(verify.SEEDS):
        raise ValueError("Expected three unique ordered evaluation seeds")
    result = {}
    for metric in verify.METRICS:
        values = [r["metrics"][metric] for r in rows]
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid {metric}")
        result[metric] = 100 * mean(values)
    return result


def timing_metrics(result):
    """Use the study's per-scope estimators and retain pooled E2E as a cross-check."""
    keep = result["e2e"]["token_usage"]["macro_mean_keep_ratio"]
    if not 0 <= keep <= 1:
        raise ValueError("Invalid token keep ratio")
    values = {"keep_percent": 100 * keep}
    for scope in ("model_only", "backbone_only", "e2e"):
        data = result[scope]
        pooled = data["pooled"]["fps"]
        repeats = [r.get("stats", r)["fps"] for r in data["repeats"]]
        if len(repeats) != 3 or any(not math.isfinite(x) or x <= 0 for x in repeats + [pooled]):
            raise ValueError(f"Expected three valid timing repeats for {scope}")
        if scope == "e2e":
            values["e2e_pooled_fps"] = pooled
            values["e2e_fps"] = mean(repeats)
        else:
            values[scope + "_fps"] = pooled
    return values


def read_run(path):
    arm = path.parent.parent
    ev = verify.load_json(path)
    train = verify.load_json(arm / "train/summary.json")
    digest = ev["provenance"]["checkpoint"]["sha256"]
    if (
        ev["status"] != "PASS"
        or train["status"] != "PASS"
        or digest != train["final_checkpoint_sha256"]
    ):
        raise ValueError(f"Unverified run {arm}")
    for field in ("dataset_tag", "sparsity_tag", "method", "epochs", "effective_keep_ratios"):
        if ev[field] != train[field]:
            raise ValueError(f"Inconsistent {field} in {arm}")
    if ev["train_seed"] != train["seed"]:
        raise ValueError(f"Training seed mismatch in {arm}")
    values = aggregate_metrics(ev["per_seed"])
    for row in ev["per_seed"]:
        seed = row["eval_seed"]
        log = arm / f"eval/eval_seed{seed}/eval.log"
        if (
            verify.sha256(log) != row["log_sha256"]
            or verify.parse_eval_log(log, seed) != row["metrics"]
        ):
            raise ValueError(f"Inconsistent log {log}")
    if any(not math.isclose(v, ev["mean_ap"][k], abs_tol=1e-8) for k, v in values.items()):
        raise ValueError(f"AP mismatch {arm}")
    method = ev["method"]
    if method == "tra_mask_only":
        if train.get("control", "none") != "none":
            method = train["control"]
        elif train["ret_beta"] == 0:
            method = "beta0"
    timing = arm / "fp32_bench/result.json"
    if timing.exists():
        t = verify.load_json(timing)
        if (
            t["dry_run"]
            or not t["checks"]["all_ok"]
            or t["protocol"]["checkpoint"]["sha256"] != digest
        ):
            raise ValueError(f"Unverified benchmark {timing}")
        values.update(timing_metrics(t))
    return (ev["dataset_tag"], ev["sparsity_tag"], method), train["seed"], values


def describe(values):
    return {
        "n": len(values),
        "mean": mean(values),
        "sample_sd": stdev(values) if len(values) > 1 else None,
    }


def summarize(records):
    groups = {}
    for key, seed, values in records:
        rows = groups.setdefault(key, {})
        if seed in rows:
            raise ValueError(f"Duplicate training seed {key} {seed}")
        rows[seed] = values
    if not groups:
        raise ValueError("No evaluation summaries found")
    output = []
    for (dataset, budget, method), rows in sorted(groups.items()):
        stats = {
            m: describe([row[m] for row in rows.values() if m in row])
            for m in sorted(set().union(*rows.values()))
        }
        baseline = groups.get((dataset, budget, "pkd"), {})
        paired = sorted(rows.keys() & baseline.keys()) if method != "pkd" else []
        deltas = (
            {m: describe([rows[i][m] - baseline[i][m] for i in paired]) for m in verify.METRICS}
            if paired
            else {}
        )
        output.append(
            dict(
                dataset=dataset,
                budget=budget,
                method=method,
                per_training_seed=rows,
                metrics=stats,
                paired_seeds_vs_pkd=paired,
                delta_vs_pkd=deltas,
            )
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="?", default=Path("runs"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.runs.glob("*/eval/summary.json"))
    output = summarize(read_run(path) for path in paths)
    target = args.output or args.runs / "aggregate.json"
    if target.resolve() in {p.resolve() for p in paths} or target.suffix != ".json":
        parser.error("Choose a separate JSON output")
    verify.write_json(target, output)
    for item in output:
        metrics = item["metrics"]
        print(
            item["dataset"],
            item["budget"],
            item["method"],
            "n=",
            metrics["bbox_mAP"]["n"],
            "box AP %.3f mask AP %.3f" % (metrics["bbox_mAP"]["mean"], metrics["segm_mAP"]["mean"]),
        )
    print("Saved", target)


if __name__ == "__main__":
    main()
