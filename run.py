"""Run one conversion, evaluation, diagnostic or timing measurement on one GPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import prepare
import verify

HERE = Path(__file__).resolve().parent
CONFIG = "configs/mask_rcnn/svit-adapter-t-0.5x-ftune.py"
TEACHER = "configs/mask_rcnn/vit-adapter-t-3x.py"
TARGETS = {35: (0.6, 0.36, 0.216), 50: (0.7, 0.49, 0.343), 70: (0.84, 0.7056, 0.5927)}
EXTRA = ("beta0", "shuffle", "last")


def settings(method, subset, budget, seed):
    if method not in verify.METHODS + EXTRA or seed < 0 or seed >= 2**32:
        raise ValueError("Unknown method or invalid training seed")
    ratios = [p for p in TARGETS[budget] for _ in range(3)]
    return dict(
        method="tra_mask_only" if method in EXTRA else method,
        seed=seed,
        dataset_tag=f"coco_{subset}pct",
        sparsity_tag=f"{budget/100:.2f}x",
        epochs={1: 12, 10: 6}[subset],
        effective_keep_ratios=ratios,
        kd_weight=0.0 if method == "nokd" else 1.0 if method in verify.METHODS[5:] else 2.0,
        control=method if method in ("shuffle", "last") else "none",
        ret_beta=0.0 if method == "beta0" else 1.5,
    )


def plan(suite):
    if suite in ("main", "all"):
        for pct, budget, seeds in [(1, 50, 3), (1, 35, 1), (1, 70, 1), (10, 50, 2)]:
            for m in verify.METHODS[:5]:
                for seed in range(seeds):
                    yield m, pct, budget, seed
    if suite in ("screen", "all"):
        for m in verify.METHODS[5:]:
            for seed in range(2):
                yield m, 1, 50, seed
    if suite == "controls":
        for m in EXTRA:
            for seed in range(3):
                yield m, 1, 50, seed


def launch(repo, script, args, log=None, seed=None):
    cmd = [sys.executable, str(HERE / script), *map(str, args)]
    env = dict(os.environ, PYTHONUNBUFFERED="1", WANDB_MODE="disabled")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(HERE), str(repo), str(repo / "ops"), env.get("PYTHONPATH", "")]
    )
    if seed is not None:
        env["PYTHONHASHSEED"] = str(seed)
    print("Running", script, "log:", log or "console", flush=True)
    if log is None:
        subprocess.run(cmd, cwd=repo, env=env, check=True)
    else:
        with log.open("wb") as out:
            subprocess.run(cmd, cwd=repo, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)


def execute(args):
    repo, coco = args.svit.resolve(), args.coco.resolve()
    base = args.output.resolve()
    name = f"{args.subset}pct_{args.budget}_{args.method}_s{args.seed}"
    arm = base / name
    train = arm / "train"
    ev = arm / "eval"
    spec = settings(args.method, args.subset, args.budget, args.seed)
    checkpoint = repo / "pretrained/vit-adapter-t-3x.pth"
    if (
        subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        != prepare.SVIT
    ):
        raise ValueError("Unexpected SViT commit")
    subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--"], check=True)
    if not (repo / CONFIG).is_file():
        raise FileNotFoundError(repo / CONFIG)
    ann = prepare.subset_path(coco, args.subset)
    val = coco / "annotations/instances_val2017.json"
    if args.action in ("bench", "eval", "all"):
        prepare.check_file(val, prepare.VAL)
        prepare.check_images(verify.load_json(val), coco / "val2017")
    if args.action in ("train", "all", "smoke", "diagnose"):
        prepare.check_file(checkpoint, prepare.DENSE)
        prepare.check_file(ann, prepare.SUBSETS[args.subset][2])
        prepare.check_images(verify.load_json(ann), coco / "train2017")
        common = [
            "--config",
            repo / CONFIG,
            "--checkpoint",
            checkpoint,
            "--teacher-config",
            repo / TEACHER,
            "--teacher-checkpoint",
            checkpoint,
            "--ann-file",
            ann,
            "--coco-root",
            coco,
            "--seed",
            args.seed,
        ]
        if args.action == "diagnose":
            out = base / "diagnostics" / f"{args.subset}pct_s{args.seed}"
            out.mkdir(exist_ok=False, parents=True)
            launch(repo, "diagnostics.py", common + ["--output-dir", out, "--batches", 24])
            return
        smoke = args.action == "smoke"
        if smoke:
            train = base / "smoke" / name
        train.mkdir(exist_ok=False, parents=True)
        options = [
            "--method",
            spec["method"],
            "--dataset-tag",
            spec["dataset_tag"],
            "--sparsity-tag",
            spec["sparsity_tag"],
            "--epochs",
            spec["epochs"],
            "--lr-steps",
            "4",
            "--control",
            spec["control"],
            "--ret-beta",
            spec["ret_beta"],
            "--kd-weight",
            spec["kd_weight"],
            "--work-dir",
            train / "run",
            "--keep-ratios",
            ",".join(map(str, spec["effective_keep_ratios"])),
        ]
        if smoke:
            options += ["--max-iters", 2]
        launch(repo, "train.py", common + options, train / "run.log")
        result = verify.load_json(train / "run/train_result.json")
        if (
            any(result[k] != v for k, v in spec.items())
            or result["status"] != "PASS"
            or result["dataset_length"] != prepare.SUBSETS[args.subset][1]
            or result["selector_gradient_parameter_count"] != 54
        ):
            raise ValueError("Training metadata mismatch")
        verify.write_json(
            train / "summary.json", {k: v for k, v in result.items() if k != "history"}
        )
        print(result["scope"], result["final_checkpoint"])
        if args.action in ("train", "smoke"):
            return
    evidence = verify.provenance(train)
    meta = verify.load_json(train / "summary.json")
    if any(meta[k] != v for k, v in spec.items()):
        raise ValueError("Cannot reuse a run with a different training recipe")
    model = evidence["checkpoint"]
    config = train / "inference.py"
    config.write_text(
        "_base_ = {!r}\nmodel = dict(backbone=dict(keep_ratio={!r}))\n".format(
            str(repo / CONFIG), spec["effective_keep_ratios"]
        ),
        encoding="utf8",
    )
    if args.action == "bench":
        opts = [
            "--repo",
            repo,
            "--coco-root",
            coco,
            "--label",
            name,
            "--checkpoint-path",
            model["path"],
            "--config-rel",
            config,
            "--output",
            arm / "fp32_bench",
            "--expected-sha256",
            model["sha256"],
        ]
        if args.allow_any_gpu:
            opts += ["--allow-any-gpu"]
        launch(repo, "benchmark_post_train_fp32.py", opts)
        return
    ev.mkdir(exist_ok=True)
    if any(ev.glob("eval_seed*/eval.log")) and not (ev / "provenance.json").is_file():
        raise ValueError("Cannot reuse logs without a checkpoint provenance snapshot")
    check = ["--train-root", train, "--eval-root", ev]
    launch(repo, "verify.py", check + ["--preflight-only"])
    for seed in verify.SEEDS:
        folder = ev / f"eval_seed{seed}"
        folder.mkdir(exist_ok=True)
        log = folder / "eval.log"
        if log.exists():
            try:
                verify.parse_eval_log(log, seed)
                print("Reusing verified evaluation", log)
                continue
            except ValueError:
                i = 1
                while (folder / f"failed-{i}.log").exists():
                    i += 1
                log.rename(folder / f"failed-{i}.log")
        launch(
            repo,
            "seeded_eval.py",
            [
                "--seed",
                seed,
                config,
                model["path"],
                "--eval",
                "bbox",
                "segm",
                "--out",
                folder / "results.pkl",
                "--cfg-options",
                "fp16=None",
                "data.test.ann_file=" + str(val),
                "data.test.img_prefix=" + str(coco / "val2017") + "/",
                "data.test.samples_per_gpu=1",
                "data.workers_per_gpu=0",
            ],
            log,
            seed,
        )
        verify.parse_eval_log(log, seed)
    launch(repo, "verify.py", check)
    print(json.dumps(verify.load_json(ev / "summary.json")["mean_ap"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["smoke", "train", "eval", "all", "bench", "diagnose", "plan"]
    )
    parser.add_argument("--svit", type=Path, default=Path("SViT"))
    parser.add_argument("--coco", type=Path, default=Path("data/coco"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--subset", type=int, choices=prepare.SUBSETS, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=verify.METHODS + EXTRA, default="tra_mask_only")
    parser.add_argument("--budget", type=int, choices=TARGETS, default=50)
    parser.add_argument(
        "--allow-any-gpu", action="store_true", help="Allow non-reference hardware when timing"
    )
    parser.add_argument("--suite", choices=["all", "main", "screen", "controls"], default="all")
    args = parser.parse_args()
    if args.action == "plan":
        for method, pct, budget, seed in plan(args.suite):
            print(
                f"python run.py all --method {method} --subset {pct} --budget {budget} --seed {seed}"
            )
        return
    if args.action == "diagnose" and (
        args.subset != 1 or args.budget != 50 or args.method != "tra_mask_only"
    ):
        parser.error("diagnose uses the 1% subset and budget 50. Omit --method and --budget.")
    execute(args)


if __name__ == "__main__":
    main()
