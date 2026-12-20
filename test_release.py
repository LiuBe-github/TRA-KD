"""CPU tests. No SViT checkout, weights, COCO or GPU required."""

import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

import losses
import prepare
import run
import summarize
import verify


class Distillation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.s = [torch.randn(1, 3, n, n, requires_grad=True) for n in (8, 4, 2)]
        self.t = [torch.randn_like(x, requires_grad=True) for x in self.s]
        self.boxes = torch.tensor([[0.0, 0.0, 32.0, 32.0], [0.0, 0.0, 8.0, 8.0]])
        self.r = torch.rand(1, 1, 2, 2, requires_grad=True)
        self.args = SimpleNamespace(fg_alpha=0.6, ret_beta=1.5, fgd_temp=0.5)

    def objective(self, method):
        return losses.feature_loss(method, self.s, self.t, self.boxes, (64, 64), self.r, self.args)[
            0
        ]

    def test_student_gradients_only(self):
        for method in ("pkd", "fgd", "tra_mask_only", "tra_full"):
            with self.subTest(method=method):
                loss = self.objective(method)
                grads = torch.autograd.grad(loss, self.s + self.t + [self.r], allow_unused=True)
                self.assertTrue(all(x.isfinite().all() and x.abs().sum() > 0 for x in grads[:3]))
                self.assertEqual(grads[3:], (None,) * 4)

    def test_pkd_affine(self):
        self.t = [2 * x + 1 for x in self.s]
        self.assertLess(self.objective("pkd").item(), 1e-9)

    def test_inverse_area_overlap(self):
        w, fg = losses.build_box_inverse_area_map(
            self.boxes, (64, 64), (8, 8), torch.float32, "cpu"
        )
        self.assertEqual(fg.sum().item(), 16)
        self.assertEqual(w[0, 0, 0, 0].item(), 1)
        self.assertEqual(w[0, 0, 1, 1].item(), 1 / 16)

    def test_fallback(self):
        for boxes in (torch.empty(0, 4), torch.tensor([[0.0, 0.0, 64.0, 64.0]])):
            self.boxes = boxes
            for method in ("fgd", "tra_mask_only"):
                self.assertTrue(self.objective(method).isfinite())

    def test_zero_beta(self):
        self.args.ret_beta = 0
        before = self.objective("tra_mask_only")
        self.r = 1 - self.r
        self.assertTrue(torch.equal(before, self.objective("tra_mask_only")))

    def test_shuffle(self):
        d = torch.arange(16).reshape(1, 1, 4, 4).float()
        fg = d % 3 == 0
        state = torch.get_rng_state()
        shuffled = losses.permute_regions(d, fg, torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(torch.equal(shuffled, d))
        for region in (fg, ~fg):
            self.assertTrue(torch.equal(d[region], shuffled[region].sort().values))

    def test_gates(self):
        masks = [torch.full((1, 4, 1), float(i % 2), requires_grad=True) for i in range(9)]
        result = losses.retention_map(masks, (2, 2))
        self.assertFalse(result.requires_grad)
        self.assertTrue((result == 4 / 9).all())
        self.assertEqual(losses.retention_map(masks, (2, 2), True).sum(), 0)
        with self.assertRaises(ValueError):
            losses.retention_map(masks[1:], (2, 2))

    def test_selector(self):
        logits = [torch.randn(1, 4, 2, requires_grad=True) for _ in range(9)]
        ratios = run.settings("tra_full", 1, 50, 0)["effective_keep_ratios"]
        for p in ratios:
            q = losses.solve_budget_matched_probs(self.r, p)
            self.assertAlmostEqual(q.mean().item(), p, delta=5e-5)
        kl, stats = losses.compute_selector_kl_loss(
            [x.log_softmax(-1) for x in logits], self.t[-1], self.boxes, (64, 64), ratios
        )
        self.assertGreaterEqual(kl.item(), 0)
        self.assertAlmostEqual(stats["target_mean"], stats["q_mean"], delta=5e-5)
        kl.backward()
        self.assertTrue(all(x.grad.abs().sum() > 0 for x in logits))
        self.assertIsNone(self.t[-1].grad)

    def test_spatial_baselines(self):
        for rho in (0, 0.5, 1):
            loss, stats = losses.masked_feature_kd_loss(
                self.s, self.t, self.boxes, (64, 64), rho, 0.25, 4.0
            )
            self.assertTrue(loss.isfinite())
            self.assertEqual(len(stats), len(self.s))


class Protocol(unittest.TestCase):
    def test_plan(self):
        main, screen, controls = [set(run.plan(name)) for name in ("main", "screen", "controls")]
        self.assertEqual((len(main), len(screen), len(controls)), (35, 10, 9))
        self.assertEqual(set(run.plan("all")), main | screen)
        self.assertFalse(controls & set(run.plan("all")))
        for row in main | screen | controls:
            spec = run.settings(*row)
            self.assertEqual(len(spec["effective_keep_ratios"]), 9)
            self.assertEqual(spec["epochs"], 12 if row[1] == 1 else 6)
            self.assertEqual(spec["kd_weight"] == 0, row[0] == "nokd")
        self.assertEqual(run.settings("beta0", 1, 50, 0)["ret_beta"], 0)

    def test_subset(self):
        data = dict(
            images=[dict(id=i) for i in reversed(range(20))],
            annotations=[dict(image_id=i) for i in range(20)],
        )
        small = prepare.subset(data, 3)
        ids = [i["id"] for i in small["images"]]
        self.assertEqual(ids, [i["image_id"] for i in small["annotations"]])
        self.assertEqual(len(ids), 3)
        data["images"].reverse()
        self.assertEqual(prepare.subset(data, 3), small)
        data["images"].append(dict(id=0))
        with self.assertRaises(ValueError):
            prepare.subset(data, 3)

    def test_logs(self):
        pairs = [(m, 0.42) for m in verify.METRICS]

        def record(values):
            return f"P4_REPEAT_EVAL_SEED=1\n5000/5000\nOrderedDict({values!r})\n"

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "eval.log"
            ok = record(pairs)
            log.write_text(ok)
            self.assertEqual(verify.parse_eval_log(log, 1), dict(pairs))
            for bad in [
                ok + "CUDA out of memory",
                ok.replace("5000/", "4999/"),
                ok + ok,
                record(pairs[:-1]),
                record(pairs + pairs[:1]),
                ok.replace("SEED=1", "SEED=2"),
                ok.replace("0.42", "1.2"),
            ]:
                log.write_text(bad)
                with self.assertRaises(ValueError):
                    verify.parse_eval_log(log, 1)

    def test_evaluation_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp) / "arm"
            train = arm / "train"
            ev = arm / "eval"
            (train / "run").mkdir(parents=True)
            checkpoint = train / "run/epoch_12.pth"
            checkpoint.write_bytes(b"synthetic")
            meta = dict(
                run.settings("nokd", 1, 50, 0),
                status="PASS",
                max_iters=0,
                checkpoint_reload=dict(missing=[], unexpected=[]),
                final_checkpoint=str(checkpoint),
                final_checkpoint_bytes=checkpoint.stat().st_size,
                final_checkpoint_sha256=verify.sha256(checkpoint),
            )
            for path in (train / "run/train_result.json", train / "summary.json"):
                verify.write_json(path, meta)
            cmd = [
                sys.executable,
                str(run.HERE / "verify.py"),
                "--train-root",
                str(train),
                "--eval-root",
                str(ev),
            ]
            subprocess.check_output(cmd + ["--preflight-only"])
            for seed in verify.SEEDS:
                log = ev / f"eval_seed{seed}" / "eval.log"
                log.parent.mkdir()
                pairs = [(m, (seed + 1) / 10) for m in verify.METRICS]
                log.write_text(f"P4_REPEAT_EVAL_SEED={seed}\n5000/5000\nOrderedDict({pairs!r})\n")
            subprocess.check_output(cmd)
            key, seed, values = summarize.read_run(ev / "summary.json")
            self.assertAlmostEqual(values["bbox_mAP"], 20)
            self.assertEqual(seed, 0)
            self.assertEqual(key[-1], "nokd")
            log.write_text("truncated")
            with self.assertRaises(ValueError):
                summarize.read_run(ev / "summary.json")
            checkpoint.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                verify.provenance(train)

    def test_timing_estimators(self):
        t = {
            k: dict(pooled={"fps": 12}, repeats=[dict(fps=x) for x in (10, 12, 15)])
            for k in ("e2e", "model_only", "backbone_only")
        }
        t["e2e"]["token_usage"] = {"macro_mean_keep_ratio": 0.5}
        t["e2e"]["repeats"] = [dict(stats=x) for x in t["e2e"]["repeats"]]
        values = summarize.timing_metrics(t)
        self.assertEqual(values["e2e_fps"], 37 / 3)
        self.assertEqual(values["e2e_pooled_fps"], 12)
        self.assertEqual(values["model_only_fps"], 12)
        self.assertEqual(values["keep_percent"], 50)
        t["e2e"]["repeats"].pop()
        with self.assertRaises(ValueError):
            summarize.timing_metrics(t)

    def test_aggregation(self):
        def metrics(x):
            return dict.fromkeys(verify.METRICS, x)

        rows = [dict(eval_seed=i, metrics=metrics(p)) for i, p in enumerate((0.1, 0.2, 0.3))]
        self.assertAlmostEqual(summarize.aggregate_metrics(rows)["bbox_mAP"], 20.0)
        with self.assertRaises(ValueError):
            summarize.aggregate_metrics(rows[:-1])
        key = ("coco_1pct", "0.50x", "tra_mask_only")
        records = [
            (key, 0, metrics(20)),
            (key, 1, metrics(24)),
            ((*key[:2], "pkd"), 1, metrics(21)),
        ]
        item = summarize.summarize(records)[1]
        self.assertEqual(item["metrics"]["bbox_mAP"]["n"], 2)
        self.assertAlmostEqual(item["metrics"]["bbox_mAP"]["sample_sd"], 8**0.5)
        self.assertEqual(item["paired_seeds_vs_pkd"], [1])
        self.assertEqual(item["delta_vs_pkd"]["segm_mAP"], dict(n=1, mean=3, sample_sd=None))
        with self.assertRaises(ValueError):
            summarize.summarize(records + records)


if __name__ == "__main__":
    unittest.main()
