import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from research import report, run, runner
from research.corpus import Case, controls, jpeg, load_export
from research.scoring import decide, match, release_floors, summarize, validate


def note(x=0, y=0, denom=10, side="front"):
    return {"denom": denom, "side": side,
            "quad": [[x, y], [x + 100, y], [x + 100, y + 50], [x, y + 50]]}


class ScoringTests(unittest.TestCase):
    def test_correct_value_and_polygon_required(self):
        a = note()
        b = dict(a, quad=[[0, 0], [8, 0], [100, 95], [92, 95]])
        c = dict(a, quad=[[92, 0], [100, 0], [8, 95], [0, 95]])
        for wrong in (note(denom=20), note(x=100)):
            self.assertFalse(match([a], [wrong]))
        self.assertFalse(match([b], [c]))  # identical bounding boxes
        self.assertEqual(len(match([a], [a, a])), 1)
        self.assertEqual(len(match([a], [dict(a, quad=a["quad"][::-1])])), 1)
        self.assertEqual(len(match([a], [dict(a, side="back")])), 1)

    def test_overlapping_same_value_requires_reassignment(self):
        self.assertEqual(len(match([note(0), note(40)], [note(15), note(0)])), 2)

    def test_missing_and_extra_instances_and_paired_views(self):
        a = Case("scene", "clean", b"", [note()])
        b = Case("other", "shadow", b"", [note()])
        n = Case("desk", "negative", b"", [])
        cases = [a, a, b, n]
        predictions = [[note()], [note()], [], [note()]]
        m = summarize(cases, predictions)
        self.assertEqual(m["raw_tp_fp_fn"], [2, 1, 1])
        self.assertEqual(m["denom_f1"]["10"], 0.5)  # 1 weighted TP, 1 FP, 1 FN
        self.assertAlmostEqual(m["score"], 50 / 11)
        self.assertEqual(m["negative_fp_rate"], 1)
        self.assertEqual(m["slice_f1"]["shadow"], 0)
        with self.assertRaises(ValueError):
            summarize(cases, predictions[:-1])

    def test_invalid_output_is_not_an_abstention(self):
        a = note()
        for bad in (None, [a]*33, [dict(a, denom=True)], [dict(a, side="any")],
                    [dict(a, quad=[[0, 0]]*4)], [dict(a, quad=[[0, 0], [1, 1], [1, 0], [0, 1]])],
                    [dict(a, quad=[[0, 0], [100, 0], [100, float("nan")], [0, 50]])]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(bad)

    def test_error_breakdown_conservation_and_confusions(self):
        # 3 truths: match note(0, denom=50), wrong-denom note(200, denom=100)->50, miss note(400, denom=500)
        # extra preds: duplicate on note(0), spurious on (0, 200), plus 1 spurious on negative
        pos = Case("g1", "clean", b"", [note(0, 0, 50), note(200, 0, 100), note(400, 0, 500)])
        neg = Case("g2", "negative", b"", [])
        preds = [
            [note(0, 0, 50), note(0, 0, 50), note(200, 0, 50), note(0, 200, 1000)],
            [note(10, 10, 20)],
        ]
        m = summarize([pos, neg], preds)
        tp, fp, fn = m["raw_tp_fp_fn"]
        eb = m["error_breakdown"]
        self.assertEqual((tp, fp, fn), (1, 4, 2))
        self.assertEqual(eb["wrong_denom_localized"], 1)
        self.assertEqual(eb["duplicate_detection"], 1)
        self.assertEqual(eb["spurious_on_positive"], 1)
        self.assertEqual(eb["spurious_on_negative"], 1)
        self.assertEqual(eb["missed_unlocalized"], 1)
        self.assertEqual(
            eb["wrong_denom_localized"] + eb["duplicate_detection"]
            + eb["spurious_on_positive"] + eb["spurious_on_negative"], fp,
        )
        self.assertEqual(eb["wrong_denom_localized"] + eb["missed_unlocalized"], fn)
        self.assertEqual(eb["top_confusions"], {"100->50": 1})
        self.assertAlmostEqual(m["mean_matched_iou"], 1.0)

    def test_multi_benchmark_weighted_score_and_guards(self):
        c_small = Case("s1", "clean", b"", [note(denom=10)], benchmark="small")
        c_ctrl = Case("control-0", "negative", b"", [], benchmark="small", family="negative")
        c_stress = Case("p1", "neutral", b"", [note(0, 0, 50), note(50, 0, 100)],
                        benchmark="stress-v2", band="heavy")
        c_real = Case("r1", "shadow", b"", [note(denom=500)], benchmark="realistic-v1", family="single")
        c_rneg = Case("rn1", "negative", b"", [], benchmark="realistic-v1", family="negative")
        cases = [c_small, c_ctrl, c_stress, c_real, c_rneg]
        # Perfect on small (100/11), 0 on stress-v2, perfect on realistic-v1 pos + FP on realistic neg!
        preds = [[note(denom=10)], [], [], [note(denom=500)], [note(denom=1)]]
        m = summarize(cases, preds)
        self.assertEqual(m["benchmark_weights"], {"small": 0.2, "stress-v2": 0.3, "realistic-v1": 0.5})
        expected = 0.2 * (100 / 11) + 0.3 * 0.0 + 0.5 * (100 / 11)
        self.assertAlmostEqual(m["score"], expected)
        # Hard realistic negative FP rate is 1.0 even though synthetic control was 0.0!
        self.assertEqual(m["benchmarks"]["small"]["negative_fp_rate"], 0.0)
        self.assertEqual(m["benchmarks"]["realistic-v1"]["negative_fp_rate"], 1.0)
        self.assertEqual(m["hard_negative_fp_rate"], 1.0)

        # Verify per-benchmark non-regression guard blocks trading realistic-v1 for stress-v2.
        inc = {
            "score": 80.0, "p95_ms": 200.0, "negative_fp_rate": 0.0,
            "slice_f1": {"shadow": 0.8, "white_balance": 0.8, "overlap": 0.8,
                         "heavy_overlap": 0.7, "low_light": 0.8, "blur": 0.8},
            "slice_groups": {"shadow": 10, "white_balance": 10, "overlap": 10,
                             "heavy_overlap": 10, "low_light": 10, "blur": 10},
            "benchmarks": {
                "small": {"score": 95.0, "negative_fp_rate": 0.0},
                "stress-v2": {"score": 80.0, "negative_fp_rate": None},
                "realistic-v1": {"score": 74.0, "negative_fp_rate": 0.0},
            },
        }
        tradeoff = {
            **inc,
            "score": 81.5,
            "benchmarks": {
                "small": {"score": 96.0, "negative_fp_rate": 0.0},
                "stress-v2": {"score": 90.0, "negative_fp_rate": None},
                "realistic-v1": {"score": 71.5, "negative_fp_rate": 0.0},
            },
        }
        reasons = decide(tradeoff, inc)
        self.assertTrue(any("realistic-v1 score regressed" in r for r in reasons))
        # Per-benchmark hard negative > 10% also blocks even when pooled negative_fp_rate <= 10%.
        bad_hard_neg = {
            **inc,
            "score": 82.0,
            "negative_fp_rate": 0.05,
            "benchmarks": {
                **inc["benchmarks"],
                "realistic-v1": {"score": 78.0, "negative_fp_rate": 0.17},
            },
        }
        reasons = decide(bad_hard_neg, inc)
        self.assertTrue(any("realistic-v1 negative false-alarm rate" in r for r in reasons))

    def test_extended_stress_guards_and_release_floors(self):
        base = {
            "score": 81, "p95_ms": 300, "negative_fp_rate": 0.0,
            "slice_f1": dict(shadow=0.8, white_balance=0.7, overlap=0.65,
                             heavy_overlap=0.60, low_light=0.75, blur=0.70),
            "slice_groups": dict(shadow=10, white_balance=10, overlap=10,
                                 heavy_overlap=10, low_light=10, blur=10),
            "denom_f1": {"10": 0.55},
        }
        self.assertFalse(decide(dict(base, score=82), base))
        self.assertFalse(decide(dict(base, p95_ms=240), base))
        for bad in (
            base,
            dict(base, score=82, p95_ms=501),
            dict(base, score=82, negative_fp_rate=0.2),
            dict(base, score=82, slice_f1=dict(base["slice_f1"], overlap=0.60)),
            dict(base, score=82, slice_f1=dict(base["slice_f1"], heavy_overlap=0.55)),
            dict(base, score=82, slice_f1=dict(base["slice_f1"], blur=0.65)),
        ):
            self.assertTrue(decide(bad, base))
        self.assertFalse(release_floors(base))
        self.assertTrue(release_floors(dict(base, slice_f1=dict(base["slice_f1"], overlap=0))))
        self.assertTrue(release_floors(dict(base, slice_f1=dict(base["slice_f1"], heavy_overlap=0.4))))

    def test_matched_50_100_separated_and_metadata_breakdowns(self):
        broad = [
            Case("b1", "clean", b"", [note(0, 0, 50), note(40, 0, 100)],
                 benchmark="realistic-v1", family="piles", band="heavy", archetype="confuser_pair",
                 instance_meta=[
                     {"occluded_fraction": 0.0, "is_reference_template": 1},
                     {"occluded_fraction": 0.42, "is_reference_template": 0},
                 ]),
            Case("n1", "negative", b"", [], benchmark="realistic-v1", family="negative"),
        ]
        matched = [
            Case("m1", "clean", b"", [note(0, 0, 50)], benchmark="realistic-v1",
                 family="matched50100", instance_meta=[{"state_50_100": "numeral_occluded"}]),
            Case("m1", "clean", b"", [note(0, 0, 100)], benchmark="realistic-v1",
                 family="matched50100", instance_meta=[{"state_50_100": "artwork_occluded"}]),
        ]
        preds = [
            [note(0, 0, 50), note(40, 0, 100)],
            [],
            [note(0, 0, 100)],  # 50 read as 100 when numeral occluded
            [note(0, 0, 100)],  # 100 correct when artwork occluded
        ]
        m = summarize(broad + matched, preds)
        # Broad score only sees broad (perfect on 50 & 100 -> 200/11); matched error does NOT pollute it!
        self.assertAlmostEqual(m["score"], 200 / 11)
        self.assertEqual(m["images"], 4)
        self.assertEqual(m["broad_images"], 2)
        self.assertEqual(m["band_f1"]["heavy"], 1.0)
        self.assertEqual(m["archetype_f1"]["confuser_pair"], 1.0)
        self.assertEqual(m["occlusion_recall"]["heavy_occ"]["recall"], 1.0)
        self.assertEqual(m["specimen_recall"]["alternate_specimen"]["recall"], 1.0)
        ms = m["matched_50_100"]["summary"]
        self.assertEqual(ms["50_as_100"], 1)
        self.assertAlmostEqual(ms["accuracy"], 0.5)
        self.assertAlmostEqual(ms["numeral_vs_artwork_drop"], 1.0)


class BoundaryTests(unittest.TestCase):
    def test_unannotated_positive_cannot_be_counted_as_a_negative(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "images").mkdir()
            (root / "images/image.jpg").touch()
            (root / "labels.csv").write_text("file,instance\n")
            with (root / "conditions.csv").open("w", newline="") as f:
                csv.writer(f).writerows([["file", "base_id", "condition"], ["image.jpg", "x", "clean"]])
            with self.assertRaisesRegex(ValueError, "missing annotations"):
                load_export(root)

    def test_load_export_parses_stress_v2_and_realistic_metadata(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "images").mkdir()
            img = jpeg(np.zeros((480, 640, 3), dtype=np.uint8))
            (root / "images/a.jpg").write_bytes(img)
            with (root / "conditions.csv").open("w", newline="") as f:
                csv.writer(f).writerows([
                    ["file", "base_id", "condition", "family", "overlap_band", "pile_archetype"],
                    ["a.jpg", "g1", "dim", "piles", "heavy", "cross_stack"],
                ])
            with (root / "labels.csv").open("w", newline="") as f:
                csv.writer(f).writerows([
                    ["file", "base_id", "condition", "instance", "denom", "side",
                     "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"],
                    ["a.jpg", "g1", "dim", "0", "50", "front",
                     "10", "10", "110", "10", "110", "60", "10", "60"],
                ])
            with (root / "metadata.csv").open("w", newline="") as f:
                csv.writer(f).writerows([
                    ["file", "instance", "occluded_fraction", "is_reference_template", "state_50_100"],
                    ["a.jpg", "0", "0.42", "0", ""],
                ])
            cases = load_export(root, benchmark="realistic-v1")
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].band, "heavy")
            self.assertEqual(cases[0].archetype, "cross_stack")
            self.assertIn("heavy_overlap", cases[0].tags)
            self.assertEqual(cases[0].instance_meta[0]["is_reference_template"], 0)
            # Mismatched metadata.csv must fail loudly.
            (root / "metadata.csv").write_text("file,instance\n")
            with self.assertRaisesRegex(ValueError, "metadata.csv"):
                load_export(root)

    def test_obvious_policy_violations_and_allowed_stdlib(self):
        for source in (
            b"import torch", b"from cv2 import dnn", b"from . import detector",
            b"import numpy as np\nx = np.load('cache.npy')",
            b"import numpy as np\nx = np.loadtxt('cache.txt')",
            b"import cv2\ncv2.imencode('.jpg', None)",
            b"import cv2\ncv2.ml.SVM_create()",
            b"open('labels.csv')", b"x = locals()", b"setattr(object, 'a', 1)",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                runner.check_source(source)
        runner.check_source(b"import heapq, bisect, dataclasses, typing\nimport cv2, numpy as np\n")

    def test_worker_state_and_readonly_templates(self):
        source = b"""def prepare(templates):
    for arr in templates.values():
        assert not arr.flags.writeable
    return [0]
def detect(rgb, state):
    state[0] += 1
    assert rgb.shape == (480, 640, 3) and not rgb.flags.writeable and state[0] == 1
    return []
"""
        m = runner.evaluate(source, list(controls())[:2], sandbox=False)
        self.assertEqual(m["images"], 2)
        self.assertEqual(m["score"], 0)
        self.assertIn("mean_ms", m)
        self.assertIn("p99_ms", m)

    def test_hung_query_is_invalid_not_a_partial_score(self):
        source = b"def prepare(t): pass\ndef detect(rgb, s):\n    while True: pass\n"
        with patch.object(runner, "IMAGE_S", 0.15), self.assertRaises(TimeoutError):
            runner.evaluate(source, [next(controls())], sandbox=False)

    def test_failed_private_nomination_cannot_be_retried(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            reference = root / "reference.py"
            reference.write_bytes(b"def prepare(t): pass")
            args = SimpleNamespace(reference=reference, data=root)
            with patch.object(run, "BASELINE_SHA", run.digest(reference.read_bytes())), \
                    patch.object(run, "evaluate", side_effect=TimeoutError) as evaluator:
                with self.assertRaises(TimeoutError):
                    run.holdout(args, [], b"candidate", {})
                with self.assertRaises(FileExistsError):
                    run.holdout(args, [], b"different candidate", {})
                evaluator.assert_called_once_with(reference.read_bytes(), [], True)

    def test_dev_ledger_and_report_workflow(self):
        base_src = b"def prepare(t): return None\ndef detect(rgb, s): return []\n"
        better_src = b"def prepare(t): return 1\ndef detect(rgb, s): return []\n"
        worse_src = b"def prepare(t): return 2\ndef detect(rgb, s): return []\n"

        def mk(score, real_score, p95=100.0):
            return {
                "score": score, "p50_ms": p95 * 0.8, "p95_ms": p95, "max_ms": p95 * 1.2,
                "init_ms": 500.0, "negative_fp_rate": 0.0, "hard_negative_fp_rate": 0.0,
                "exact_scene_rate": 0.5, "side_on_matches": 1.0, "mean_matched_iou": 0.85,
                "raw_tp_fp_fn": [100, 2, 20],
                "denom_f1": {"10": 0.8, "50": 0.6},
                "slice_f1": {"shadow": 0.8, "white_balance": 0.8, "overlap": 0.75,
                             "heavy_overlap": 0.65, "low_light": 0.8, "blur": 0.8},
                "slice_groups": {"shadow": 10, "white_balance": 10, "overlap": 10,
                                 "heavy_overlap": 10, "low_light": 10, "blur": 10},
                "error_breakdown": {"wrong_denom_localized": 2, "duplicate_detection": 0,
                                    "spurious_on_positive": 0, "spurious_on_negative": 0,
                                    "missed_unlocalized": 18, "top_confusions": {"50->100": 2}},
                "benchmark_weights": {"small": 0.2, "stress-v2": 0.3, "realistic-v1": 0.5},
                "benchmarks": {
                    "small": {"score": 90.0, "raw_tp_fp_fn": [50, 0, 5], "negative_fp_rate": 0.0, "p95_ms": 80.0},
                    "stress-v2": {"score": 80.0, "raw_tp_fp_fn": [30, 0, 5], "negative_fp_rate": None, "p95_ms": 90.0},
                    "realistic-v1": {"score": real_score, "raw_tp_fp_fn": [20, 2, 10],
                                     "negative_fp_rate": 0.0, "p95_ms": p95,
                                     "slice_f1": {"shadow": 0.8, "white_balance": 0.8, "overlap": 0.75},
                                     "denom_f1": {"10": 0.8, "50": 0.6}},
                },
            }

        with TemporaryDirectory() as d:
            runs_dir = Path(d)
            ctx = {"judge_version": "r2", "suite": "dev", "host": "test", "cpu": "cpu", "sandbox": False}
            args = SimpleNamespace(runs=runs_dir, suite="dev", hypothesis="baseline", sandbox=False, progress=False)
            with patch.object(run, "BASELINE_SHA", run.digest(base_src)), \
                    patch.object(run, "evaluate", side_effect=[mk(50.0, 40.0), mk(82.0, 81.0), mk(83.0, 75.0)]):
                r1 = run.dev(args, [], base_src, ctx)
                args.hypothesis = "better"
                r2 = run.dev(args, [], better_src, ctx)
                args.hypothesis = "regresses realistic-v1"
                r3 = run.dev(args, [], worse_src, ctx)
            self.assertEqual(r1["decision"], "baseline")
            self.assertEqual(r1["trial"], 1)
            self.assertEqual(r2["decision"], "keep")
            self.assertEqual(r2["incumbent_after"], run.digest(better_src))
            self.assertEqual(r3["decision"], "discard")
            self.assertEqual(r3["incumbent_after"], run.digest(better_src))
            self.assertTrue(any("realistic-v1 score regressed" in r for r in r3["reasons"]))

            rows = report.load_ledger(runs_dir)
            self.assertIn("realistic-v1", report.format_table(rows, runs_dir))
            self.assertIn("Top confusions", report.format_detail(rows[1]))
            self.assertIn("Benchmarks:", report.format_diff(rows[1], rows[2], 2, 3))
            nom = report.build_nomination(rows, runs_dir)
            self.assertEqual(nom["candidate_sha256"], run.digest(better_src))
            self.assertEqual(nom["kept_trials"], 1)


if __name__ == "__main__":
    unittest.main()
