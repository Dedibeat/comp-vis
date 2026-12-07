"""Trusted judge: class-aware instance matching, multi-benchmark metrics and guards."""
from collections import Counter, defaultdict
from itertools import combinations
from math import isfinite

import cv2
import numpy as np


DENOMS = (1, 5, 10, 20, 50, 100, 500, 1000, 5000, 10000, 20000)
STRESS = ("shadow", "white_balance", "overlap")
EXTENDED_STRESS = ("heavy_overlap", "low_light", "blur")
BANDS = ("separated", "light", "medium", "heavy")
BLUR_CONDITIONS = ("motion", "defocus", "dim_motion")
BENCHMARK_WEIGHTS = {"small": 0.20, "stress-v2": 0.30, "realistic-v1": 0.50}
WIDTH, HEIGHT = 640, 480
MAX_NOTES = 32


def validate(notes):
    if type(notes) is not list or len(notes) > MAX_NOTES:
        raise ValueError("expected a list of at most 32 notes")
    for note in notes:
        if type(note) is not dict or set(note) != {"denom", "side", "quad"}:
            raise ValueError("expected denom, side, quad")
        if type(note["denom"]) is not int or note["denom"] not in DENOMS:
            raise ValueError("invalid denomination")
        if note["side"] not in ("front", "back"):
            raise ValueError("invalid side")
        q = note["quad"]
        if type(q) is not list or len(q) != 4:
            raise ValueError("expected four corners")
        for point in q:
            if (type(point) is not list or len(point) != 2
                    or any(type(v) not in (float, int) or not isfinite(v) for v in point)
                    or not (0 <= point[0] <= WIDTH and 0 <= point[1] <= HEIGHT)):
                raise ValueError("invalid pixel coordinate")
        pts = np.float32(q)
        if not cv2.isContourConvex(pts) or cv2.contourArea(pts) < 1:
            raise ValueError("expected a non-degenerate convex quad in perimeter order")
    return notes


def areas(a, b):
    a, b = np.float32(a["quad"]), np.float32(b["quad"])
    return cv2.contourArea(a), cv2.contourArea(b), cv2.intersectConvexConvex(a, b)[0]


def quad_iou(a, b):
    x, y, shared = areas(a, b)
    union = x + y - shared
    return shared / union if union > 0 else 0.0


def slices(condition, truth, band="", instance_meta=None):
    tags = {condition}
    if condition in BLUR_CONDITIONS:
        tags.add("blur")
    max_pair_overlap = 0.0
    if len(truth) > 1:
        tags.add("multi")
        for a, b in combinations(truth, 2):
            x, y, shared = areas(a, b)
            ratio = shared / min(x, y)
            if ratio > max_pair_overlap:
                max_pair_overlap = ratio
    max_meta_occ = 0.0
    if instance_meta:
        for m in instance_meta:
            if "occluded_fraction" in m:
                max_meta_occ = max(max_meta_occ, float(m["occluded_fraction"]))
            elif "visible_fraction" in m:
                max_meta_occ = max(max_meta_occ, max(0.0, 1.0 - float(m["visible_fraction"])))
    if band in ("light", "medium", "heavy") or max_pair_overlap >= 0.01 or max_meta_occ >= 0.01:
        tags.add("overlap")
    if band == "heavy" or (not band and (max_pair_overlap >= 0.35 or max_meta_occ >= 0.35)):
        tags.add("heavy_overlap")
    return tags


def match(truth, pred):
    # Augmenting paths: in a pile of same-value notes, a greedy best-IoU pair
    # can leave a second valid instance unmatched. Prefer larger IoU on ties.
    edges = []
    for p in pred:
        choices = []
        for j, t in enumerate(truth):
            if p["denom"] == t["denom"]:
                score = quad_iou(p, t)
                if score >= 0.5:
                    choices.append((score, j))
        edges.append([j for _, j in sorted(choices, reverse=True)])
    owners = {}

    def assign(i, seen):
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if j not in owners or assign(owners[j], seen):
                    owners[j] = i
                    return True
        return False

    for i in range(len(pred)):
        assign(i, set())
    return owners


def f1(tp, truth, pred):
    return 2 * tp / (truth + pred) if truth + pred else 0.0


def _group_key(case):
    return getattr(case, "benchmark", "default"), case.group


def _bucket_rates(counts):
    return {
        k: {"matched": int(v[0]), "total": int(v[1]), "recall": float(v[0] / v[1])}
        for k, v in sorted(counts.items()) if v[1]
    }


def _summarize_pool(cases, predictions):
    views = Counter(_group_key(c) for c in cases)
    slice_views = Counter((tag, _group_key(c)) for c in cases for tag in c.tags)
    band_views = Counter((c.band, _group_key(c)) for c in cases if getattr(c, "band", "") in BANDS)
    arch_views = Counter(
        (c.archetype, _group_key(c)) for c in cases
        if getattr(c, "family", "") == "piles" and getattr(c, "archetype", "")
    )
    hard_neg_views = Counter(
        _group_key(c) for c in cases if not c.truth and not c.group.startswith("control-")
    )

    counts = defaultdict(lambda: np.zeros(3))  # TP, truth, predictions
    slices_ = defaultdict(lambda: np.zeros(3))
    bands_ = defaultdict(lambda: np.zeros(3))
    archs_ = defaultdict(lambda: np.zeros(3))
    occ_counts = defaultdict(lambda: [0, 0])
    spec_counts = defaultdict(lambda: [0, 0])
    errors = Counter({
        "wrong_denom_localized": 0,
        "duplicate_detection": 0,
        "spurious_on_positive": 0,
        "spurious_on_negative": 0,
        "missed_unlocalized": 0,
    })
    confusions = Counter()

    exact = hits_side = hit_weight = iou_sum = neg_fp = neg_weight = hard_neg_fp = hard_neg_weight = 0.0
    total_hits = 0
    for c, pred in zip(cases, predictions, strict=True):
        gkey = _group_key(c)
        pairs = match(c.truth, pred)
        total_hits += len(pairs)
        weight = 1 / views[gkey]
        for idx, notes in ((0, [c.truth[j] for j in pairs]), (1, c.truth), (2, pred)):
            for note in notes:
                counts[note["denom"]][idx] += weight
        vec = np.array([len(pairs), len(c.truth), len(pred)], dtype=float)
        for tag in c.tags:
            slices_[tag] += vec / slice_views[tag, gkey]
        band = getattr(c, "band", "")
        if band in BANDS:
            bands_[band] += vec / band_views[band, gkey]
        arch = getattr(c, "archetype", "")
        if getattr(c, "family", "") == "piles" and arch:
            archs_[arch] += vec / arch_views[arch, gkey]

        hit_weight += weight * len(pairs)
        hits_side += weight * sum(c.truth[j]["side"] == pred[i]["side"] for j, i in pairs.items())
        iou_sum += weight * sum(quad_iou(pred[i], c.truth[j]) for j, i in pairs.items())
        exact += weight * (len(pairs) == len(c.truth) == len(pred))

        if not c.truth:
            neg_w = 1 / slice_views["negative", gkey]
            neg_weight += neg_w
            neg_fp += bool(pred) * neg_w
            if gkey in hard_neg_views:
                h_w = 1 / hard_neg_views[gkey]
                hard_neg_weight += h_w
                hard_neg_fp += bool(pred) * h_w
            errors["spurious_on_negative"] += len(pred)
        else:
            matched_t = set(pairs)
            matched_p = set(pairs.values())
            rem_t = set(range(len(c.truth))) - matched_t
            rem_p = [i for i in range(len(pred)) if i not in matched_p]
            # Decompose remaining FPs/FNs into localization vs denomination vs duplicate.
            wrong_pairs = []
            for i in rem_p:
                for j in rem_t:
                    ov = quad_iou(pred[i], c.truth[j])
                    if ov >= 0.5:
                        wrong_pairs.append((ov, i, j))
            assigned_p = set()
            for _, i, j in sorted(wrong_pairs, reverse=True):
                if i not in assigned_p and j in rem_t:
                    assigned_p.add(i)
                    rem_t.remove(j)
                    errors["wrong_denom_localized"] += 1
                    confusions[f"{c.truth[j]['denom']}->{pred[i]['denom']}"] += 1
            for i in rem_p:
                if i in assigned_p:
                    continue
                if any(quad_iou(pred[i], t) >= 0.5 for t in c.truth):
                    errors["duplicate_detection"] += 1
                else:
                    errors["spurious_on_positive"] += 1
            errors["missed_unlocalized"] += len(rem_t)

        meta = getattr(c, "instance_meta", None) or []
        if len(meta) == len(c.truth):
            for j, m in enumerate(meta):
                hit = int(j in pairs)
                if "occluded_fraction" in m or "visible_fraction" in m:
                    occ = (float(m["occluded_fraction"]) if "occluded_fraction" in m
                           else max(0.0, 1.0 - float(m["visible_fraction"])))
                    bucket = ("unoccluded" if occ < 0.01 else "light_occ" if occ < 0.15
                              else "med_occ" if occ < 0.35 else "heavy_occ")
                    occ_counts[bucket][0] += hit
                    occ_counts[bucket][1] += 1
                if "is_reference_template" in m:
                    sb = "reference_scan" if int(m["is_reference_template"]) else "alternate_specimen"
                    spec_counts[sb][0] += hit
                    spec_counts[sb][1] += 1

    by_class = {str(d): float(f1(*counts[d])) for d in DENOMS}
    precs = [float(counts[d][0] / counts[d][2]) if counts[d][2] else 0.0 for d in DENOMS]
    recs = [float(counts[d][0] / counts[d][1]) if counts[d][1] else 0.0 for d in DENOMS]
    worst_denom = min(by_class, key=lambda d: (by_class[d], int(d)))
    n_truth = sum(len(c.truth) for c in cases)
    top_conf = dict(sorted(confusions.items(), key=lambda kv: (-kv[1], kv[0]))[:10])
    out = {
        "score": 100 * sum(by_class.values()) / len(DENOMS),
        "macro_precision": 100 * sum(precs) / len(DENOMS),
        "macro_recall": 100 * sum(recs) / len(DENOMS),
        "denom_f1": by_class,
        "min_denom_f1": by_class[worst_denom],
        "worst_denom": worst_denom,
        "slice_f1": {k: float(f1(*v)) for k, v in sorted(slices_.items()) if k != "negative"},
        "slice_groups": dict(Counter(tag for tag, _ in slice_views)),
        "exact_scene_rate": exact / len(views) if views else 0.0,
        "side_on_matches": hits_side / hit_weight if hit_weight else None,
        "mean_matched_iou": iou_sum / hit_weight if hit_weight else None,
        "negative_fp_rate": neg_fp / neg_weight if neg_weight else None,
        "raw_tp_fp_fn": [total_hits, sum(map(len, predictions)) - total_hits, n_truth - total_hits],
        "error_breakdown": {**dict(errors), "top_confusions": top_conf},
        "images": len(cases),
        "groups": len(views),
        "notes": n_truth,
    }
    if hard_neg_weight:
        out["hard_negative_fp_rate"] = hard_neg_fp / hard_neg_weight
    if bands_:
        out["band_f1"] = {k: float(f1(*bands_[k])) for k in BANDS if k in bands_}
    if archs_:
        out["archetype_f1"] = {k: float(f1(*v)) for k, v in sorted(archs_.items())}
    if occ_counts:
        out["occlusion_recall"] = _bucket_rates(occ_counts)
    if spec_counts:
        out["specimen_recall"] = _bucket_rates(spec_counts)
    return out


def _summarize_matched50100(cases, predictions):
    layouts = {_group_key(c) for c in cases}
    by_sc = defaultdict(Counter)
    by_state = defaultdict(lambda: [0, 0])  # [correct, total]
    totals = Counter()
    for c, pred in zip(cases, predictions, strict=True):
        meta = (getattr(c, "instance_meta", None) or [{}])[0]
        state = meta.get("state_50_100") or "unknown"
        key = f"{state}_{c.condition}"
        truth = c.truth[0]
        true_d = truth["denom"]
        pairs = match(c.truth, pred)
        if pairs:
            outcome = "correct"
            by_state[state][0] += 1
        else:
            best = max(((quad_iou(p, truth), p["denom"]) for p in pred), default=(0.0, None))
            wrong_d = best[1] if best[0] >= 0.5 else None
            if true_d == 50 and wrong_d == 100:
                outcome = "50_as_100"
            elif true_d == 100 and wrong_d == 50:
                outcome = "100_as_50"
            elif wrong_d is not None:
                outcome = "other_wrong_denom"
            else:
                outcome = "missed_localization"
        by_sc[key][outcome] += 1
        totals[outcome] += 1
        by_state[state][1] += 1
    n = len(cases)
    state_acc = {s: v[0] / v[1] for s, v in by_state.items() if v[1]}
    summary = {
        "accuracy": totals["correct"] / n if n else 0.0,
        "confusion_50_100_rate": (totals["50_as_100"] + totals["100_as_50"]) / n if n else 0.0,
        "50_as_100": totals["50_as_100"],
        "100_as_50": totals["100_as_50"],
        "other_wrong_denom": totals["other_wrong_denom"],
        "missed_localization": totals["missed_localization"],
    }
    for s in ("unobstructed", "numeral_occluded", "artwork_occluded"):
        if s in state_acc:
            summary[f"{s}_accuracy"] = state_acc[s]
    if "numeral_occluded" in state_acc and "artwork_occluded" in state_acc:
        summary["numeral_vs_artwork_drop"] = state_acc["artwork_occluded"] - state_acc["numeral_occluded"]
    return {
        "layouts": len(layouts),
        "images": n,
        "summary": summary,
        "by_state_condition": {k: dict(v) for k, v in sorted(by_sc.items())},
    }


def summarize(cases, predictions):
    if not cases or len(cases) != len(predictions):
        raise ValueError("missing or extra responses")
    validated = [validate(p) for p in predictions]
    broad_pairs = [(c, p) for c, p in zip(cases, validated) if getattr(c, "family", "") != "matched50100"]
    matched_pairs = [(c, p) for c, p in zip(cases, validated) if getattr(c, "family", "") == "matched50100"]
    if not broad_pairs:
        raise ValueError("no broad-set cases to score")

    by_bench = defaultdict(list)
    for c, p in broad_pairs:
        by_bench[getattr(c, "benchmark", "default")].append((c, p))

    broad_cases, broad_preds = zip(*broad_pairs)
    result = _summarize_pool(list(broad_cases), list(broad_preds))

    if len(by_bench) > 1:
        benchmarks = {}
        for name, items in by_bench.items():
            bc, bp = zip(*items)
            benchmarks[name] = _summarize_pool(list(bc), list(bp))
        if all(name in BENCHMARK_WEIGHTS for name in benchmarks):
            total_w = sum(BENCHMARK_WEIGHTS[name] for name in benchmarks)
            weights = {name: BENCHMARK_WEIGHTS[name] / total_w for name in benchmarks}
        else:
            weights = {name: 1.0 / len(benchmarks) for name in benchmarks}
        result["pooled_score"] = result["score"]
        result["score"] = sum(weights[name] * benchmarks[name]["score"] for name in benchmarks)
        result["benchmark_weights"] = weights
        result["benchmarks"] = benchmarks

    if matched_pairs:
        mc, mp = zip(*matched_pairs)
        m_summary = _summarize_matched50100(list(mc), list(mp))
        result["matched_50_100"] = m_summary
        result["broad_images"] = len(broad_pairs)
        result["broad_notes"] = result["notes"]
        result["images"] = len(cases)
        result["groups"] = len({_group_key(c) for c in cases})
        result["notes"] = sum(len(c.truth) for c in cases)
        if "benchmarks" in result:
            for name in result["benchmarks"]:
                bm = [(c, p) for c, p in matched_pairs if getattr(c, "benchmark", "default") == name]
                if bm:
                    bmc, bmp = zip(*bm)
                    result["benchmarks"][name]["matched_50_100"] = _summarize_matched50100(list(bmc), list(bmp))
    return result


def decide(current, incumbent=None, anchor=None, required_stress=None):
    reasons = []
    req = STRESS if required_stress is None else tuple(required_stress)
    if current["p95_ms"] > 500:
        reasons.append("p95 > 500 ms")
    if current["negative_fp_rate"] is None or current["negative_fp_rate"] > 0.10:
        reasons.append("negative false-alarm rate > 10% or untested")
    if "benchmarks" in current:
        for name, bm in current["benchmarks"].items():
            if bm.get("negative_fp_rate") is not None and bm["negative_fp_rate"] > 0.10:
                reasons.append(f"{name} negative false-alarm rate > 10%")
    elif current.get("hard_negative_fp_rate") is not None and current["hard_negative_fp_rate"] > 0.10:
        reasons.append("hard-negative false-alarm rate > 10%")
    if any(tag not in current["slice_f1"] for tag in req):
        reasons.append("missing stress slice")
    if not current["score"]:
        reasons.append("no recognized notes")
    if incumbent:
        refs = (incumbent, anchor or incumbent)
        guarded = list(req)
        groups = incumbent.get("slice_groups", {})
        for tag in EXTENDED_STRESS:
            if tag not in guarded and tag in incumbent["slice_f1"] and groups.get(tag, 0) >= 5:
                guarded.append(tag)
        for tag in guarded:
            floor = max(ref["slice_f1"][tag] for ref in refs if tag in ref["slice_f1"]) - 0.02
            if current["slice_f1"].get(tag, 0) + 1e-9 < floor:
                reasons.append(f"{tag} F1 regressed by > 2 points")
        if "benchmarks" in incumbent and "benchmarks" in current:
            for name in incumbent["benchmarks"]:
                floor = max(ref["benchmarks"][name]["score"] for ref in refs if name in ref.get("benchmarks", {})) - 2.0
                if current["benchmarks"].get(name, {}).get("score", 0) + 1e-9 < floor:
                    reasons.append(f"{name} score regressed by > 2 points")
        m_inc = incumbent.get("matched_50_100")
        m_cur = current.get("matched_50_100")
        if m_inc and m_cur and m_inc.get("layouts", 0) >= 8:
            m_floor = max(
                ref["matched_50_100"]["summary"]["accuracy"]
                for ref in refs if ref.get("matched_50_100")
            ) - 0.05
            if m_cur["summary"]["accuracy"] + 1e-9 < m_floor:
                reasons.append("matched 50/100 accuracy regressed by > 5 points")
        delta = current["score"] - incumbent["score"]
        if not (delta >= 0.25 or (delta >= -1e-9 and current["p95_ms"] <= 0.85 * incumbent["p95_ms"])):
            reasons.append("need +0.25 score or equal/better score and 15% lower p95")
    return reasons


def release_floors(metrics):
    failures = []
    if metrics["score"] < 80:
        failures.append("private macro F1 below 80/100")
    if any(metrics["slice_f1"].get(k, 0) < 0.60 for k in STRESS):
        failures.append("private stress F1 below 0.60")
    if (metrics.get("slice_groups", {}).get("heavy_overlap", 0) >= 3
            and metrics["slice_f1"].get("heavy_overlap", 0) < 0.50):
        failures.append("private heavy_overlap F1 below 0.50")
    if min(metrics["denom_f1"].values()) < 0.50:
        failures.append("private denomination F1 below 0.50")
    if metrics.get("negative_fp_rate") is None or metrics["negative_fp_rate"] > 0.10:
        failures.append("private negative false-alarm rate above 10%")
    return failures
