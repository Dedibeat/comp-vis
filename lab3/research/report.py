"""Inspect, compare and nominate trials from a research-runs ledger.

Run from lab3/:
  .venv/bin/python -m research.report
  .venv/bin/python -m research.report --last
  .venv/bin/python -m research.report --compare 1 2
  .venv/bin/python -m research.report --nominate
"""
import argparse
import json
from pathlib import Path
import sys

from .run import LOGGED_SUITES, ROUND_TRIALS, default_runs_dir, digest
from .scoring import BANDS, EXTENDED_STRESS, STRESS, release_floors


BENCH_ORDER = ("small", "stress-v2", "realistic-v1")


def load_ledger(runs_dir):
    ledger = Path(runs_dir) / "trials.jsonl"
    if not ledger.is_file():
        raise FileNotFoundError(f"no ledger found at {ledger}")
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"empty ledger at {ledger}")
    return rows


def kept_rows(rows):
    return [r for r in rows if r.get("decision") in ("baseline", "keep")]


def _fmt_pct(val):
    return "n/a" if val is None else f"{100 * val:.1f}%"


def _fmt_f1(val):
    return "n/a" if val is None else f"{val:.3f}"


def _bench_names(rows):
    for r in rows:
        b = (r.get("metrics") or {}).get("benchmarks")
        if b:
            return sorted(b, key=lambda k: (BENCH_ORDER.index(k) if k in BENCH_ORDER else 99, k))
    return []


def format_table(rows, runs_dir):
    kept = kept_rows(rows)
    inc = kept[-1] if kept else None
    ctx = rows[-1].get("context", {})
    suite = rows[-1].get("suite") or ctx.get("suite") or "dev-r1"
    bnames = _bench_names(rows)
    lines = [
        f"Ledger: {Path(runs_dir) / 'trials.jsonl'}  |  suite={suite}  |  trials={len(rows)}/{ROUND_TRIALS}",
        f"Host: {ctx.get('host', '?')}  ({ctx.get('cpu', '?')}, sandbox={ctx.get('sandbox', False)})",
    ]
    if inc:
        snap = Path(runs_dir) / f"{inc['candidate']}.py"
        lines.append(f"Incumbent: {inc['candidate'][:12]}  ({snap})")
    lines.append("")

    cols = ["#", "Dec", "SHA", "Score", "p95ms", "NegFP"]
    if any((r.get("metrics") or {}).get("hard_negative_fp_rate") is not None for r in rows) and bnames:
        cols.append("HardFP")
    cols.extend(bnames)
    cols.append("Hypothesis")

    widths = {b: max(6, len(b)) for b in bnames}
    header = " | ".join(
        f"{c:>{widths[c]}}" if c in widths else
        f"{c:>6}" if c not in ("#", "Dec", "SHA", "Hypothesis") else
        f"{c:>2}" if c == "#" else
        f"{c:<8}" if c in ("Dec", "SHA") else c
        for c in cols
    )
    lines.append(header)
    lines.append("-" * min(len(header) + 32, 128))
    for idx, r in enumerate(rows, 1):
        m = r.get("metrics") or {}
        dec = r.get("decision", "?")
        sha = r.get("candidate", "?")[:8]
        score = f"{m['score']:6.2f}" if "score" in m else "   n/a"
        p95 = f"{m['p95_ms']:6.1f}" if "p95_ms" in m else "   n/a"
        neg = f"{_fmt_pct(m.get('negative_fp_rate')):>6}" if m else "   n/a"
        row_cells = [f"{idx:>2}", f"{dec:<8}", f"{sha:<8}", score, p95, neg]
        if "HardFP" in cols:
            row_cells.append(f"{_fmt_pct(m.get('hard_negative_fp_rate')):>6}" if m else "   n/a")
        for b in bnames:
            w = widths[b]
            bm = (m.get("benchmarks") or {}).get(b)
            row_cells.append(f"{bm['score']:{w}.2f}" if bm else f"{'n/a':>{w}}")
        hyp = (r.get("hypothesis") or "").replace("\n", " ")
        if len(hyp) > 54:
            hyp = hyp[:51] + "..."
        row_cells.append(hyp)
        lines.append(" | ".join(row_cells))
    return "\n".join(lines)


def format_detail(row, label="Incumbent"):
    m = row.get("metrics")
    if not m:
        return f"{label}: decision={row.get('decision')} reasons={row.get('reasons')}"
    lines = [
        f"=== {label}: {row['candidate'][:12]} ({row.get('decision')}) ===",
        f"Score: {m['score']:.2f}/100  |  raw TP/FP/FN={m['raw_tp_fp_fn']}  |  "
        f"exact={_fmt_pct(m.get('exact_scene_rate'))}  |  side={_fmt_pct(m.get('side_on_matches'))}",
    ]
    timing = f"Latency: init={m['init_ms']:.0f}ms  p50={m['p50_ms']:.1f}ms  p95={m['p95_ms']:.1f}ms  max={m['max_ms']:.1f}ms"
    if m.get("mean_matched_iou") is not None:
        timing += f"  |  mean IoU={m['mean_matched_iou']:.3f}"
    lines.append(timing)
    if m.get("benchmarks"):
        weights = m.get("benchmark_weights", {})
        bparts = []
        for name in sorted(m["benchmarks"], key=lambda k: (BENCH_ORDER.index(k) if k in BENCH_ORDER else 99, k)):
            bm = m["benchmarks"][name]
            w = weights.get(name)
            w_s = f" ({w:.0%})" if w is not None else ""
            worst = f", min={bm['worst_denom']}:{bm['min_denom_f1']:.2f}" if "worst_denom" in bm else ""
            bparts.append(
                f"{name}{w_s}: {bm['score']:.2f} "
                f"(TP/FP/FN={bm['raw_tp_fp_fn']}, neg={_fmt_pct(bm.get('negative_fp_rate'))}"
                f"{worst}, p95={bm.get('p95_ms', 0):.1f}ms)"
            )
        lines.append("Benchmarks: " + " | ".join(bparts))
    guarded = set(STRESS) | {t for t in EXTENDED_STRESS if m.get("slice_groups", {}).get(t, 0) >= 5}
    s_items = [
        f"{'*' if k in guarded else ''}{k}={v:.3f}({m.get('slice_groups', {}).get(k, '?')}g)"
        for k, v in m["slice_f1"].items()
    ]
    lines.append("Slices (*guarded): " + ", ".join(s_items))
    if m.get("band_f1"):
        ordered_bands = [b for b in BANDS if b in m["band_f1"]]
        lines.append("Bands: " + ", ".join(f"{k}={m['band_f1'][k]:.3f}" for k in ordered_bands))
    if m.get("archetype_f1"):
        lines.append("Archetypes: " + ", ".join(f"{k}={v:.3f}" for k, v in m["archetype_f1"].items()))
    if m.get("occlusion_recall"):
        occ_order = ("unoccluded", "light_occ", "med_occ", "heavy_occ")
        ordered_occ = [k for k in occ_order if k in m["occlusion_recall"]]
        lines.append("Occlusion recall: " + ", ".join(
            f"{k}={m['occlusion_recall'][k]['matched']}/{m['occlusion_recall'][k]['total']}({m['occlusion_recall'][k]['recall']:.3f})"
            for k in ordered_occ
        ))
    if m.get("specimen_recall"):
        lines.append("Specimen recall: " + ", ".join(
            f"{k}={v['matched']}/{v['total']}({v['recall']:.3f})" for k, v in m["specimen_recall"].items()
        ))
    weakest = sorted(m["denom_f1"].items(), key=lambda kv: (kv[1], int(kv[0])))
    lines.append("Denom F1 (weakest first): " + ", ".join(f"{k}={v:.3f}" for k, v in weakest))
    if m.get("error_breakdown"):
        eb = m["error_breakdown"]
        lines.append(
            f"Errors: wrong_denom={eb['wrong_denom_localized']}, dup={eb['duplicate_detection']}, "
            f"spurious_pos={eb['spurious_on_positive']}, spurious_neg={eb['spurious_on_negative']}, "
            f"missed_unloc={eb['missed_unlocalized']}"
        )
        if eb.get("top_confusions"):
            ordered_conf = sorted(eb["top_confusions"].items(), key=lambda kv: (-kv[1], kv[0]))
            lines.append("Top confusions: " + ", ".join(f"{k}:{v}" for k, v in ordered_conf))
    if m.get("matched_50_100"):
        ms = m["matched_50_100"]["summary"]
        parts = [
            f"acc={_fmt_pct(ms['accuracy'])}",
            f"50->100={ms['50_as_100']}",
            f"100->50={ms['100_as_50']}",
            f"missed={ms['missed_localization']}",
        ]
        if "numeral_vs_artwork_drop" in ms:
            parts.append(f"numeral_vs_artwork_drop={ms['numeral_vs_artwork_drop']:+.3f}")
        lines.append(f"Matched 50/100 ({m['matched_50_100']['layouts']} layouts): " + ", ".join(parts))
    floors = release_floors(m)
    floor_target = (m.get("benchmarks") or {}).get("realistic-v1")
    lines.append("Release floors (overall): " + ("PASS" if not floors else "; ".join(floors)))
    if floor_target:
        rf = release_floors(floor_target)
        lines.append("Release floors (realistic-v1): " + ("PASS" if not rf else "; ".join(rf)))
    if row.get("reasons"):
        lines.append("Discard/reject reasons: " + "; ".join(row["reasons"]))
    return "\n".join(lines)


def format_diff(row_a, row_b, idx_a, idx_b):
    ma, mb = row_a.get("metrics"), row_b.get("metrics")
    if not ma or not mb:
        return f"Cannot diff trials #{idx_a} and #{idx_b}: missing metrics"
    lines = [
        f"=== Diff: #{idx_a} ({row_a['candidate'][:8]}) -> #{idx_b} ({row_b['candidate'][:8]}, {row_b['decision']}) ===",
        f"Score: {ma['score']:.2f} -> {mb['score']:.2f} ({mb['score'] - ma['score']:+.2f})",
        f"p95:   {ma['p95_ms']:.1f}ms -> {mb['p95_ms']:.1f}ms ({mb['p95_ms'] - ma['p95_ms']:+.1f}ms, "
        f"{mb['p95_ms'] / max(ma['p95_ms'], 1e-6):.2f}x)",
    ]
    if ma.get("benchmarks") and mb.get("benchmarks"):
        bparts = []
        for name in sorted(ma["benchmarks"], key=lambda k: (BENCH_ORDER.index(k) if k in BENCH_ORDER else 99, k)):
            if name in mb["benchmarks"]:
                da = ma["benchmarks"][name]["score"]
                db = mb["benchmarks"][name]["score"]
                bparts.append(f"{name}: {da:.2f}->{db:.2f} ({db - da:+.2f})")
        lines.append("Benchmarks: " + " | ".join(bparts))
    s_diffs = []
    for k in sorted(set(ma["slice_f1"]) & set(mb["slice_f1"])):
        d = mb["slice_f1"][k] - ma["slice_f1"][k]
        if abs(d) >= 1e-4:
            s_diffs.append(f"{k}:{d:+.3f}")
    lines.append("Slice deltas: " + (", ".join(s_diffs) if s_diffs else "none"))
    if ma.get("band_f1") and mb.get("band_f1"):
        ordered_bands = [b for b in BANDS if b in ma["band_f1"] and b in mb["band_f1"]]
        lines.append("Band deltas: " + ", ".join(
            f"{k}:{mb['band_f1'][k] - ma['band_f1'][k]:+.3f}" for k in ordered_bands
        ))
    d_diffs = []
    for k in sorted(ma["denom_f1"], key=int):
        d = mb["denom_f1"][k] - ma["denom_f1"][k]
        if abs(d) >= 1e-4:
            d_diffs.append(f"{k}:{d:+.3f}")
    lines.append("Denom deltas: " + (", ".join(d_diffs) if d_diffs else "none"))
    if ma.get("error_breakdown") and mb.get("error_breakdown"):
        eba, ebb = ma["error_breakdown"], mb["error_breakdown"]
        ekeys = ("wrong_denom_localized", "duplicate_detection", "spurious_on_positive",
                 "spurious_on_negative", "missed_unlocalized")
        lines.append("Error deltas: " + ", ".join(f"{k}:{ebb[k] - eba[k]:+d}" for k in ekeys))
    if row_b.get("reasons"):
        lines.append("Decision reasons: " + "; ".join(row_b["reasons"]))
    return "\n".join(lines)


def build_nomination(rows, runs_dir):
    kept = kept_rows(rows)
    if not kept:
        raise ValueError("no baseline or kept candidate in ledger")
    base, best = kept[0], kept[-1]
    snap = Path(runs_dir) / f"{best['candidate']}.py"
    if not snap.is_file() or digest(snap.read_bytes()) != best["candidate"]:
        raise ValueError(f"missing or corrupted snapshot for {best['candidate']} at {snap}")
    bm, best_m = base["metrics"], best["metrics"]
    weakest = sorted(best_m["denom_f1"].items(), key=lambda kv: (kv[1], int(kv[0])))[:3]
    out = {
        "candidate_sha256": best["candidate"],
        "snapshot": str(snap),
        "baseline_sha256": base["candidate"],
        "trials_logged": len(rows),
        "kept_trials": len(kept) - 1,
        "score": round(best_m["score"], 4),
        "gain_vs_baseline": round(best_m["score"] - bm["score"], 4),
        "p95_ms": round(best_m["p95_ms"], 2),
        "negative_fp_rate": best_m.get("negative_fp_rate"),
        "hard_negative_fp_rate": best_m.get("hard_negative_fp_rate"),
        "weakest_denoms": {k: round(v, 4) for k, v in weakest},
        "error_breakdown": best_m.get("error_breakdown"),
        "release_floor_gaps_overall": release_floors(best_m),
        "holdout_command": (
            f".venv/bin/python -m research.run --suite holdout --data /srv/private/tugrik-round2 "
            f"--reference detector.py --candidate {snap}"
        ),
    }
    if best_m.get("benchmarks"):
        out["benchmark_scores"] = {k: round(v["score"], 2) for k, v in best_m["benchmarks"].items()}
        if "realistic-v1" in best_m["benchmarks"]:
            out["release_floor_gaps_realistic"] = release_floors(best_m["benchmarks"]["realistic-v1"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=LOGGED_SUITES, default="dev",
                        help="select default ledger directory for this suite (ignored if --runs is given)")
    parser.add_argument("--runs", type=Path, default=None, help="explicit ledger directory")
    parser.add_argument("--trial", type=int, default=None, help="inspect 1-indexed trial instead of incumbent")
    parser.add_argument("--compare", type=int, nargs=2, metavar=("A", "B"),
                        help="diff two 1-indexed trials")
    parser.add_argument("--last", action="store_true", help="diff the latest trial against its comparator")
    parser.add_argument("--nominate", action="store_true", help="print verified nomination summary")
    parser.add_argument("--json", action="store_true", help="emit JSON output")
    args = parser.parse_args()
    runs_dir = args.runs if args.runs is not None else default_runs_dir(args.suite)
    try:
        rows = load_ledger(runs_dir)
        if args.nominate:
            nom = build_nomination(rows, runs_dir)
            if args.json:
                print(json.dumps(nom, indent=2, sort_keys=True))
            else:
                print(f"Nominated SHA-256: {nom['candidate_sha256']}")
                print(f"Snapshot:          {nom['snapshot']}")
                print(f"Score:             {nom['score']:.2f}/100 ({nom['gain_vs_baseline']:+.2f} vs baseline)")
                if "benchmark_scores" in nom:
                    print("Benchmarks:        " + ", ".join(f"{k}={v:.2f}" for k, v in nom["benchmark_scores"].items()))
                print(f"Latency p95:       {nom['p95_ms']:.1f} ms")
                print(f"Neg FP / Hard FP:  {_fmt_pct(nom['negative_fp_rate'])} / {_fmt_pct(nom['hard_negative_fp_rate'])}")
                print(f"Trials logged:     {nom['trials_logged']}/{ROUND_TRIALS} ({nom['kept_trials']} keeps)")
                print("Weakest denoms:    " + ", ".join(f"{k}={v:.3f}" for k, v in nom["weakest_denoms"].items()))
                if nom.get("error_breakdown"):
                    eb = nom["error_breakdown"]
                    print(f"Remaining errors:  wrong_denom={eb['wrong_denom_localized']}, dup={eb['duplicate_detection']}, "
                          f"spurious_pos={eb['spurious_on_positive']}, spurious_neg={eb['spurious_on_negative']}, "
                          f"missed_unloc={eb['missed_unlocalized']}")
                print("Floors (overall):  " + ("PASS" if not nom["release_floor_gaps_overall"] else "; ".join(nom["release_floor_gaps_overall"])))
                if "release_floor_gaps_realistic" in nom:
                    g = nom["release_floor_gaps_realistic"]
                    print("Floors (realistic): " + ("PASS" if not g else "; ".join(g)))
                print(f"Holdout command:   {nom['holdout_command']}")
            return 0
        if args.compare:
            a, b = args.compare
            if not (1 <= a <= len(rows) and 1 <= b <= len(rows)):
                raise ValueError(f"trial indices must be in 1..{len(rows)}")
            print(format_diff(rows[a - 1], rows[b - 1], a, b))
            return 0
        if args.last:
            last = rows[-1]
            comp_sha = last.get("compared_to")
            comp_idx = next((i for i in range(len(rows) - 1, 0, -1) if rows[i - 1]["candidate"] == comp_sha), None)
            if comp_idx is None:
                print(format_detail(last, label=f"Trial #{len(rows)}"))
            else:
                print(format_diff(rows[comp_idx - 1], last, comp_idx, len(rows)))
            return 0
        if args.json:
            kept = kept_rows(rows)
            print(json.dumps({"runs_dir": str(runs_dir), "trials": len(rows),
                              "incumbent": kept[-1] if kept else None, "history": rows},
                             indent=2, sort_keys=True))
            return 0
        print(format_table(rows, runs_dir))
        print()
        if args.trial is not None:
            if not 1 <= args.trial <= len(rows):
                raise ValueError(f"trial must be in 1..{len(rows)}")
            print(format_detail(rows[args.trial - 1], label=f"Trial #{args.trial}"))
        else:
            kept = kept_rows(rows)
            if kept:
                print(format_detail(kept[-1], label="Incumbent"))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Report error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
