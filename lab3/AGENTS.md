# Tugrik detector research loop

Find a fast classical method that returns **all** printed tugrik notes and
their denominations in a photo, including overlapping notes and unseen physical
specimens. No training, learned weights, pretrained features/OCR, or fitting a
classifier to the scans. The 22 licensed scans are the reference library, not a
training set.

## Experiment boundary

- Edit only `detector.py` (or a scratch copy passed via `--candidate`). Read
  `research/PROTOCOL.md` and the starting implementation before changing it.
- `prepare(templates)` gets `{(int_denom, "front"|"back"): read-only RGB uint8
  array}`; scan aspect ratio is preserved, longest edge at most 768 px. It may
  build a fixed, deterministic index of the supplied scans once (within the 5 s
  cold-start limit).
- `detect(rgb, state)` gets a single read-only `480 x 640 x 3` RGB uint8
  array. Return a JSON-compatible list of `{"denom": 500, "side": "front",
  "quad": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]}`. Corners go around the full
  projected note in either winding; start anywhere. Return `[]` for no cash.
- Use pixel content and those scans only. Allowed imports: `numpy`, `cv2`,
  `math`, `itertools`, `collections`, `functools`, `heapq`, `bisect`,
  `dataclasses`, `typing`. No file/network/clock/process I/O, GPUs, external
  services, extra dependencies, benchmark-derived lookup tables, image
  fingerprints, camera-order/seed tricks or query-to-query memory. No embedding
  labels, descriptors extracted from test pictures, or class/scene priors from
  the manifests. Do not change the judge, data, ledger or budget.
- Allowed tools include grayscale/color transforms, contours, classical
  descriptors, geometry, template matching and deterministic combinatorial
  search. A local annealing-style overlap resolver is an optional hypothesis,
  not a goal: compare to greedy selection under the same CPU budget. Remote
  quantum hardware and trained proposal generators are outside this benchmark.

## Round 2 objective and guards

`--suite dev` (default ledger `research-runs/r2/`) scores **428 images across
three benchmarks**, maximizing a weighted composite macro denomination F1
(0-100): `realistic-v1/pilot` (50%), `stress-v2/piles` (30%), and
`benchmark/small` + controls (20%). Use `--suite dev-full` once
`realistic-v1/full` is rendered.

A candidate is kept only if:
- All outputs are valid, deterministic, and within 5 s cold start / 2 s per
  image / `p95 <= 500 ms`.
- Overall negative false-alarm rate **and** per-benchmark negative FP rate
  (including `realistic-v1` photorealistic hard negatives) are each `<= 10%`.
- No guarded stress slice (`shadow`, `white_balance`, `overlap`,
  `heavy_overlap`, `low_light`, `blur`) regresses by > 0.02 below either the
  baseline anchor or current incumbent.
- No component benchmark (`small`, `stress-v2`, `realistic-v1`) regresses by
  > 2.0 macro points below anchor or incumbent.
- Composite score improves by `>= +0.25`, **or** score does not regress and
  `p95_ms` drops by `>= 15%` (verified by an automatic back-to-back rerun).

## One iteration

1. Use a dedicated worktree/scratch candidate. Run the README smoke command.
   Initialize the Round 2 ledger with the **unmodified** baseline `detector.py`
   unless `research-runs/r2/trials.jsonl` already exists. Always start the next
   experiment from the last `baseline` or `keep` row's `<candidate SHA>.py`,
   not the last attempted file.
2. Inspect the current incumbent and failure modes via:

   ```sh
   .venv/bin/python -m research.report
   ```

   Pick **one** concrete failure mode from the aggregate diagnostics —
   `error_breakdown` (`wrong_denom_localized` vs `missed_unlocalized` vs
   `duplicate_detection` vs `spurious_on_positive`), `top_confusions`,
   `specimen_recall` (`alternate_specimen` vs `reference_scan`),
   `occlusion_recall`, `band_f1`, `archetype_f1`, `matched_50_100`, or stress
   slices — and state a falsifiable hypothesis. Don't mine labels or hardcode
   scene exceptions.
3. Change that one algorithmic choice. Run `--suite smoke` for wiring, then
   from `lab3/`:

   ```sh
   .venv/bin/python -m research.run --hypothesis "Describe the change and predicted effect"
   ```

4. Read `decision`, `reasons`, per-benchmark scores, stress slices, error
   breakdown and `p95_ms` (or run `.venv/bin/python -m research.report --last`
   for a compact diff against the incumbent). `keep` advances the incumbent,
   `discard` does not, `invalid` earns no score. Do not omit bad trials. The
   authoritative local history is `research-runs/r2/trials.jsonl`; source
   snapshots are alongside it. Continue from the accepted snapshot on discard.
5. Stop at 30 logged trials including the baseline, or earlier if hypotheses
   run out. Do not start a new ledger or switch suites to evade the cap. Run:

   ```sh
   .venv/bin/python -m research.report --nominate
   ```

   Nominate one source hash and report its trade-offs, including remaining
   failures and any release-floor gaps on `realistic-v1`. Only the curator can
   promote it on unseen phone photos. Prefer the simpler explanation when
   results are indistinguishable.
