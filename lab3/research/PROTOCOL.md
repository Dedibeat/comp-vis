# What a score means

This borrows the single editable file, fixed evaluator, bounded experiments
and keep/discard ledger from [Karpathy's autoresearch](https://github.com/karpathy/autoresearch/blob/master/program.md).
Here the experiment is **inference**, not training: fix the CPU, references
and images, optimize localized recognition, and bound latency. Repeated
adaptive queries can overfit even without training a model; see
[Blum & Hardt, *The Ladder*](https://proceedings.mlr.press/v37/blum15.html).
We use a public feedback set and one curator-only final nomination, not the
Ladder algorithm or a claim of statistical significance.

Round 1 (`research-runs/trials.jsonl`, `--suite dev-r1`) is preserved
unchanged. Round 2 (`judge_version = "r2"`, default ledger `research-runs/r2/`)
adds the `stress-v2/piles` and `realistic-v1` benchmarks, per-benchmark and
extended stress guards, hard-negative protection, and structured failure
diagnostics.

## Objective and guards (round 2)

**Maximize weighted composite macro denomination F1, on a 0-100 scale.** In
each image, a match needs the correct denomination and convex **polygon
IoU >= 0.50** with a labeled note. Maximum-cardinality one-to-one matching
prevents two guesses from taking credit for one note. Wrong values cost both an
FP and an FN; duplicates and hallucinations are FPs, missed notes are FNs. Side
is diagnostic because turning a note over does not change its cash value.

Within each benchmark's broad set (excluding the deliberately oversampled
`matched50100` family), sum TP, predicted count and true count per denomination,
weighting each image by `1 / number_of_views_of_its_base_id`, compute
`F1 = 2 * TP / (predicted + true)`, and average equally over all 11
denominations. On multi-benchmark suites (`dev` and `dev-full`), the composite
score weights each benchmark's broad-set macro F1:

- `realistic-v1` (**50%**): physically settled 3D Cycles scenes, alternate
  physical specimens, hard negatives, and 2-6 note piles.
- `stress-v2` (**30%**): multi-note piles balanced across four occlusion bands
  (`separated`, `light`, `medium`, `heavy`), repeated values, and 50+100 stacks.
- `small` (**20%**): Round 1 regression anchor across all 11 denominations,
  camera degradations, and matte soft-paper views.

On single-benchmark suites (`dev-r1`, `stress-v2`, `realistic-pilot`,
`realistic-full`, `holdout`), the score reduces identically to that benchmark's
broad-set macro F1.

Also reported: raw TP/FP/FN, macro precision/recall, per-denomination F1 and
weakest denomination, exact-scene rate, mean matched polygon IoU, side accuracy
on matches, occlusion-band F1 (`separated`/`light`/`medium`/`heavy`), pile
archetype F1, instance recall by physical occlusion depth and by specimen
provenance (`reference_scan` vs `alternate_specimen`), a lossless error
decomposition (`wrong_denom_localized`, `duplicate_detection`,
`spurious_on_positive`, `spurious_on_negative`, `missed_unlocalized`, plus top
denomination confusion pairs), and a separate layout-balanced `matched_50_100`
diagnostic (`50_as_100`, `100_as_50`, numeral-vs-artwork drop).

Slices use pooled instance F1 weighted by base group **within that slice**.
`multi` means at least two notes; `overlap` means projected note-note
intersection >= 1% of the smaller note's quad or verified occlusion >= 1%
(`light`/`medium`/`heavy` bands); `heavy_overlap` means `heavy` band (35-55%
occlusion) or projected overlap >= 35% when band labels are absent; `blur`
pools `motion`, `defocus`, and `dim_motion`.

| Rule | Consequence |
|---|---|
| All images (including `matched50100`) must return valid, finite, in-frame convex quads (max 32 predictions), or `[]` | Crash, timeout, oversized/malformed response or inconsistent replay invalidates the whole run |
| CPU only, 1 logical core, 5 s cold start including scan preparation; 2 s hard limit per image | No hiding query work in unmeasured initialization or dropping slow images |
| `p95 <= 500 ms`; overall negative false-alarm rate `<= 10%` **and** every benchmark with negatives (including `realistic-v1` hard negatives) `<= 10%` | A fast detector that always guesses, an accurate but too-slow one, or one that fails on photorealistic receipts/cards cannot win |
| Guarded stress slices (`shadow`, `white_balance`, `overlap`, plus `heavy_overlap`, `low_light`, `blur` whenever >= 5 groups) each within 0.02 of both anchor and current incumbent | An aggregate gain cannot hide a stress regression |
| Each component benchmark (`small`, `stress-v2`, `realistic-v1`) within 2.0 macro points of both anchor and incumbent; on `dev-full` / `realistic-full` (>= 8 matched 50/100 layouts), matched 50/100 accuracy within 0.05 | Cannot trade realistic 3D generalization for synthetic overfitting |
| Gain `>= 0.25` composite points, **or** no score loss and `>= 15%` lower p95 | Speed-only gains must repeat in a fresh incumbent/candidate pair; smaller changes are discarded |
| Private release (`holdout`) additionally needs score `>= 80`, core stress F1s (`shadow`, `white_balance`, `overlap`) `>= 0.60`, `heavy_overlap >= 0.50` (when >= 3 groups), every denomination F1 `>= 0.50`, and negative FP `<= 10%` | Merely improving on a weak baseline is not a deployment claim |

These are predeclared engineering targets, not estimates of human-level
accuracy. If a curator changes them, version the judge and start a new round.
The 20 s/image classroom figure is anecdotal; a speedup claim needs the
comparator on the same images, resolution, timing boundary and hardware.

## Which data count

- **Smoke (`--suite smoke`):** 11 constructed note scenes and 12 no-note
  controls from tracked scans without Blender. Plumbing only; unlogged.
- **Public dev (`--suite dev`, default):** 428 images / 171 base groups / 716
  notes across `benchmark/small` + 12 synthetic controls (234 images),
  `stress-v2/piles` (96 images, 48 pile groups across 4 occlusion bands), and
  `realistic-v1/pilot` (98 images, 39 groups including 6 hard-negative groups,
  20 3D pile groups, 86.75% alternate physical specimens, and 2 matched 50/100
  layouts). Default ledger: `research-runs/r2/`.
- **Public dev full (`--suite dev-full`):** same composite protocol substituting
  the 500-image `realistic-v1/full` render (830 images / 302 base groups total)
  once rendered on an RTX host. Default ledger: `research-runs/r2-full/`.
- **Standalone / legacy suites:** `--suite dev-r1` (Round 1 small + controls),
  `--suite stress-v2` (piles + controls), `--suite realistic-pilot`, and
  `--suite realistic-full`. Each logged suite writes to its own ledger under
  `research-runs/<suite>/` and enforces the 30-trial cap.
- **Private release (`--suite holdout`):** independent annotated phone captures,
  not a random split of camera variants, a public Blender seed (including
  medium or realistic-v1), or copies of the reference scans. Collect different
  physical notes, print years, cameras, surfaces and sessions. Include cast
  light, partial shadows, diffuse light, substantial overlaps with repeated
  denominations, and hard negatives such as receipts or foreign notes. Keep the
  entire physical scene/session out of development. The Commons
  `data/real/labels.csv` has no corner annotations; don't silently give a
  whole-image box to each of those photos.

## Timing and trust boundary

The judge reads the entire manifest. In random order it decodes JPEG/image
bytes in RAM to RGB and sends only pixels. Latency is parent wall time from
before decode through IPC, fork, detector work and the complete JSON response;
disk reads, scoring and one-time initialization are separate. A child forked
from the prepared template index handles one query, so consecutive variants
cannot share Python state. Reference scan arrays passed to `prepare()` and
input image arrays passed to `detect()` are read-only. Three repeated queries
(covering distinct benchmarks when multiple are present) must reproduce their
exact output. The worker has a 2 GiB per-process address-space limit. `p95_ms`
and `p99_ms` use the higher sample quantile. Use an idle, fixed reference host
for comparisons.

Logged suites append decisions under a file lock and archive the exact source
bytes by SHA-256. Judge version, suite, dataset, protected code and reference
scans are fingerprinted; host, CPU/core, runtime versions and sandbox mode are
checked before comparing to previous trials. New ledgers require the published
baseline hash. Exit codes: 0 = baseline/keep/smoke/promote; 1 = discard/reject;
2 = invalid/setup error.

**Local dev is not a security boundary.** The Python AST/import check catches
obvious mistakes (ML/DNN modules, disk/codec I/O, dynamic eval/reflection), not
arbitrary hostile Python or disguised learned weights. Someone with write
access can alter a local judge or ledger. Do not execute unreviewed submissions
on a personal account. The curator reviews the single source diff and
reconstructs the result in a trusted, clean checkout with the pinned
dependencies. Never accept agent-supplied metrics as final.

## Curator: one blind nomination

1. On a **separate Linux account/machine not accessible to research agents**,
   freeze the judge, 22 scans, shipped reference source, nominated source
   hash and capture protocol. Use a clean dedicated venv. Keep the public dev
   exports installed for the public/private duplication check (holdout checks
   pixel hashes and `base_id`s against `smoke`, `small`, `stress-v2`, and any
   installed `realistic-v1` tiers).
2. Outside the checkout and system/runtime mount paths, prepare `images/`,
   `conditions.csv` and `labels.csv`. Use 640x480 **stored pixels**, EXIF
   rotation baked in; annotate after resizing. `conditions.csv` enumerates
   every image exactly once with `file,base_id,condition`. Use `shadow` or
   `white_balance` for those conditions, `clean`/`other` as applicable, and
   **explicitly** `negative` for no notes. Use new group IDs, keeping related
   camera views together. `labels.csv` has one row per note:

   ```csv
   file,base_id,condition,instance,denom,side,x1,y1,x2,y2,x3,y3,x4,y4
   frame001.jpg,sessionA-layout2,shadow,0,500,front,60,110,339,110,339,249,60,249
   ```

   Use perimeter order even when a corner is occluded. This round assumes the
   full projective quad lies in-frame; do not mix in unscorable fully hidden
   or severely cropped notes. Review annotations independently. Require at
   least three independent groups per denomination and stress slice, and ten
   negative groups (more is better). The judge rejects duplicate decoded
   pixels across public/private or within private and reused public base IDs.
   It cannot detect every near-duplicate or certify that group IDs are honest.
3. Preflight isolation with **public** inputs:

   ```sh
   .venv/bin/python -m research.run --suite smoke --sandbox
   ```

   Requires `bwrap` with working unprivileged user/network namespaces and a
   `/usr`-based Python venv. The worker sees a private PID/network namespace,
   read-only runtime, worker script, candidate and individual approved scans;
   no checkout, annotations, host home, GPU or dataset mount. Use a dedicated
   judge host with no secrets in the mounted runtime. Some Ubuntu AppArmor
   profiles disallow namespace creation; use a provisioned judge VM rather
   than disabling isolation. Holdout **never** falls back to local mode.
4. Verify the nominated hash (`.venv/bin/python -m research.report --nominate`),
   then run once in the trusted checkout:

   ```sh
   .venv/bin/python -m research.run --suite holdout --data /srv/private/tugrik-round2 \
     --reference detector.py --candidate /srv/submissions/nominated.py
   ```

   The curator owns the private directory; `nomination.json` is created
   exclusively **before** candidate execution, including attempts that fail.
   Keep the result in curator-owned records. Return only the final aggregate
   decision/score, no private images, identities, raw worker output or
   per-image feedback. Do not patch and resubmit to this same set. Rotate to a
   fresh sealed collection for the next research round.
