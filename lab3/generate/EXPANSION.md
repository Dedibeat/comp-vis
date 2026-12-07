# Synthetic expansion: test what makes a tugrik photo hard

The next useful image is not another tint of the same render. It is a scene
that can tell us **why** a detector missed a note. Round 1 has 222 rendered
images but only five independent layouts with overlapping notes. We also know
that the baseline sometimes reads 50 as 100 even when given the true corners.
Build a separate `stress-v2` evaluation set around those two questions. Keep
round 1, its 22 detector references, scores and ledgers unchanged. Nothing in
this plan is training data.

## 1. Calibrate against a small public phone shoot

Before rendering, take about 30 development photos across two phones, several
surfaces, and window, indoor lamp and mixed lighting. Include tilted shots,
worn notes, small piles and no-cash scenes. For a few setups take a second
shot with a gray card; don't leave a calibration target in the benchmark.
Reserve different physical notes and capture sessions for the private test.

Measure quantities we can reproduce at **640x480**: note long edge in pixels,
blur width across a printed edge, shaded/lit brightness ratio on the same
paper, and red/green and blue/green ratios on the gray card. Choose typical
and difficult presets from the observed ranges, not from whatever makes the
detector fail. Keep a contact sheet of real and rendered examples at detector
resolution. Thirty photos guide presets; they do not establish how often a
condition occurs in circulation.

## 2. Spend the render budget on independent layouts

Proposed first full release (the rows are disjoint):

| Family | Independent layouts | Images | What to vary |
|---|---:|---:|---|
| Single note | 66 | 132 | Three layouts per denomination and side. Rotate scale, camera angle, surface and wear across values. |
| Two to four notes | 48 | 96 | 12 separated layouts; 36 overlapping, with 12 each hiding 5-15%, 15-35% or 35-55% of a designated lower note. Include repeated values and both stack orders for 50 + 100. |
| Matched 50/100 challenge | 24 | 288 | 12 front and 12 back layouts. Swap the value and move an occluder as described below. |
| No tugrik present | 22 | 44 | Empty and busy surfaces, receipts with prices like 50 or 100, cards and patterned packaging. Put the same props in positive scenes too. |
| **Total** | **160** | **560** | Count a layout once, however many variants it has. |

Outside the matched challenge, make two views: a neutral reference and the
same layout with one assigned camera or light change. Balance shadow and
warm/cool cast across denominations, sides and overlap bands. Include a few
documented combinations that occur together in the phone shoot, such as dim
light plus motion. Do not apply every effect at maximum strength to every shot.

**The 50/100 experiment.** At the same apparent note size, pose, background
and exposure, render **each value** in three states: unobstructed, a receipt
edge covering one printed numeral, and that edge covering an equal area of
non-numeral artwork. Match the occluder's intrusion into the outer contour
as closely as possible so that loss of a digit is not just loss of a corner.
Rotate numeral locations across layouts, including the vertical value on the
back. Keep at least one other numeral readable in the scored cases. Make a
neutral and a shadowed **or** color-cast view of each state: `2 values x 3
states x 2 views = 12` images per layout, all under **one** `base_id`. This
lets us ask whether hiding the numeral hurts more than hiding the same area
of the shared portrait or horse artwork.

## 3. Put each variation in the right stage

- **Printed note:** Use rights-cleared scans of different physical specimens,
  starting with 50 and 100, including worn examples and different issue years
  where available. Record specimen, issue, source and license. Leave these
  extra textures out of the detector's reference library. With only one scan
  per side we can test lighting and pose, but not recognition of another
  printing. Do not simulate a new issue by recoloring an old one.
- **Blender scene:** Extend the scene presets for sampled poses, stack order,
  gentle curls, reopened wallet creases and real occluding objects. Cast
  shadows from a hand-shaped blocker or receipt using a light of finite size;
  their direction and softness should agree with the note's contact shadow.
  Use measured physical note sizes in ordinary scenes. Include front-lit,
  side-lit and mixed-light setups; avoid giving each value its own table,
  wear pattern or lighting rig.
- **Camera export:** Use the cheap image stage for residual white-balance
  errors, exposure, motion blur, sensor noise, downsampling and one final JPEG
  encode. Apply exposure/channel gains in linear light before the display
  tone curve. Do not use a global orange tint as a substitute for a warm lamp
  on one side and daylight on the other. Reuse a render for pixel-only effects;
  re-render and re-project labels when the camera, note or occluder moves.

## 4. Verify the labels before scaling

Start with **12 pilot layouts**: two singles, four multi-note (one separated
and one per overlap band), four matched 50/100 layouts, and two negatives.
That is 64 images. Expand only after these checks pass:

1. Overlay instance IDs and the four physical corners **at final resolution**.
   For each note, render a visible instance mask and a mask of the same posed
   note with other occluders removed. Measure `1 - visible_pixels / alone_pixels`
   for the overlap bands, rather than trusting the requested placement or using
   rectangle overlap as a proxy. Project annotated numeral regions to check
   which one was actually covered. Masks are judge-only, never detector inputs.
2. Check every pilot overlay by eye. Require in-frame convex quads, no
   intersecting sheets or floating corners masquerading as occlusion, and no
   unlabeled notes. An explicit negative has zero instances. Keep out-of-frame
   corners, folded-over notes without a meaningful quad, and cases nobody can
   identify in a separate **unscored** collection; report exclusion counts.
3. Compare the contact sheets and measured ranges with the public phone shoot.
   Check for scan margins, perfectly sharp pasted edges, identical crease
   marks, or a color cast that predicts the value. Correct generator or label
   defects, not scenes on which a detector honestly fails.

For the full export retain `conditions.csv` (one row per image) and `labels.csv`
(one row per note). Add a curator-only sidecar keyed by `file,instance` for
specimen ID, stack depth, visible fraction and numeral visibility. Record scene
and effect seeds, asset hashes, render settings and generator revision. Audit
counts by **independent group**, value, side, stress and severity; check for
duplicate pixels and shared scene/specimen lineage across evaluation splits.

## 5. Report an answer, not just a bigger score

Publish broad-set macro F1, stress F1 and negative false alarms separately
from the deliberately oversampled 50/100 challenge. For that pair report
**50 to 100**, **100 to 50**, other wrong values and misses, in both neutral
and degraded views. Run once on full photos and once as an **unranked
diagnostic** with the true note quad supplied. A failure only on full photos
points first to localization; a new error on a known quad specifically when
the numeral is covered points to recognition. Compare within the matched
layout and report the number of layouts, not 288 independent observations.

The existing dev judge expects exactly the round-1 export. Review this set
first as a separate diagnostic, then freeze its manifest, checksums and
scoring policy before opening any new research round. Final acceptance still
belongs to unseen real phone photos, not fresh seeds from this generator.

## Realistic Cycles release (`realistic-v1`)

The full 3D Cycles implementation of this strategy lives in:

- `generate/realistic_paper.py` — six organic crease/curl models with arc-length
  contraction and Nesterov Kirchhoff-plate gravity draping across multi-note
  stacks (`settle_note_on_pile`) plus exact BVH zero-intersection verification.
- `generate/realistic_assets.py` — linear cotton-paper white-point calibration
  for all 22 reference scans plus 42 clean alternate physical specimen scans
  from `data/real/images/`, procedural Mongolian thermal receipts (with eBarimt
  QR codes and price distractors) and PVC cards, and verified numeral UV maps.
- `generate/realistic_materials.py` — `cotton_banknote_v2` (Oren-Nayar rough
  diffuse, fiber + intaglio relief, crease-attribute wear, security-thread
  glint, double-sided printing, 0.10 mm rim), six photorealistic tabletop PBR
  shaders (`walnut_desk`, `light_oak_table`, `glossy_quartz`, `rumpled_linen`,
  `matte_desk_mat`, `honed_concrete`), and six physical 3D lighting rigs using
  bundled HDRIs, mixed color temperatures and 3D shadow blockers.
- `generate/realistic_scenes.py` — deterministic `--tier pilot` (39 layouts,
  98 images) and `--tier full` (170 layouts, 500 images) Cycles renderer saving
  linear half-float OpenEXRs and verifying exact pixel-level `visible_fraction`,
  `occluded_by`, `border_visible_fraction`, `quad_mask_iou` and per-numeral
  visibility via 1-sample unfiltered Object-ID passes.
- `generate/realistic_export.py` & `generate/evaluate_realistic.py` — linear-light
  smartphone ISP (metering, linear motion/bokeh PSF, vignette, lateral CA, CMOS
  shot+read noise, filmic/AgX tone curve), judge-compatible `conditions.csv` /
  `labels.csv`, curator `metadata.csv` / `manifest.json`, visual verification
  overlay sheets, and overlap-band / pile-archetype / matched 50/100 reporting.

See `README.md` for the single-command `pilot` and remote RTX `full` render
instructions. The earlier planar 2D `stress_piles.py` prototype remains separate.
