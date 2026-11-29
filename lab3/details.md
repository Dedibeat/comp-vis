# Lab 3 — Mongolian Tugrik Recognition (classical CV only)

Constraint: no training / machine learning. Only classical techniques
(color analysis, geometry, local features, template matching).

---

## 1. Banknotes in circulation

Source: [Mongolbank — banknotes in circulation](https://www.mongolbank.mn/en/p/1416),
[Wikipedia — Mongolian tögrög](https://en.wikipedia.org/wiki/Mongolian_t%C3%B6gr%C3%B6g)

| Denom. | Size (mm) | Aspect | Main color      | Portrait        | Versions / notes                                  |
|-------:|-----------|-------:|-----------------|-----------------|---------------------------------------------------|
| 1      | 115×57    | 2.02   | yellow-brown    | lion (none)     | 1993, 2008, 2014, 2019                            |
| 5      | 120×59    | 2.03   | orange          | Sükhbaatar      | 2008, 2014                                        |
| 10     | 125×61    | 2.05   | green           | Sükhbaatar      | many reprints up to 2020                          |
| 20     | 130×64    | 2.03   | reddish purple  | Sükhbaatar      | many reprints up to 2020                          |
| 50     | 135×66    | 2.05   | brown           | Sükhbaatar      | upgraded 2019, 2024 (windowed thread)             |
| 100    | 140×68    | 2.06   | violet          | Sükhbaatar      | 1993 … 2020                                       |
| 500    | 145×70    | 2.07   | green           | Chinggis Khaan  | 1993 … 2020                                       |
| 1,000  | 150×72    | 2.08   | blue            | Chinggis Khaan  | 1993 … 2020                                       |
| 5,000  | 150×72    | 2.08   | pink-purple     | Chinggis Khaan  | 2018, 2024 (+ 2024 commemorative 100-yr issue)    |
| 10,000 | 150×72    | 2.08   | gold-yellow     | Chinggis Khaan  | 2021: holographic Soyombo patch                   |
| 20,000 | 150×72    | 2.08   | lime + purple   | Chinggis Khaan  | 2006 issue withdrawn 2020-03-01; 2019/2022 stripe |

Möngö notes (10/20/50 möngö) exist but are not in practical use — ignore.

### Implications for the recognizer

- **Aspect ratio is almost constant (~2.0–2.08)**. It helps reject non-notes but
  does not discriminate denominations. Absolute size only works with a known scale.
- **1,000 / 5,000 / 10,000 / 20,000 share the same size** → must be separated by
  color + texture/features.
- **Color collisions:** 10 vs 500 (green), 20 vs 100 (purple), 1 vs 50 (brown/yellow).
  Portrait (Sükhbaatar vs Chinggis Khaan) and numerals resolve these.
- **Multiple print versions per denomination** → keep one template per version
  that is realistically in circulation, front and back.
- Small denominations (1–20) have no modern security features; large ones have
  holograms / color-shifting stripes that cause specular highlights in photos.

---

## 2. Existing data

- **No public tugrik image dataset found** (Kaggle, Roboflow Universe, GitHub).
  Kaggle "banknote" datasets are the UCI authentication features — not images.
- **Template scans:**
  - [Wikimedia Commons — Banknotes of Mongolia](https://commons.wikimedia.org/wiki/Category:Banknotes_of_Mongolia)
    (~125 files, front/back of most notes). The category notes that currency is
    not protected by copyright under Art. 7 of Mongolia's copyright law (amended 2021-05-06).
  - [Numista](https://en.numista.com/207163) — per-version catalogue images.
- **Downloaded (done):** `python generate/fetch_data.py` pulls all 125 files of the
  Commons category into `data/raw/commons/` (git-ignored, `manifest.csv` has
  license + author per file) and curates:
  - `data/templates/` — 22 templates, `<denom>_<side>.jpg`, every denomination
    front + back (`sources.csv` = provenance).
  - `data/real/images/` — 69 labeled test images (`labels.csv`):
    16 `photo` (camera shots, mostly 1–100₮), 43 `scan` (other print years / worn),
    5 `specimen` (SPECIMEN overprint), 5 `variant` (20,000₮ 2019 upgrade,
    10,000₮ 2021 and 5,000₮ 2024 commemoratives).
  - Excluded: möngö notes, pre-1993 notes, museum/display photos, vignettes.
- **Known gaps in downloaded data:**
  - 10,000₮ and 20,000₮ templates are low-res (~800 px wide); the 20,000₮
    template is the **2006 issue (withdrawn 2020)** — no hi-res scan of the
    current 2019/2022 version exists on Commons.
  - Some templates have white margins (e.g. `1_back`, `5_back`) → crop to the
    note border before using them.
  - No camera photos of 500₮ – 20,000₮ besides one 500₮ → own photos needed.
- **Own capture (recommended):** one of each denomination = 36,686₮ total.
  - Flat scans of front + back → templates.
  - 20–50 phone photos per note (varied backgrounds, lighting, folds,
    occlusion, multiple notes) → **real test set**. Final accuracy is reported here.

---

## 3. Data generation

Synthetic data is **not** for training (not allowed); it is a controlled
**stress test** with exact ground truth (label + 4 corners).

### Option A — 2D augmentation (OpenCV / numpy) — start here

- Random homography (rotation, scale, perspective)
- Paste onto random backgrounds (tables, hands, fabric)
- Brightness / gamma / color-temperature shift, shadow gradients, specular blobs
- Gaussian + motion blur, noise, JPEG compression
- Partial occlusion and cropping; multiple notes per image
- Mild bending via `cv2.remap` with sine / polynomial displacement field

### Option B — Blender / BlenderProc (more realistic)

**Runnable prototype (Blender 5.3, no pip dependencies).** Open
`data/synthetic/blender/prototype/prototype.blend` to inspect the packed scene.
From `lab3/`, render a new batch into a directory that does not exist yet:

```bash
blender -b --factory-startup --python-exit-code 1 -P generate/blender_render.py -- \
  --out data/synthetic/blender/run01 --count 22 --seed 42 --save-scene
```

Each block of 22 notes covers all 11 denominations on both sides, in shuffled
order. By default each image has one fully visible flat or curled note. `labels.csv` names
files under `images/`; corner coordinates are in pixels from the image's
top-left, clockwise starting at the visible scan's top-left. Template credits
are in `data/templates/sources.csv`. For an RTX 4070, append
`--device OPTIX --samples 48 --width 1024`. Batch rendering does not need MCP;
the optional live Blender Lab MCP bridge runs with `blender -b -c blender_mcp`.

Append `--double-fold` for a note opened again after two right-to-left folds.
The centerline and the two quarter-width lines retain rounded vertical creases.
The whole note is exposed; the lifted panels cast their own shadows.
`--cross-fold` instead keeps the note stacked with a perpendicular second crease.
New labels distinguish these via `fold_axes` (`parallel` or `cross`).
The old `data/synthetic/blender/double-fold/` example is a cross-fold;
`data/synthetic/blender/released-double-fold/` is the corrected example. In the cross-fold mode both
printed faces can appear: `side` identifies the upward-facing scan *before*
folding, not a single visible side. The four `(x, y)` pairs follow the original
scan corners, not the folded silhouette. `visible1` through `visible4` are
camera line-of-sight flags for those physical corners (1 = unobstructed).

Use `--double-fold --notes 4` for four opened notes scattered on the same table.
`--notes` accepts 1 to 8; `--count` still counts images. Each note gets its own
rotation, position, and uniformly sampled fold height multiplier (default
0.05 to 2.5). `--strength 1 1` fixes every note to the original profile;
`--strength 0 0` gives a flat control. The seed reproduces the layout and folds.
Footprints are kept separate unless `--stack` is passed: then notes land over
earlier notes as rigid creased sheets, with mesh intersections checked before
rendering. `--append` adds numbered images and label rows to an existing batch
without replacing the prototype. Use a new seed for a new arrangement.
Each CSV row describes one note:
group by `file` and distinguish by `instance`; `fold_strength` records its multiplier.

### Paired benchmark presets (evaluation only)

| Tier | Independent base scenes | Views per scene | Images |
|---|---:|---:|---:|
| small | 50 | 4 | 200 |
| medium | 125 | 8 | 1,000 |

Both use all 11 denominations and both sides, 640x480 output, and separate
scene seeds. Small scenes 0-24 compare clean, dim/noisy, directional motion
blur and a partial shadow. Scenes 25-49 use oak, linen, slate, marble and
terrazzo (five scenes each), plus a clean view and three effects rotated
among those original degradations, warm/cool cast, defocus, JPEG compression,
and dim light plus motion. Surface names are in the conditions' JSON parameters.
Medium uses all eight views for every scene, a wider released-crease range and
more multi-note scenes (up to four notes; at most one lightly overlapping pair).
Variants are paired observations, not independent scenes. Group by `base_id`
for comparisons and keep an entire group together in any evaluation split.

On the RTX machine, copy `generate/` and `data/templates/` with their relative
paths intact. Use Blender 5.3 with an OptiX-capable driver; the second command
uses ordinary Python with NumPy and Pillow. From `lab3/`:

```bash
blender -b --factory-startup --python-exit-code 1 -P generate/benchmark_scenes.py -- \
  data/synthetic/benchmark-bases --tier both --device OPTIX --resume
python3 generate/benchmark_images.py data/synthetic/benchmark-bases data/synthetic/benchmark --tier both
```

Either stage accepts `--tier small` or `--tier medium`. Copy the partial
`benchmark-bases/` directory too if you want `--resume` to reuse existing
labeled renders. Export writes into new `small/` and `medium/` directories;
it does not overwrite an existing export. For an original 100-image small
export, resume the small Blender tier, then use `--tier small --extend-small`
on the export command to append only scenes 25-49. `conditions.csv` has one row per
image with effect parameters, and `labels.csv` has one row per note with corner
and visibility labels. No effect changes image coordinates.

### Photographic paper study (separate from benchmark)

The **small benchmark** also includes 22 `soft_paper_030` images, one for
each denomination and side (200 paired-condition images + 22 standalone
views = 222). These use the same fiber shader and static sheet solver as the
study below, on linen, with Cycles and a 50 mm thin lens on a 36 mm-wide
sensor, nine aperture blades and f/8. Corner coordinates refer to the
settled sheet, not the undeformed scan. To reproduce after exporting the 200:

```bash
blender -b --factory-startup --python-exit-code 1 -P generate/paper_study.py -- \
  --out data/synthetic/benchmark-bases/soft030 --benchmark --samples 64
python3 generate/benchmark_images.py data/synthetic/benchmark-bases data/synthetic/benchmark \
  --tier small --append-soft-paper
```

**Paper optics (`matte_cotton_v1`).** The [Bank of Mongolia](https://www.mongolbank.mn/en/banknote)
lists cotton for the 20,000 togrog and identifies optical security features separately.
The [ECB's banknote quality study](https://www.ecb.europa.eu/pub/pdf/scpops/ecb.op204.en.pdf)
also notes that circulation can reduce gloss on euro notes. Neither gives a
Tugrik paper-body BRDF. The model uses IOR 1.55 as a cellulose-fibre proxy
([paper scattering study](https://library.imaging.org/admin/apis/public/api/ist/website/downloadArticle/jist/53/2/art00002)).
At a smooth air/fibre interface this implies about 4.65% normal-incidence
Fresnel reflection; it is **not** a measured reflectance for a whole banknote.
For the rough printed sheet, use Principled Specular IOR Level 0.18,
roughness 0.84-0.95 and zero sheen. These are conservative shader estimates,
not gloss units or a fit to a measured note. Paper gloss is angle-specific
([ISO 8254-1](https://www.iso.org/standard/41605.html)); the scan supplies
diffuse colour, not a spatial security-foil reflection mask. Keep exposure,
lens, lamp and substrate shape fixed when comparing versions.

```bash
blender -b --factory-startup --python-exit-code 1 -P generate/paper_study.py -- \
  --out data/synthetic/blender/my-paper-study --denom 1000 --softness 0.12 0.90 --save-scenes
```

The 1200 px matched pair uses Cycles, a bundled sky environment, a large
window-like area light and optical depth of field. A finite-difference plate
model settles the same pre-creased sheet under gravity above a rumpled linen
height field. `--softness` ranges from 0 (stiff) to 1 (limp); the presets are
illustrative, not material measurements. This is a static, small-slope contact
approximation, not a cloth animation. Finite edge thickness, procedural fibers,
ink relief and spatially varying roughness supplement the original front scan;
the underside is plain paper in this front-view study. The uploaded references
are not used as textures. `labels.json` records corner projections, visibility,
rigidity and the gap above the contact floor for each render.

**Possible extensions:**

- Tool: plain `bpy` or [BlenderProc2](https://joss.theoj.org/papers/10.21105/joss.04901.pdf) (`pip install blenderproc`)
- Note = subdivided plane at real mm size; front scan on one face, back on the
  other (backface / Mix shader)
- Deformation: Wave / Simple Deform / Displace (noise texture) modifiers;
  cloth sim dropped on a surface for creases and crumples
  (cf. [SyntheticDoc](https://arxiv.org/pdf/2609.15503), [Sim2Real Docs](https://ar5iv.labs.arxiv.org/html/2112.09220))
- Domain randomization: HDRI lighting (Poly Haven, CC0), table textures,
  camera pose / focal length, depth of field, paper roughness / sheen
- BlenderProc exports masks, projected corner keypoints, camera matrices
- Caveat: renders look cleaner than reality (sim2real gap) → always validate on real photos

---

## 4. Classical methods from the literature

| Method | Result | Source |
|---|---|---|
| SIFT / SURF / ORB vs templates + homography filter | 92.6% / 93.1% / 89.2% on 700 imgs (IDR) | [Petra](https://publication.petra.ac.id/index.php/teknik-informatika/article/view/5124) |
| Color SIFT vs gray SIFT | color better in speed and accuracy (JOD) | [JKSU](https://doaj.org/article/91fa2299ad5240cb9fb2ba6c11d6611b) |
| Template matching + dominant HSV hue check | hue confirms TM prediction (BRL) | [SBC](https://sol.sbc.org.br/index.php/imxw/article/download/35232/35022) |
| SURF component-based matching | 100% on own dataset | [CCNY 2011](https://media-lab.ccny.cuny.edu/YLTCCNYHomepage/Publications/wocc2011_Banknote.pdf) |

### Planned pipeline

1. **Localize:** edges / contours → quadrilateral fit (`approxPolyDP`) →
   perspective warp to canonical size (e.g. 600×288).
2. **Gate:** aspect ratio check (reject non-notes).
3. **Color:** HSV hue histogram vs per-template histograms → shortlist top-k.
4. **Features:** ORB (or SIFT) matching against shortlisted templates,
   front and back, RANSAC homography; score = inlier count.
5. **Tie-break (optional):** template-match the printed numerals in fixed regions.
6. **Fallback** when localization fails: feature matching on the full image
   (handles folded / partially visible notes).

---

## 5. Repository structure

```
lab3/
├── CLAUDE.md
├── details.md                 # this file
├── .gitignore                 # data/raw/
├── data/
│   ├── raw/commons/           # all Commons downloads + manifest.csv (git-ignored)
│   ├── templates/             # 22 clean scans: <denom>_<side>.jpg + sources.csv
│   ├── backgrounds/           # background photos for synthetic compositing
│   ├── hdri/                  # HDRI maps for Blender lighting
│   ├── real/                  # test set (Commons now, own phone photos later)
│   │   ├── images/            # <denom>_<side>_<kind>_<n>.jpg
│   │   └── labels.csv         # file, denom, side, kind, source_file, license, author, source_page
│   └── synthetic/
│       ├── aug2d/             # Option A output: images/ + labels.csv
│       └── blender/           # Option B output: images/ + labels.csv (+ masks/)
├── generate/
│   ├── fetch_data.py          # download Commons category + curate templates / test set
│   ├── augment_2d.py          # Option A generator
│   └── blender_render.py      # Option B (run via `blender -b`)
├── src/
│   ├── localize.py            # contour / quad detection + perspective warp
│   ├── color.py               # HSV histograms, hue comparison
│   ├── features.py            # ORB/SIFT extraction, matching, RANSAC scoring
│   ├── templates.py           # load templates, precompute histograms + descriptors
│   └── recognize.py           # full pipeline: image → (denomination, side, score)
├── eval/
│   ├── evaluate.py            # accuracy, confusion matrix, per-condition breakdown
│   └── results/               # metrics, confusion matrices, failure examples
├── notebooks/                 # exploration / visualization (optional)
└── report/                    # LaTeX report (as in lab2)
```

### Naming conventions

- Templates: `<denom>_<side>.jpg`, e.g. `20000_front.jpg`; add a year suffix
  (`20000_2022_front.jpg`) when a second print version is added
- Real test images: `<denom>_<side>_<kind>_<n>.jpg`, kind ∈ photo / scan / specimen / variant
- Synthetic labels CSV columns: `file, denom, side, x1, y1, x2, y2, x3, y3, x4, y4`
  (corners clockwise from top-left)
- Synthetic files also record augmentation params (angle, blur, light, bend)
  so evaluation can break accuracy down per condition.
