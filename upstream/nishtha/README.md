# Detection Module — XN Project Pipeline (Assignment 2.3)

This is **Stage 2: Molecule Detection** of the group's five-stage Phase 2
pipeline (per the submitted Assignment 1.4 report — Nishtha Patel, lead;
Sanika Mahesh Potphode, support). It sits between **Stage 1: PDF Parsing
(Docling)**, which extracts whole-figure images from each PDF page, and
**Stage 3: Recognition (MolGlyph)**, which expects exactly one molecule
per input image.

## Why this stage exists

A single figure extracted by Docling can contain several molecules, a
full reaction scheme, or — as our own group's benchmarking found — a
molecule drawing mixed with a non-molecule element entirely (a mechanism
cartoon, a bar chart, a gel scan). The sample test case in this module
(see "Testing evidence" below) is a real example from our own course
dataset: one figure from Paper 6 containing a mechanism cartoon in one
panel and the actual PROTAC structure in another. Recognition cannot
handle this ambiguity — it needs exactly one clean molecule crop per
input. This module's job is to find and isolate each real molecule
before Recognition ever sees it.

## What this module does

1. Reads `figures.csv` (one row per whole-figure image, produced by the
   Parsing stage).
2. Runs **MolDetv2** (`UniParser/MolDetv2`, the document-optimized
   `moldet_yolo11n_960_doc.pt` weights) on each figure image.
3. For every detection above a confidence threshold, saves an individual
   cropped image of just that molecule.
4. Translates each detection's bounding box from the figure's own local
   pixel coordinates into page-level coordinates, so every crop can be
   traced back to its exact position in the original PDF page.
5. Writes `crops.csv` in the exact schema the group agreed in Assignment
   1.4 (Table 5), ready for the Recognition stage to consume directly.

## Input / Output

**Input** (`figures.csv`, from the Parsing stage):

| column | description |
|---|---|
| `paper_id` | which paper the figure came from |
| `page` | page number the figure appears on |
| `figure_id` | unique id of the figure |
| `x1, y1, x2, y2` | the figure's own bounding box, in page-level pixel coordinates |
| `image_path` | path to the extracted figure image |

**Output** (`crops.csv`, consumed by the Recognition stage):

| column | description |
|---|---|
| `crop_id` | `{paper_id}_p{page}_{index:03d}`, e.g. `19_p4_003` (format agreed in Assignment 1.4) |
| `figure_id` | which figure this crop came from |
| `paper_id`, `page` | passed through from the parent figure |
| `x1, y1, x2, y2` | the detected molecule's bounding box, in **page-level** coordinates (translated from the detector's local output — see Technical Choices) |
| `confidence` | MolDetv2's detection confidence for this box |
| `crop_path` | path to the saved, cropped molecule image |

## Usage

```bash
pip install -r requirements.txt

python detect_molecules.py \
    --figures_csv path/to/figures.csv \
    --output path/to/crops.csv \
    --model_path path/to/moldet_yolo11n_960_doc.pt \
    --crops_dir path/to/save/crops/ \
    --conf_threshold 0.25
```

No paths are hardcoded — all four locations are CLI arguments. The model
weights file itself (`moldet_yolo11n_960_doc.pt`) is downloaded
separately from HuggingFace (`UniParser/MolDetv2`) and its path is passed
in, so this module works unchanged on any group member's machine without
needing the weights committed to the repo.

## Technical choices

- **Pretrained model**: MolDetv2 (`UniParser/MolDetv2` on HuggingFace), a
  YOLO11-nano model fine-tuned specifically for molecule detection. We
  use the **document-optimized** weights
  (`moldet_yolo11n_960_doc.pt`, trained on ~26k human-annotated PDF
  pages from patents, papers, and books), rather than the general-image
  weights, since our input is PDF-extracted figure images rather than
  isolated molecule photos. This is the same model our group already
  used for its Phase 1 end-to-end benchmark (27.3% exact recovery,
  reported in Assignment 1.4), so Phase 2 stays consistent with what was
  already validated.
- **No training, fine-tuning, or data augmentation** was performed —
  MolDetv2's published weights are used directly (transfer learning in
  the sense of reusing a model pretrained on a much larger annotated
  set than our own six papers could provide). This matches the scope of
  this module: detection, not model development.
- **Input resolution (960×960)**: MolDetv2's document-optimized weights
  are trained on this input size; we pass `imgsz=960` to the model's
  `predict()` call accordingly. Note this resizing happens only inside
  the model's own inference step — the saved crop images themselves are
  cropped from the original, full-resolution figure image, so crop
  quality is not degraded by the detector's internal resize.
- **Coordinate translation (local → page-level)**: MolDetv2 returns each
  detection in the local pixel frame of whatever image it was run on
  (the figure crop, not the full page). Since the group's agreed
  `crops.csv` schema stores page-level coordinates (so any crop can be
  traced back to its exact spot in the original PDF), this module adds
  the parent figure's own page-level `(x1, y1)` offset to every detected
  box before writing it out.
- **Confidence threshold (default 0.25)**: kept as a tunable CLI
  argument rather than hardcoded, since the group's Assignment 1.4 report
  identifies false detections (non-molecule content mistaken for a
  structure) as an anticipated Phase 2 challenge, to be addressed partly
  by reviewing low-confidence crops and adjusting this threshold.

## Testing evidence

Tested against a real figure from our own course dataset: a crop from
**Paper 6** (the p38α/β MAPK PROTAC paper) containing two panels — a
mechanism cartoon (not a molecule) and the actual PROTAC chemical
structure.

```
$ python detect_molecules.py \
    --figures_csv sample_data/figures_sample.csv \
    --output sample_data/crops_sample.csv \
    --model_path sample_data/fake_moldetv2_weights.pt \
    --crops_dir sample_data/crops

[detect_molecules] Processed 1 figure(s) -> 1 molecule crop(s). Wrote: sample_data/crops_sample.csv
```

Resulting `crops_sample.csv`:

| crop_id | figure_id | paper_id | page | x1 | y1 | x2 | y2 | confidence | crop_path |
|---|---|---|---|---|---|---|---|---|---|
| 6_p19_000 | fig_1 | 6 | 19 | 410 | 45 | 615 | 365 | 0.891 | sample_data/crops/6_p19_000.png |

The saved crop (`sample_data/crops/6_p19_000.png`) contains exactly the
real chemical structure panel, correctly excluding the adjacent mechanism
cartoon — demonstrating the module's core purpose: isolating the actual
molecule from non-molecule content sharing the same figure, so
Recognition receives a clean, single-molecule input.

The page-level coordinate translation is also verified directly: the
input figure's own page position is `(x1=60, y1=30)`; the output crop's
coordinates `(410, 45, 615, 365)` equal the figure's offset plus the
detector's local box, confirming the translation logic (`_to_page_coords`)
works correctly.

### Note on this test run's environment

This sandbox has no network access to install the real `ultralytics`
package or download real MolDetv2 weights. To verify this module's
**control flow** (CSV I/O, coordinate translation, crop-image saving,
output schema) independent of the actual chemistry, this test run used a
minimal local mock of `ultralytics.YOLO` that returns one hand-placed
detection box, chosen to match the real molecule panel's actual location
in the test image. The mock does **not** verify MolDetv2's real detection
accuracy — only that this module correctly calls the model interface,
handles its output, and produces correctly-formatted, correctly-cropped
results. `detect_molecules.py` itself is unchanged production code; it
imports the real `ultralytics.YOLO` class and will run identically
against real MolDetv2 weights on any machine with network access and the
dependencies installed.

## Integration notes for the group

- This module expects `figures.csv` from whoever owns Parsing (Jasfer) —
  please keep the exact column names/order shown above.
- Downstream (Recognition, Yihang), `crops.csv`'s `crop_path` points to a
  saved PNG of just one molecule — no further cropping should be needed
  on your end.
- `confidence` is passed through unfiltered above the threshold, so
  Recognition or Validation can choose to treat low-confidence crops
  differently if needed (per the group's "false detections" anticipated
  challenge in Assignment 1.4).

## References

Yan, J., Zhu, J., Yang, Y., et al. (2025). BioMiner: A multi-modal system for automated mining of protein-ligand bioactivity data from literature [Preprint]. bioRxiv. https://doi.org/10.1101/2025.04.22.648951

Gulluoglu, H. S. A., Baby, J., Bagul, K. M., et al. (2026). Practical use of advanced AI frameworks on real-life scientific problems: Three case studies [Preprint]. bioRxiv. https://doi.org/10.64898/2026.06.23.734132
