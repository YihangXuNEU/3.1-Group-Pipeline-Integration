# AAI6630 Group 5 · PDF-to-SMILES pipeline

Northeastern University, AAI6630 Applied Computer Vision, Assignment 3.1. Group 5 contributors are Sanika Mahesh Potphode, Nishtha Jatinhai Patel, Yihang Xu, and Jasfer David Gabriel.

Open [Group_5_Pipeline.ipynb](Group_5_Pipeline.ipynb) and scroll to **Section 3** for the saved tables and molecule crops. The integration report and presentation use this six-paper CPU run.

## Recorded results

| Configuration | Exact matches | Exact recovery |
| --- | ---: | ---: |
| [Phase 1 six-paper baseline](data/phase1/course_benchmark_summary.csv) | 60 / 220 | 27.3% |
| [Integrated Docling front end](results/metrics_docling.csv) | 58 / 220 | 26.4% |
| [Whole-page direct extraction](results/metrics.csv) | 61 / 220 | 27.7% |
| [Whole-page extraction with course reconstruction](results/metrics_with_assembly.csv) | 192 / 220 | 87.3% |

The whole-page run covered 104 pages and produced 252 direct crops. Reconstruction on Papers 2, 4, and 19 added 161 validated candidates. Final unique-prediction precision was **90.1%** (192 / 213). See the [run metadata](results/run_metadata.json), the [AST487 and Dasatinib matches](results/examples/paper1_reference_matches.csv) and their [saved crops](results/examples/), and the [compound 11a assembly row](results/examples/paper19_compound_11a_assembly.csv) and [scored match](results/examples/paper19_compound_11a_match.csv).

## Setup on Windows

Use Python 3.12 x64. In PowerShell, open this folder and run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m notebook
```

In VS Code, choose `.venv\Scripts\python.exe` as the notebook kernel. Keep the course files and model weights in your local checkout at these paths.

| Files | Local path and source |
| --- | --- |
| Six course PDFs | Extract `1.pdf`, `2.pdf`, `4.pdf`, `6.pdf`, `16.pdf`, and `19.pdf` from the course dataset into `data/pdfs/`. |
| Course answer key | Put the supplied reference CSV at `data/ground_truth.csv`. Expected columns are `paperID`, `name of molecule`, and `canonical_SMILES`. |
| MolDetv2 | Place `moldet_v2_yolo11n_960_doc.pt` from [MolDetv2](https://huggingface.co/UniParser/MolDetv2/tree/88b3836) at `models/moldet_v2_yolo11n_960_doc.pt`. |
| MolGlyph Large | Place `molglyph_large.pt` from [MolGlyph](https://huggingface.co/jiaxianustc/MolGlyph) at `models/molglyph_large.pt`. Sign in to Hugging Face and request access if prompted. |
| English EasyOCR | Run the command below to install both weights under `models/easyocr/`. |
| Docling Heron, for the optional Docling front end | Download `config.json`, `preprocessor_config.json`, and `model.safetensors` from [Docling Layout Heron](https://huggingface.co/docling-project/docling-layout-heron/tree/8f39ad3) into `models/docling/docling-project--docling-layout-heron/`, or let Docling download the pinned model. |

```powershell
.\.venv\Scripts\python.exe -c "from easyocr import Reader; Reader(['en'], gpu=False, model_storage_directory='models/easyocr')"
```

Run all cells after setup. The notebook defaults to CPU and `PAPER_IDS = list(XN_PAPERS)` selects the six papers. Set `PAPER_IDS = ["1"]` to run Paper 1 only. Each execution writes a timestamped folder to `outputs/`.

The same pipeline can run from the command line.

```powershell
.venv\Scripts\python.exe -m xn_integrated run --papers 1 --frontend pages
.venv\Scripts\python.exe -m xn_integrated run --papers 1 2 4 6 16 19 --frontend pages --course-assembly
```

To process a new PDF, set `PDF_FOLDER` and pass its filename stem, such as `custom-study`, in `PAPER_IDS`. Set `RUN_COURSE_ASSEMBLY = False` for a different PDF collection and `REFERENCE_CSV = None` for PDFs without an answer key.

## Live pipeline

| Stage | Implementation | Output |
| --- | --- | --- |
| 1. Parse | Jasfer's Docling figure/table strategy with PyMuPDF rendering. The `pages` mode uses full pages as the detection input. | `figures.csv`, `figures/` |
| 2. Detect | Nishtha's MolDetv2 figure detector with the official 960-pixel document weights. | `crops.csv`, `crops/` |
| 3. Recognize | Yihang's 2.3 MolGlyph workflow with the BioMiner abbreviation decoder used in 1.2. | `raw_predictions.csv` |
| 4. Validate | RDKit canonical isomeric SMILES and validity checks adapted from Sanika's 1.2 code. Each crop is marked `valid`, `wildcard`, or `invalid`. | `validated_predictions.csv` |
| 5. Evaluate | Jasfer's paper-scoped evaluation approach with Sanika's Phase 1 comparisons and Yihang's chirality-aware Morgan settings. | `metrics.csv`, `reference_matches.csv` |

Each box uses top-left page pixels at the selected DPI. Page numbers start at 1. Paths are relative to the CSV directory, and every prediction carries its original `crop_id`. The CSV also retains raw captions, inference time, and errors. `run_metadata.json` records the input, model sizes, dependency versions, status, timing, and any fallback.

The notebook renders every page at 300 DPI for whole-page molecule detection, with a confidence threshold of 0.25. Set `FRONTEND = "docling"` to detect inside figures and tables. In Docling mode, a paper with zero detections is retried using full pages when `FALLBACK_ON_EMPTY` is enabled. Both front ends run EasyOCR on every PDF page at 120 DPI. `page_ocr.csv` saves text, confidence, page number, and coordinates in the 120-DPI page frame. The run metadata records the number of pages processed per paper, including pages with no recognized text.

Exact recovery is the number of unique reference structures recovered exactly divided by unique parseable references within the selected papers. Precision uses unique complete predictions from papers with references. The valid rate uses all detected crops. Mean best Tanimoto uses Morgan fingerprints with radius 2, 2,048 bits, and chirality. A reference with zero valid predictions contributes a similarity of zero. Unknown rates are blank. The course answer key has 222 records and 220 unique parseable structures, including five wildcard references. Those five remain in the recovery denominator to match Sanika's Phase 1 definition and are marked in `reference_matches.csv`. Exact matches require complete predictions.

## Course-specific assembly

The notebook applies paper-specific reconstruction to Papers 2, 4, and 19 in the default course input directory. It uses the A300 region coordinates and grid layout to locate relevant diagrams and table cells. Each run renders those regions from the original PDFs and generates fresh MolGlyph captions and targeted EasyOCR reads. Reconstruction uses PDF text, targeted OCR labels, and current predictions. Whole-page OCR is saved separately for review. The course answer key is used at scoring.

- `course_assembly/` contains the newly rendered region and cell images, OCR reads, and individual assembly outputs. `course_assembly.log` records progress.
- `metrics.csv` scores the ordinary detector and recognizer. `metrics_with_assembly.csv` scores those predictions together with validated reconstruction candidates. The augmented table's `crop_count` column counts input prediction rows, including added candidates. The number of detector crops is recorded in `run_metadata.json`.
- In `reference_matches_with_assembly.csv`, a `best_crop_id` containing a colon refers to a candidate from `assembly_candidates.csv`. The candidate identifies its contributing CSV and one-based data row.
- The notebook displays the final score and final reference matches. To replay the archived A300 experiment separately, use `python -m xn_integrated replay-assembly`.

The English OCR weights are `craft_mlt_25k.pth` and `english_g2.pth`. See [EasyOCR](https://github.com/JaidedAI/EasyOCR/tree/v1.7.2) and [Jasfer's original Colab workflow](upstream/jasfer/colab_setup.md).

## Data and provenance

- Supply the six PDFs and answer key from the course's `Dataset 2.zip` locally in the paths above. Git tracks the pipeline and selected results.
- `data/phase1/` contains Sanika's six-paper benchmark results and per-paper exact-recovery counts. See [Sanika's benchmarking repository](https://github.com/SanikaYN/1.2_Individual_Benchmarking_Code/tree/bb3581a5c7be6253db397b1bb84869f6aa836856).
- `data/phase2_recognition/` contains Yihang's uploaded recognition submission and four hand-cropped images from XN Paper 2. Its raw predictions are historical model output.
- `data/phase2_reported/` contains Jasfer's archived A300 per-paper scores. That experiment counts three generic wildcard matches. The Assignment 3.1 results above require complete predictions. `upstream/jasfer/` contains the replay inputs and code from [Jasfer's source commit](https://github.com/jasferdavidgabriel/xn_pipeline/tree/08e06b465f8df0ab84b50fe6af1b4ba4e679b07a).
- `upstream/nishtha/` preserves the original detector module. Nishtha's published 2.3 sample used a hand-placed box to test the interface. [Nishtha's detector source](https://github.com/Nishtha023/biominer-benchmark/tree/1a8820afdedd5855df785d35ff1d26dac0db1243/detection)
- `BioMiner-main/` includes the standalone MolGlyph runtime, vocabularies, abbreviation decoder, and original [BioMiner license](BioMiner-main/LICENSE). Obtain the checkpoints and layout artifacts separately using the model links above. [BioMiner upstream](https://github.com/jiaxianyan/BioMiner)

## Known limits

Layout detection can miss molecule drawings embedded in text or in tables. Molecules represented by separate scaffolds and substituents can remain wildcards. The reconstruction rules depend on the layouts of the three course PDFs and may infer labels from neighboring rows or restricted vocabularies. Recognition can produce valid SMILES with incorrect connectivity or stereochemistry. Check examples against the source crops and references.

The [saved notebook](Group_5_Pipeline.ipynb) and [run metadata](results/run_metadata.json) identify the original execution. The CSVs in `results/` retain the recorded scores, and the example records link the reported compounds to the corresponding crops or assembly row.
