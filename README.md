# AAI6630 Group 5 · PDF-to-SMILES pipeline

Open [Group_5_Pipeline.ipynb](Group_5_Pipeline.ipynb) and run all cells. With `PAPER_IDS = list(XN_PAPERS)`, it processes all six course PDFs. Set `PAPER_IDS = ["1"]` to run all 13 pages of Paper 1 alone. Each run writes a timestamped directory under `outputs/`.

## Setup on Windows

Use Python 3.12 x64. In PowerShell, open this folder and run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m notebook
```

In VS Code, choose `.venv\Scripts\python.exe` as the notebook kernel. The delivery folder includes the molecule checkpoints, Docling Heron layout weights, and English EasyOCR weights. After the Python dependencies are installed, inference uses local model files. The notebook defaults to CPU.

The same pipeline can run from the command line.

```powershell
.venv\Scripts\python.exe -m xn_integrated run --papers 1
.venv\Scripts\python.exe -m xn_integrated run --papers 1 2 4 6 16 19 --frontend pages --course-assembly
```

To process a new PDF, set `PDF_FOLDER` and pass its filename stem, such as `custom-study`, in `PAPER_IDS`. Set `REFERENCE_CSV = None` for PDFs without an answer key.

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

The notebook automatically applies paper-specific reconstruction to the bundled XN Papers 2, 4, and 19. It uses the A300 region coordinates and grid layout to locate relevant diagrams and table cells. Each run renders those regions from the original PDFs and generates fresh MolGlyph captions and targeted EasyOCR reads. Reconstruction uses PDF text, targeted OCR labels, and current predictions. Whole-page OCR is saved separately for review. The course answer key is used at scoring.

- `course_assembly/` contains the newly rendered region and cell images, OCR reads, and individual assembly outputs. `course_assembly.log` records progress.
- `metrics.csv` scores the ordinary detector and recognizer. `metrics_with_assembly.csv` scores those predictions together with validated reconstruction candidates. The augmented table's `crop_count` column counts input prediction rows, including added candidates. The number of detector crops is recorded in `run_metadata.json`.
- In `reference_matches_with_assembly.csv`, a `best_crop_id` containing a colon refers to a candidate from `assembly_candidates.csv`. The candidate identifies its contributing CSV and one-based data row.
- The notebook displays the final score and final reference matches. To replay the archived A300 experiment separately, use `python -m xn_integrated replay-assembly`.

If the EasyOCR weights were excluded from a Git checkout, install the requirements and initialize EasyOCR once to download the official files:

```powershell
.venv\Scripts\python.exe -c "from easyocr import Reader; Reader(['en'], gpu=False, model_storage_directory='models/easyocr')"
```

The two English OCR weights are `craft_mlt_25k.pth` and `english_g2.pth`. [EasyOCR](https://github.com/JaidedAI/EasyOCR/tree/v1.7.2) · [Jasfer's original Colab workflow](upstream/jasfer/colab_setup.md)

## Data and provenance

- `data/pdfs/` and `data/ground_truth.csv` contain the six papers and the supplied answer key from `Dataset 2.zip`.
- `data/phase1/` contains Sanika's six-paper results and Yihang's frozen BioVista 100-image subset. BioVista is an isolated-image benchmark, with a different denominator from the PDF pipeline. [Sanika's benchmarking repository](https://github.com/SanikaYN/1.2_Individual_Benchmarking_Code/tree/bb3581a5c7be6253db397b1bb84869f6aa836856)
- `data/phase2_recognition/` contains Yihang's uploaded recognition submission and four hand-cropped images from XN Paper 2. Its raw predictions are historical model output.
- `data/phase2_reported/` contains Jasfer's committed A300 scores for reference. `upstream/jasfer/` contains the replay inputs and code. [Jasfer's source commit](https://github.com/jasferdavidgabriel/xn_pipeline/tree/08e06b465f8df0ab84b50fe6af1b4ba4e679b07a)
- `upstream/nishtha/` preserves the original detector module. Nishtha's published 2.3 sample used a hand-placed box to test the interface. [Nishtha's detector source](https://github.com/Nishtha023/biominer-benchmark/tree/1a8820afdedd5855df785d35ff1d26dac0db1243/detection)
- `BioMiner-main/` includes the standalone MolGlyph runtime, vocabularies, abbreviation decoder, and licenses from the provided checkout. Checkpoints and layout artifacts are in `models/`. [BioMiner](https://github.com/jiaxianyan/BioMiner) · [MolGlyph](https://huggingface.co/jiaxianustc/MolGlyph) · [MolDetv2](https://huggingface.co/UniParser/MolDetv2/tree/88b3836) · [Docling Heron](https://huggingface.co/docling-project/docling-layout-heron/tree/8f39ad3)

## Known limits

Layout detection can miss molecule drawings embedded in text or in tables. Molecules represented by separate scaffolds and substituents can remain wildcards. The reconstruction rules depend on the layouts of the three course PDFs and may infer labels from neighboring rows or restricted vocabularies. Recognition can produce valid SMILES with incorrect connectivity or stereochemistry. Check examples against the source crops and references.

See [verification status](VERIFICATION.md) for checks performed in the delivery environment.
