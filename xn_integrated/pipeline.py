"""Run each live stage and retain its CSV handoff and original image evidence."""

import csv
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
from time import perf_counter

from .detection import CROP_FIELDS, Detector
from .evaluation import REFERENCE_FIELDS, SUMMARY_FIELDS, VALIDATED_FIELDS, score, validate
from .ocr import OCR_DPI, OCR_FIELDS, OCR_WEIGHTS, read_pdf_pages
from .parsing import FIGURE_FIELDS, HERON_REVISION, make_converter, render_regions
from .recognition import RAW_FIELDS, Recognizer


ROOT = Path(__file__).resolve().parents[1]
XN_PAPERS = ("1", "2", "4", "6", "16", "19")
PDF_DIR = ROOT / "data" / "pdfs"
REFERENCES = ROOT / "data" / "ground_truth.csv"
MODELS = ROOT / "models"
FRONTENDS = ("docling", "pages")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(path, fields, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def dependency_versions():
    installed = {}
    for package in ("torch", "torchvision", "ultralytics", "docling", "docling-core", "docling-ibm-models",
                    "transformers", "rdkit", "pymupdf", "albumentations", "numpy", "timm", "OpenNMT-py",
                    "torchtext", "easyocr"):
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            installed[package] = None
    return installed


def run_pipeline(paper_ids=("1",), *, frontend="docling", fallback_on_empty=True,
                 dpi=300, confidence=0.25, device="cpu", cpu_threads=4, pdf_dir=PDF_DIR,
                 reference_csv=REFERENCES, output_root=None, course_assembly=True):
    """Run real inference from the specified PDF files and return the new run directory."""
    paper_ids = tuple(str(pid) for pid in paper_ids)
    if not paper_ids or len(set(paper_ids)) != len(paper_ids):
        raise ValueError("Choose one or more distinct paper IDs.")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", pid) for pid in paper_ids):
        raise ValueError("Paper IDs must be safe file stems such as '1' or 'article-a'.")
    if frontend not in FRONTENDS or not 0 < confidence <= 1 or dpi <= 0 or cpu_threads <= 0:
        raise ValueError("Supply a supported front end, positive DPI/thread count and confidence in (0, 1].")

    pdf_dir = Path(pdf_dir).resolve()
    assembly_papers = ()
    if course_assembly and pdf_dir == PDF_DIR:
        from .course_assembly import SUPPORTED_PAPERS

        assembly_papers = tuple(pid for pid in paper_ids if pid in SUPPORTED_PAPERS)
    reference_csv = Path(reference_csv).resolve() if reference_csv is not None else None
    pdfs = {pid: pdf_dir / f"{pid}.pdf" for pid in paper_ids}
    detector_weights = MODELS / "moldet_v2_yolo11n_960_doc.pt"
    recognizer_weights = MODELS / "molglyph_large.pt"
    biominer = ROOT / "BioMiner-main"
    paths = [*pdfs.values(), detector_weights, recognizer_weights]
    if reference_csv is not None:
        paths.append(reference_csv)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    references = read_rows(reference_csv) if reference_csv is not None else []
    if references and not {"paperID", "name of molecule", "canonical_SMILES"}.issubset(references[0]):
        raise ValueError("Reference CSV needs paperID, name of molecule, canonical_SMILES.")
    baseline = {}
    if pdf_dir == PDF_DIR and reference_csv == REFERENCES:
        baseline = {row["paperID"]: row for row in read_rows(ROOT / "data" / "phase1" / "exact_structure_recovery.csv")}

    versions = dependency_versions()
    required = {"torch", "torchvision", "ultralytics", "rdkit", "pymupdf", "albumentations", "timm", "OpenNMT-py", "torchtext", "easyocr"}
    if frontend == "docling":
        required.add("docling")
    missing = sorted(name for name in required if versions[name] is None)
    if missing:
        raise RuntimeError(f"Missing packages in the active kernel: {', '.join(missing)}. See README.md.")
    for filename in OCR_WEIGHTS:
        if not (MODELS / "easyocr" / filename).is_file():
            raise FileNotFoundError(f"Missing EasyOCR model: {filename}. See README.md.")
    import torch

    if torch.device(device).type == "cpu":
        torch.set_num_threads(cpu_threads)
    elif torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the active kernel. Set device='cpu' or use a CUDA PyTorch build.")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = Path(output_root or ROOT / "outputs").resolve() / f"{run_id}_{frontend}"
    run_dir.mkdir(parents=True)
    metadata = {
        "run_id": run_id, "kind": "live_inference", "status": "running",
        "paper_ids": paper_ids, "frontend": frontend, "fallback_on_empty": fallback_on_empty,
        "fallback_papers": [], "dpi": dpi, "confidence": confidence, "device": device,
        "cpu_threads": cpu_threads, "input_pdfs": {pid: path.name for pid, path in pdfs.items()},
        "reference_file": reference_csv.name if reference_csv else None,
        "checkpoints": {path.name: path.stat().st_size for path in (detector_weights, recognizer_weights)},
        "layout_model": f"docling-project/docling-layout-heron@{HERON_REVISION}" if frontend == "docling" else None,
        "course_assembly_papers": assembly_papers,
        "ocr_dpi": OCR_DPI, "ocr_pages_per_paper": {},
        "versions": versions, "elapsed_seconds": {},
    }

    def save_metadata():
        (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def record_stage(stage, start):
        metadata["elapsed_seconds"][stage] = round(perf_counter() - start, 3)
        save_metadata()

    save_metadata()
    try:
        start = perf_counter()
        converter = make_converter(cpu_threads) if frontend == "docling" else None
        figures = [row for pid, pdf in pdfs.items()
                   for row in render_regions(pdf, pid, run_dir, dpi, converter)]
        if frontend == "pages":
            metadata["full_pages_per_paper"] = {
                pid: sum(row["paper_id"] == pid for row in figures) for pid in paper_ids
            }
            for pid, count in metadata["full_pages_per_paper"].items():
                print(f"Paper {pid}: rendered all {count} pages for detection.")
        save_rows(run_dir / "figures.csv", FIGURE_FIELDS, figures)
        record_stage("requested_parsing", start)
        print(f"Parsed {len(figures)} image regions from {len(pdfs)} PDF(s).")
        del converter

        start = perf_counter()
        detector = Detector(detector_weights, device, confidence)
        crops = list(detector.detect(figures, run_dir))
        if frontend == "docling" and fallback_on_empty:
            detected_papers = {row["paper_id"] for row in crops}
            for pid in paper_ids:
                if pid in detected_papers:
                    continue
                metadata["fallback_papers"].append(pid)
                pages = list(render_regions(pdfs[pid], pid, run_dir, dpi))
                figures.extend(pages)
                crops.extend(detector.detect(pages, run_dir))
            save_rows(run_dir / "figures.csv", FIGURE_FIELDS, figures)
        save_rows(run_dir / "crops.csv", CROP_FIELDS, crops)
        record_stage("detection_including_fallback", start)
        del detector
        print(f"Detected {len(crops)} molecule crops.")

        start = perf_counter()
        predictions = []
        if crops:
            recognizer = Recognizer(biominer, recognizer_weights, device)
            # Keep a readable progress CSV after interruption. The final handoff is written on completion.
            with (run_dir / "raw_predictions.partial.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=RAW_FIELDS)
                writer.writeheader()
                for index, row in enumerate(recognizer.predict(crops, run_dir), start=1):
                    predictions.append(row)
                    writer.writerow(row)
                    stream.flush()
                    if index % 25 == 0 or index == len(crops):
                        print(f"Processed {index}/{len(crops)} molecule crops.", flush=True)
            (run_dir / "raw_predictions.partial.csv").replace(run_dir / "raw_predictions.csv")
            del recognizer
        else:
            save_rows(run_dir / "raw_predictions.csv", RAW_FIELDS, predictions)
        record_stage("recognition_including_model_load", start)

        start = perf_counter()
        validated = list(validate(predictions))
        save_rows(run_dir / "validated_predictions.csv", VALIDATED_FIELDS, validated)
        record_stage("validation", start)

        start = perf_counter()
        print("Running OCR on every PDF page.", flush=True)
        save_rows(run_dir / "page_ocr.csv", OCR_FIELDS,
                  read_pdf_pages(pdfs, MODELS / "easyocr", metadata["ocr_pages_per_paper"]))
        record_stage("page_ocr", start)

        start = perf_counter()
        metrics, matches = score(paper_ids, references, validated, baseline)
        save_rows(run_dir / "metrics.csv", SUMMARY_FIELDS, metrics)
        save_rows(run_dir / "reference_matches.csv", REFERENCE_FIELDS, matches)
        record_stage("evaluation", start)
        if predictions and all(row["recognition_status"] in {"recognition_error", "decoder_error"}
                               for row in predictions):
            raise RuntimeError(f"Every recognition call failed. Inspect {run_dir / 'raw_predictions.csv'}.")
        if assembly_papers:
            from .course_assembly import run_course_assembly, score_with_assembly

            start = perf_counter()
            assembly_dir = run_course_assembly(run_dir, assembly_papers, device, cpu_threads)
            metadata["course_assembly"] = score_with_assembly(
                run_dir, assembly_dir, paper_ids, references, validated, baseline,
            )
            record_stage("course_structure_assembly", start)
    except (Exception, KeyboardInterrupt) as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_metadata()
        raise
    metadata.update(status="complete", figure_count=len(figures), crop_count=len(crops))
    save_metadata()
    print(f"Results: {run_dir}")
    return run_dir
