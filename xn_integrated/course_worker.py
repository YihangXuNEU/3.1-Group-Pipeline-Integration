"""Isolated worker for table and scheme reconstruction on the original XN PDFs."""

import argparse
from pathlib import Path
import shutil
import sys

from .course_regions import SOURCE, recognize_regions
from .ocr import make_reader
from .pipeline import MODELS, PDF_DIR, ROOT, read_rows, save_rows
from .recognition import Recognizer, load_caption_decoder


def format_recognition(rows, decoder):
    from src.recognize import convert_prediction

    for row in rows:
        caption = row["raw_caption"]
        record = {key: row[key] for key in ("crop_id", "paper_id", "inference_time", "error")}
        record.update(raw_output=caption, raw_smiles="")
        if caption:
            try:
                record["raw_smiles"] = (
                    convert_prediction(decoder, caption) if "<sep>" in caption else caption
                ) or ""
            except (ValueError, RuntimeError, IndexError, KeyError, AttributeError, TypeError) as error:
                record["error"] = f"{type(error).__name__}: {error}"
        yield record


UPSTREAM_RAW = ("crop_id", "paper_id", "raw_smiles", "raw_output", "inference_time", "error")


def run_worker(output, papers, device, *, reuse_fresh_regions=False):
    import matplotlib
    matplotlib.use("Agg")
    import yaml
    from run_all import assemble
    from src.fill_cells import crop_missing_cells
    from src.grid_ocr import read_grid
    from src.page_ocr import ocr_page
    from src.read_columns import read_columns
    from src.read_table_text import read_table_text
    from src.validate import validate_predictions

    biominer = ROOT / "BioMiner-main"
    recognizer = None
    if not reuse_fresh_regions:
        output.mkdir(parents=True)
        recognizer = Recognizer(biominer, MODELS / "molglyph_large.pt", device)
        recognize_regions(output, papers, device, recognizer=recognizer)
    decoder = load_caption_decoder(biominer)
    raw_path = output / "raw_predictions.csv"
    save_rows(raw_path, UPSTREAM_RAW, format_recognition(read_rows(output / "fresh_region_predictions.csv"), decoder))
    validate_predictions(raw_path, output / "validated_predictions.csv")
    reader = make_reader(MODELS / "easyocr")

    if "2" in papers:
        print("Reading missing cells and X atoms on Paper 2, page 5.", flush=True)
        cells = crop_missing_cells(output, PDF_DIR, "2", 5)
        read_table_text(output, PDF_DIR, "2", 5, reader=reader)
        if recognizer is None:
            recognizer = Recognizer(biominer, MODELS / "molglyph_large.pt", device)
        cells = cells.rename(columns={"cell_id": "crop_id"}).to_dict("records")
        save_rows(output / "cell_predictions_paper2_page5.csv", UPSTREAM_RAW,
                  format_recognition(recognizer.predict(cells, output), decoder))
    del recognizer
    if "4" in papers:
        print("Reading reaction diagram labels on Paper 4, page 3.", flush=True)
        ocr_page(output, PDF_DIR, "4", 3, reader=reader)
    if "19" in papers:
        print("Reading image and grid tables on Paper 19, pages 7 and 9.", flush=True)
        read_columns(output, PDF_DIR, "19", 7, {
            "entry": (395, 460, "0123456789"),
            "scaffold": (450, 520, "AB"),
            "A": (530, 640, "NCH-"),
        }, reader=reader)
        # Layout geometry only. OCR values for every cell come from this run.
        grid = "grid_paper19_page9.json"
        shutil.copyfile(SOURCE / "cached_a300" / grid, output / grid)
        read_grid(output, PDF_DIR, "19", 9, {
            "R1": "nCHbenzyl0123456789()-F", "A": "0123456789,-diF", "X": "CHN",
        }, reader=reader)
    config = yaml.safe_load((SOURCE / "config.yaml").read_text(encoding="utf-8"))
    config["data"]["pdf_dir"] = str(PDF_DIR)
    config["tables"] = {name: [job for job in jobs if job["paper"] in papers]
                        for name, jobs in config["tables"].items()}
    assemble(config, output)

    # Normalize saved file paths after upstream readers are done with the intermediate manifests.
    for filename in ("crops.csv", "missing_cells_paper2_page5.csv"):
        csv_path = output / filename
        if csv_path.exists() and (rows := read_rows(csv_path)):
            for row in rows:
                path = Path(row["crop_path"])
                row["crop_path"] = (path.relative_to(output) if path.is_absolute() else path).as_posix()
            save_rows(csv_path, rows[0].keys(), rows)


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--papers", nargs="+", choices=["2", "4", "19"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--reuse-fresh-regions", action="store_true", help="Continue a newly generated region run.")
    args = parser.parse_args()
    sys.path.insert(0, str(SOURCE))
    torch.set_num_threads(args.cpu_threads)
    run_worker(args.output.resolve(), args.papers, args.device, reuse_fresh_regions=args.reuse_fresh_regions)
