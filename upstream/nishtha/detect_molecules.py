#!/usr/bin/env python3
"""
detect_molecules.py

XN Project — Pipeline Stage 2: Molecule Detection (Parsing -> Detection)

Per the group's Assignment 1.4 pipeline design (Nishtha Patel, lead;
Sanika Mahesh Potphode, support), this module sits between PDF Parsing
(Docling, which extracts whole-figure images from each page) and
Recognition (MolGlyph, which expects exactly one molecule per image).

A single figure extracted by Docling can contain several molecules, a
reaction scheme, or a mix of a molecule alongside a non-molecule element
(a mechanism cartoon, a chart, a gel scan -- see our group's own Figure 1
example from Paper 6). This module runs MolDetv2 on each figure image to
locate every individual molecule within it and produce single-molecule
crops for the Recognition stage.

Input  (from Parsing/Docling): figures.csv
    columns: paper_id, page, figure_id, x1, y1, x2, y2, image_path
    (x1, y1, x2, y2 here are the figure's own bounding box on the page)

Output (to Recognition):       crops.csv
    columns: crop_id, figure_id, paper_id, page, x1, y1, x2, y2,
             confidence, crop_path
    (x1, y1, x2, y2 here are each detected molecule's bounding box,
     translated into page-level coordinates -- see _to_page_coords)

crop_id format: "{paper_id}_p{page}_{index:03d}", e.g. "19_p4_003",
matching the convention the group agreed in Assignment 1.4 (Table 5).

No paths are hardcoded -- all input/output locations and the model
weights path are CLI arguments, so this runs unchanged on any group
member's machine.
"""

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from typing import List

from ultralytics import YOLO
from PIL import Image

REQUIRED_INPUT_COLUMNS = {
    "paper_id", "page", "figure_id", "x1", "y1", "x2", "y2", "image_path"
}
OUTPUT_COLUMNS = [
    "crop_id", "figure_id", "paper_id", "page",
    "x1", "y1", "x2", "y2", "confidence", "crop_path",
]

# MolDetv2's document-optimized weights expect roughly this input size;
# we resize only for inference, not for the saved crop images themselves,
# so crop image quality is unaffected (see note in README).
DOC_MODEL_INPUT_SIZE = 960


@dataclass
class DetectedCrop:
    crop_id: str
    figure_id: str
    paper_id: str
    page: str
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    crop_path: str


def _to_page_coords(figure_x1: int, figure_y1: int, local_box) -> tuple:
    """
    MolDetv2 returns each detected molecule's bounding box in the LOCAL
    coordinate frame of the figure image it was run on (i.e. (0,0) is the
    figure's own top-left corner, not the page's). The group's agreed
    crops.csv schema stores page-level coordinates so a crop can be traced
    back to its exact spot in the original PDF page -- so every local box
    is offset by the parent figure's own page-level (x1, y1).
    """
    lx1, ly1, lx2, ly2 = local_box
    return (
        int(figure_x1 + lx1),
        int(figure_y1 + ly1),
        int(figure_x1 + lx2),
        int(figure_y1 + ly2),
    )


def detect_in_figure(
    model: YOLO,
    figure_row: dict,
    crops_dir: str,
    conf_threshold: float,
    crop_index_start: int,
) -> List[DetectedCrop]:
    """
    Run MolDetv2 on one figure image, translate detections to page-level
    coordinates, save each detected molecule as its own cropped image file,
    and return one DetectedCrop per detection above conf_threshold.
    """
    image_path = figure_row["image_path"]
    paper_id = figure_row["paper_id"]
    page = figure_row["page"]
    figure_id = figure_row["figure_id"]
    figure_x1 = int(figure_row["x1"])
    figure_y1 = int(figure_row["y1"])

    results = model.predict(
        source=image_path,
        imgsz=DOC_MODEL_INPUT_SIZE,
        conf=conf_threshold,
        verbose=False,
    )

    figure_image = Image.open(image_path)
    detections: List[DetectedCrop] = []

    # `results` is a list (one entry per input image); we pass one image
    # at a time, so we only ever use results[0].
    boxes = results[0].boxes
    for i, box in enumerate(boxes):
        local_box = box.xyxy[0].tolist()  # [lx1, ly1, lx2, ly2] in figure-local pixels
        confidence = float(box.conf[0])

        px1, py1, px2, py2 = _to_page_coords(figure_x1, figure_y1, local_box)

        crop_idx = crop_index_start + i
        crop_id = f"{paper_id}_p{page}_{crop_idx:03d}"
        crop_filename = f"{crop_id}.png"
        crop_path = os.path.join(crops_dir, crop_filename)

        # Crop from the figure image using LOCAL coordinates (the figure
        # image itself, not the full page, is what we have open here).
        lx1, ly1, lx2, ly2 = [int(v) for v in local_box]
        figure_image.crop((lx1, ly1, lx2, ly2)).save(crop_path)

        detections.append(
            DetectedCrop(
                crop_id=crop_id,
                figure_id=figure_id,
                paper_id=paper_id,
                page=page,
                x1=px1, y1=py1, x2=px2, y2=py2,
                confidence=round(confidence, 4),
                crop_path=crop_path,
            )
        )

    return detections


def run_detection(
    figures_csv: str,
    output_csv: str,
    model_path: str,
    crops_dir: str,
    conf_threshold: float = 0.25,
) -> dict:
    """
    Read figures.csv, run MolDetv2 on every figure, write crops.csv.
    Returns a summary dict (figures processed, total crops produced).
    """
    os.makedirs(crops_dir, exist_ok=True)

    with open(figures_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not REQUIRED_INPUT_COLUMNS.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"figures.csv is missing expected columns. "
                f"Expected at least {REQUIRED_INPUT_COLUMNS}, "
                f"got {reader.fieldnames}"
            )
        figure_rows = list(reader)

    model = YOLO(model_path)

    all_crops: List[DetectedCrop] = []
    for figure_row in figure_rows:
        crops = detect_in_figure(
            model=model,
            figure_row=figure_row,
            crops_dir=crops_dir,
            conf_threshold=conf_threshold,
            crop_index_start=len(all_crops),
        )
        all_crops.extend(crops)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for c in all_crops:
            writer.writerow(
                {
                    "crop_id": c.crop_id,
                    "figure_id": c.figure_id,
                    "paper_id": c.paper_id,
                    "page": c.page,
                    "x1": c.x1, "y1": c.y1, "x2": c.x2, "y2": c.y2,
                    "confidence": c.confidence,
                    "crop_path": c.crop_path,
                }
            )

    return {
        "figures_processed": len(figure_rows),
        "crops_produced": len(all_crops),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detection stage: run MolDetv2 on figure images and "
        "produce single-molecule crops for the Recognition stage."
    )
    parser.add_argument(
        "--figures_csv", required=True,
        help="Path to figures.csv from the Parsing stage "
        "(columns: paper_id, page, figure_id, x1, y1, x2, y2, image_path).",
    )
    parser.add_argument(
        "--output", required=True,
        help="Path to write crops.csv (columns: crop_id, figure_id, "
        "paper_id, page, x1, y1, x2, y2, confidence, crop_path).",
    )
    parser.add_argument(
        "--model_path", required=True,
        help="Path to MolDetv2 model weights "
        "(e.g. moldet_yolo11n_960_doc.pt from UniParser/MolDetv2 on "
        "HuggingFace).",
    )
    parser.add_argument(
        "--crops_dir", required=True,
        help="Directory to save individual cropped molecule images into.",
    )
    parser.add_argument(
        "--conf_threshold", type=float, default=0.25,
        help="Minimum detector confidence to keep a detection (default 0.25).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = run_detection(
            figures_csv=args.figures_csv,
            output_csv=args.output,
            model_path=args.model_path,
            crops_dir=args.crops_dir,
            conf_threshold=args.conf_threshold,
        )
    except Exception as exc:
        print(f"[detect_molecules] Failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"[detect_molecules] Processed {summary['figures_processed']} figure(s) -> "
        f"{summary['crops_produced']} molecule crop(s). Wrote: {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
