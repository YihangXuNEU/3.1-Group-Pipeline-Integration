"""Re-render and recognize fixed regions for course-paper reconstruction."""

from pathlib import Path
import sys

import pandas as pd

from .pipeline import MODELS, PDF_DIR, ROOT, read_rows, save_rows
from .recognition import RAW_FIELDS, Recognizer


SOURCE = ROOT / "upstream" / "jasfer"
ASSEMBLY_PAGES = {"2": {5}, "4": {3, 4, 6}, "19": {4, 5, 6, 7, 8, 9}}


def recognize_regions(output, paper_ids, device, *, recognizer=None):
    from src.rebuild_crops import rebuild_crops

    geometry = pd.read_csv(SOURCE / "cached_a300" / "crops.csv", dtype={"paper_id": str})
    selected = geometry.apply(
        lambda row: row.paper_id in paper_ids and row.page in ASSEMBLY_PAGES.get(row.paper_id, ()), axis=1,
    )
    geometry.loc[selected].drop(columns="crop_path").to_csv(output / "crops.csv", index=False)
    rebuild_crops(output, PDF_DIR, dpi=300)
    if recognizer is None:
        recognizer = Recognizer(ROOT / "BioMiner-main", MODELS / "molglyph_large.pt", device)
    crops = read_rows(output / "crops.csv")
    predictions = []
    for index, row in enumerate(recognizer.predict(crops, output), start=1):
        predictions.append(row)
        if index % 25 == 0 or index == len(crops):
            print(f"Read {index}/{len(crops)} course assembly crops.", flush=True)
    save_rows(output / "fresh_region_predictions.csv", RAW_FIELDS, predictions)


if __name__ == "__main__":
    import torch

    sys.path.insert(0, str(SOURCE))
    torch.set_num_threads(4)
    destination = Path(sys.argv[1]).resolve()
    destination.mkdir(parents=True)
    recognize_regions(destination, sys.argv[2:], "cpu")
