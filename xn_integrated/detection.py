"""Detect molecular drawings and save individual crops."""

from collections import defaultdict
from math import ceil, floor

from PIL import Image


CROP_FIELDS = (
    "crop_id", "figure_id", "paper_id", "page", "x1", "y1", "x2", "y2",
    "confidence", "crop_path", "source_kind", "dpi",
)


class Detector:
    def __init__(self, weights, device, confidence):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device = device
        self.confidence = confidence
        self.next_crop = defaultdict(int)

    def detect(self, figures, run_dir):
        crops_dir = run_dir / "crops"
        crops_dir.mkdir(exist_ok=True)
        for row in figures:
            page_key = row["paper_id"], row["page"]
            with Image.open(run_dir / row["image_path"]) as source:
                rgb = source.convert("RGB")
            results = self.model.predict(
                source=rgb, imgsz=960, conf=self.confidence, device=self.device, verbose=False,
            )
            boxes = results[0].boxes
            if boxes is None:
                continue
            for box in boxes:
                lx1, ly1, lx2, ly2 = box.xyxy[0].tolist()
                left, top = max(0, floor(lx1)), max(0, floor(ly1))
                right, bottom = min(rgb.width, ceil(lx2)), min(rgb.height, ceil(ly2))
                if left >= right or top >= bottom:
                    continue
                index = self.next_crop[page_key]
                self.next_crop[page_key] += 1
                crop_id = f"{row['paper_id']}_p{row['page']}_{index:03d}"
                path = crops_dir / f"{crop_id}.png"
                rgb.crop((left, top, right, bottom)).save(path)
                yield {
                    "crop_id": crop_id, "figure_id": row["figure_id"],
                    "paper_id": row["paper_id"], "page": row["page"],
                    "x1": row["x1"] + left, "y1": row["y1"] + top,
                    "x2": row["x1"] + right, "y2": row["y1"] + bottom,
                    "confidence": round(float(box.conf[0]), 6),
                    "crop_path": path.relative_to(run_dir).as_posix(),
                    "source_kind": row["kind"], "dpi": row["dpi"],
                }
