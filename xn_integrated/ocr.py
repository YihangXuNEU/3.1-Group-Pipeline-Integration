"""Read text and record bounding boxes for every page."""

OCR_FIELDS = ("paper_id", "page", "dpi", "text", "confidence", "x1", "y1", "x2", "y2")
OCR_DPI = 120
OCR_WEIGHTS = ("craft_mlt_25k.pth", "english_g2.pth")


def make_reader(model_dir):
    from easyocr import Reader

    return Reader(["en"], gpu=False, model_storage_directory=str(model_dir), download_enabled=False)


def read_pdf_pages(pdfs, model_dir, page_counts):
    import numpy as np
    import pymupdf

    reader = make_reader(model_dir)
    for paper_id, path in pdfs.items():
        with pymupdf.open(path) as document:
            for number, page in enumerate(document, start=1):
                pixels = page.get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csGRAY, alpha=False)
                image = np.frombuffer(pixels.samples, dtype=np.uint8).reshape(pixels.height, pixels.width)
                for box, text, confidence in reader.readtext(image):
                    xs, ys = zip(*box)
                    yield {
                        "paper_id": paper_id, "page": number, "dpi": OCR_DPI, "text": text,
                        "confidence": round(float(confidence), 6), "x1": int(min(xs)),
                        "y1": int(min(ys)), "x2": int(max(xs)), "y2": int(max(ys)),
                    }
            page_counts[paper_id] = len(document)
            print(f"Paper {paper_id}: OCR processed all {len(document)} pages.", flush=True)
