"""Docling front end for locating figures and tables."""

from collections import defaultdict
from pathlib import Path


FIGURE_FIELDS = (
    "paper_id", "page", "figure_id", "x1", "y1", "x2", "y2", "image_path", "kind", "dpi",
)
HERON_REVISION = "8f39ad3"
LAYOUT_ARTIFACTS = Path(__file__).resolve().parents[1] / "models" / "docling"


def make_converter(cpu_threads):
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.layout_model_specs import DOCLING_LAYOUT_HERON
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    spec = DOCLING_LAYOUT_HERON.model_copy(update={"revision": HERON_REVISION})
    options.layout_options.model_spec = spec
    options.accelerator_options = AcceleratorOptions(num_threads=cpu_threads, device="cpu")
    local = LAYOUT_ARTIFACTS / spec.model_repo_folder
    if all((local / name).is_file() for name in ("config.json", "preprocessor_config.json", "model.safetensors")):
        options.artifacts_path = LAYOUT_ARTIFACTS
    options.do_ocr = False
    # We use table boundaries from layout detection. No cell-level structure is needed here.
    options.do_table_structure = False
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def docling_regions(converter, pdf_path):
    result = converter.convert(pdf_path)
    if result.status.value != "success":
        raise RuntimeError(f"Docling returned {result.status.value} for {pdf_path.name}: {result.errors}")
    doc = result.document
    for kind, items in (("picture", doc.pictures), ("table", doc.tables)):
        for item in items:
            for prov in item.prov:
                size = doc.pages[prov.page_no].size
                box = prov.bbox.to_top_left_origin(page_height=size.height)
                yield prov.page_no, kind, (
                    box.l / size.width, box.t / size.height,
                    box.r / size.width, box.b / size.height,
                )


def render_regions(pdf_path, paper_id, run_dir, dpi, converter=None):
    """Render each Docling region or whole page, using one pixel frame per PDF page."""
    import pymupdf

    folder = run_dir / "figures"
    folder.mkdir(exist_ok=True)
    counts = defaultdict(int)
    with pymupdf.open(pdf_path) as pdf:
        if converter is None:
            regions = ((i + 1, "page", (0, 0, 1, 1)) for i in range(len(pdf)))
        else:
            regions = docling_regions(converter, pdf_path)

        for page_number, kind, fractions in regions:
            page = pdf[page_number - 1]
            width, height = page.rect.width, page.rect.height
            x1, y1, x2, y2 = fractions
            clip = pymupdf.Rect(x1 * width, y1 * height, x2 * width, y2 * height) & page.rect
            if clip.is_empty:
                continue
            image = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
            if image.width < 16 or image.height < 16:
                continue
            index = counts[page_number, kind]
            counts[page_number, kind] += 1
            figure_id = f"{paper_id}_p{page_number}_{kind}_{index:03d}"
            path = folder / f"{figure_id}.png"
            image.save(str(path))
            yield {
                "paper_id": paper_id, "page": page_number, "figure_id": figure_id,
                "x1": image.x, "y1": image.y, "x2": image.x + image.width,
                "y2": image.y + image.height, "image_path": path.relative_to(run_dir).as_posix(),
                "kind": kind, "dpi": dpi,
            }
