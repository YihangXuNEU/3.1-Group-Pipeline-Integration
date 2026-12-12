import argparse
from pathlib import Path

from .pipeline import FRONTENDS, PDF_DIR, REFERENCES, run_pipeline
from .replay import replay_course_assembly


def main():
    parser = argparse.ArgumentParser(description="XN Group 5 PDF-to-SMILES pipeline.")
    modes = parser.add_subparsers(dest="mode", required=True)
    live = modes.add_parser("run", help="Run live models on original PDFs.")
    live.add_argument("--papers", nargs="+", default=["1"])
    live.add_argument("--frontend", choices=FRONTENDS, default="docling")
    live.add_argument("--no-fallback", action="store_true")
    live.add_argument("--course-assembly", action=argparse.BooleanOptionalAction, default=True,
                      help="Reconstruct structures for bundled XN Papers 2, 4 and 19 (default).")
    live.add_argument("--dpi", type=int, default=300)
    live.add_argument("--confidence", type=float, default=0.25)
    live.add_argument("--device", default="cpu")
    live.add_argument("--cpu-threads", type=int, default=4)
    live.add_argument("--pdf-dir", type=Path, default=PDF_DIR)
    reference = live.add_mutually_exclusive_group()
    reference.add_argument("--reference-csv", type=Path, default=REFERENCES)
    reference.add_argument("--no-references", action="store_true")
    modes.add_parser("replay-assembly", help="Re-run the paper-specific assembly with upstream cached inputs.")
    args = parser.parse_args()
    if args.mode == "replay-assembly":
        print(replay_course_assembly())
        return
    try:
        run_pipeline(
            args.papers, frontend=args.frontend, fallback_on_empty=not args.no_fallback,
            dpi=args.dpi, confidence=args.confidence, device=args.device, cpu_threads=args.cpu_threads,
            pdf_dir=args.pdf_dir, reference_csv=None if args.no_references else args.reference_csv,
            course_assembly=args.course_assembly,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
