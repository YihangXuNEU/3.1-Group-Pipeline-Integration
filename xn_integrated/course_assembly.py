"""Score the normal predictions together with freshly reconstructed course structures."""

import os
from pathlib import Path
import subprocess
import sys

from .evaluation import REFERENCE_FIELDS, SUMMARY_FIELDS, score, validate
from .pipeline import ROOT, read_rows, save_rows


SUPPORTED_PAPERS = ("2", "4", "19")
CANDIDATE_FIELDS = ("crop_id", "paper_id", "raw_smiles", "recognition_status", "method",
                    "source_file", "source_row")


def generated_candidates(folder):
    inputs = [
        (folder / "validated_predictions.csv", "canonical_smiles", "guided_recognition", {"valid"}),
        (folder / "expanded_predictions.csv", "expanded_smiles", "abbreviation_expansion", {"expanded_complete"}),
    ]
    inputs.extend((p, "assembled_smiles", "structure_assembly", None)
                  for p in sorted(folder.glob("assembled_*.csv")))
    for path, column, method, allowed in inputs:
        if not path.exists():
            continue
        for index, row in enumerate(read_rows(path), start=1):
            if (allowed is not None and row.get("status") not in allowed) or not row.get(column):
                continue
            yield {
                "crop_id": f"{path.stem}:{index}", "paper_id": row["paper_id"],
                "raw_smiles": row[column], "recognition_status": "ok", "method": method,
                "source_file": path.relative_to(folder.parent).as_posix(), "source_row": index,
            }


def score_with_assembly(run_dir, assembly_dir, paper_ids, references, validated, baseline):
    candidates = list(generated_candidates(assembly_dir))
    save_rows(run_dir / "assembly_candidates.csv", CANDIDATE_FIELDS, candidates)
    accepted = [row for row in validate(candidates) if row["status"] == "valid"]
    metrics, matches = score(paper_ids, references, [*validated, *accepted], baseline)
    save_rows(run_dir / "metrics_with_assembly.csv", SUMMARY_FIELDS, metrics)
    save_rows(run_dir / "reference_matches_with_assembly.csv", REFERENCE_FIELDS, matches)
    return {"candidates": len(candidates), "valid_candidates": len(accepted),
            "exactly_recovered": metrics[-1]["exactly_recovered"]}


def run_course_assembly(run_dir, papers, device, cpu_threads):
    assembly_dir = Path(run_dir) / "course_assembly"
    log_path = Path(run_dir) / "course_assembly.log"
    print(f"Running course structure assembly for papers {', '.join(papers)}. Progress: {log_path}", flush=True)
    command = [sys.executable, "-u", "-m", "xn_integrated.course_worker", "--output", str(assembly_dir),
               "--papers", *papers, "--device", device, "--cpu-threads", str(cpu_threads)]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"}, check=False)
    if process.returncode:
        raise RuntimeError(f"Course structure assembly failed. Inspect {log_path}.")
    return assembly_dir
