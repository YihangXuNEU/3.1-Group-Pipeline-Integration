"""Replay course-specific assembly using archived model and OCR outputs."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .pipeline import PDF_DIR, REFERENCES, ROOT


def replay_course_assembly(output_root=None):
    import yaml

    source = ROOT / "upstream" / "jasfer"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(output_root or ROOT / "outputs").resolve() / f"{timestamp}_cached_assembly"
    shutil.copytree(source / "cached_a300", output)
    config = yaml.safe_load((source / "config.yaml").read_text(encoding="utf-8"))
    config["data"].update(pdf_dir=str(PDF_DIR), ground_truth_csv=str(REFERENCES))
    config_path = output / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    metadata = {
        "kind": "cached_assembly_replay", "status": "running",
        "source_commit": "08e06b465f8df0ab84b50fe6af1b4ba4e679b07a",
        "fresh_stages": ["validation", "course-specific assembly", "abbreviation expansion", "scoring"],
        "cached_inputs": sorted(path.name for path in (source / "cached_a300").iterdir()),
    }
    metadata_path = output / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (output / "replay.log").open("w", encoding="utf-8") as log:
        run = subprocess.run(
            [sys.executable, str(source / "run_all.py"), "--config", str(config_path), "--results", str(output)],
            cwd=source, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            check=False,
        )
    metadata["status"] = "complete" if run.returncode == 0 else "failed"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if run.returncode:
        raise RuntimeError(f"Cached assembly exited with code {run.returncode}. Inspect {output / 'replay.log'}.")
    return output
