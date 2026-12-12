"""Run MolGlyph recognition and decode its captions."""

import importlib.util
import sys
from time import perf_counter


RAW_FIELDS = (
    "crop_id", "paper_id", "raw_smiles", "inference_time",
    "raw_caption", "recognition_status", "error",
)


def load_caption_decoder(biominer):
    utility = biominer / "BioMiner" / "commons" / "molglyph_utils.py"
    spec = importlib.util.spec_from_file_location("xn_molglyph_postprocessing", utility)
    decoder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = decoder
    spec.loader.exec_module(decoder)
    return decoder


class Recognizer:
    def __init__(self, biominer, weights, device):
        import torch

        package_root = str(biominer / "BioMiner" / "MolScribe")
        if package_root not in sys.path:
            sys.path.insert(0, package_root)
        from molscribe import MolGlyph

        self.translator = load_caption_decoder(biominer).Translator
        self.model = MolGlyph(str(weights), device=torch.device(device), num_workers=1)

    def decode(self, caption):
        caption = caption.strip()
        if "<sep>" not in caption:
            return caption
        translated = self.translator.refactor(caption)
        if translated is None or not isinstance(translated.smi, str):
            raise ValueError("BioMiner's decoder could not reconstruct the caption")
        return translated.smi.strip()

    def predict(self, crops, run_dir):
        import numpy as np
        from PIL import Image

        for crop in crops:
            start = perf_counter()
            record = {
                "crop_id": crop["crop_id"], "paper_id": crop["paper_id"],
                "raw_smiles": "", "raw_caption": "", "recognition_status": "ok", "error": "",
            }
            try:
                # Passing RGB pixels also works with Unicode paths on Windows.
                with Image.open(run_dir / crop["crop_path"]) as image:
                    rgb = np.asarray(image.convert("RGB"))
                caption = self.model.predict_image(rgb)
                if not isinstance(caption, str):
                    raise TypeError(f"Expected a string, received {type(caption).__name__}")
                record["raw_caption"] = caption
            except Exception as error:
                record["recognition_status"] = "recognition_error"
                record["error"] = f"{type(error).__name__}: {error}"
            else:
                try:
                    record["raw_smiles"] = self.decode(caption)
                    if not record["raw_smiles"]:
                        record["recognition_status"] = "empty_output"
                except Exception as error:
                    record["recognition_status"] = "decoder_error"
                    record["error"] = f"{type(error).__name__}: {error}"
            record["inference_time"] = round(perf_counter() - start, 6)
            yield record
