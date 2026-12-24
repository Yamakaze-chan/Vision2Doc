"""Rebuild DOCX from previous OCR debug output, without loading AI models."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("debug_dir", type=Path, help="Folder with 01_preprocessed.png and result_split.json")
    parser.add_argument("--output", type=Path, help="New DOCX path; original remains unchanged")
    args = parser.parse_args()
    data = json.loads((args.debug_dir / "result_split.json").read_text(encoding="utf-8-sig"))
    image = cv2.imdecode(np.fromfile(args.debug_dir / "01_preprocessed.png", dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error("Cannot decode 01_preprocessed.png")
    output = args.output or args.debug_dir / "rebuild_v19.docx"
    if output.exists():
        parser.error(f"Output already exists: {output}; specify a new --output")
    output.parent.mkdir(parents=True, exist_ok=True)
    rebuilder = AbsoluteDocxRebuilder()
    rebuilder.build(image, data["boxes"], output, output.with_suffix(".layout.json"))
    output.with_suffix(".structure.json").write_text(json.dumps(rebuilder.structure_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DOCX: {output}")
    print("Cached OCR text is unchanged; run the normal OCR pipeline to recover missing rows.")

if __name__ == "__main__":
    main()
