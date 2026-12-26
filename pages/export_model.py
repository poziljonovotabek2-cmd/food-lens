"""Convert Food101_model.pt to ONNX for the browser version.

    pip install onnx onnxscript
    python pages/export_model.py food101.onnx
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main  # noqa: E402

if len(sys.argv) != 2:
    raise SystemExit(__doc__)
main.DATABASE_URL = ""
main.load_model()
torch.onnx.export(
    main.model.cpu(), (torch.zeros(1, 3, 224, 224),), sys.argv[1],
    input_names=["image"], output_names=["logits"],
    opset_version=18, dynamo=True, external_data=False,
)
