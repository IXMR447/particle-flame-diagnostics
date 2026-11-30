import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

LOCAL_SAM = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "segment-anything"))
if os.path.isdir(LOCAL_SAM) and LOCAL_SAM not in sys.path:
    sys.path.insert(0, LOCAL_SAM)

from segment_anything import SamPredictor, sam_model_registry


def load_sam_predictor(checkpoint, model_type="vit_b", device="cpu"):
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to(device=device)
    sam.eval()
    return SamPredictor(sam)
