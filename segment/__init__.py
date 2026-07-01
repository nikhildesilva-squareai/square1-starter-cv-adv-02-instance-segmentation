"""Instance segmentation package."""

from segment.data import load_dataset
from segment.model import create_model, predict_instances
from segment.metrics import compute_map

__all__ = ["load_dataset", "create_model", "predict_instances", "compute_map"]
