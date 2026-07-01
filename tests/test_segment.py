"""Contract tests — fail against the starter stubs; make them pass."""

import json
import os
import numpy as np
from PIL import Image
from segment import load_dataset, predict_instances, create_model, compute_map


def _make_tiny_dataset(tmp_path):
    """Create a minimal dataset for testing."""
    img_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()

    # Two 64x64 images with 2 instances each
    for i in range(2):
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(img).save(str(img_dir / f"img_{i:04d}.png"))

        mask = np.zeros((64, 64, 2), dtype=np.uint8)
        mask[10:30, 10:30, 0] = 255  # instance 0
        mask[35:55, 35:55, 1] = 255  # instance 1
        np.save(str(mask_dir / f"mask_{i:04d}.npy"), mask)

    csv_path = tmp_path / "annotations.csv"
    csv_path.write_text(
        "image_id,num_instances,instance_types,bboxes_json\n"
        'img_0000.png,2,["circle","rectangle"],"[[10,10,30,30],[35,35,55,55]]"\n'
        'img_0001.png,2,["triangle","circle"],"[[10,10,30,30],[35,35,55,55]]"\n'
    )
    return str(tmp_path)


def test_load_dataset_returns_images_and_masks(tmp_path):
    path = _make_tiny_dataset(tmp_path)
    images, masks, annotations = load_dataset(path)
    assert len(images) == 2
    assert len(masks) == 2
    assert images[0].shape == (64, 64, 3)
    assert masks[0].shape[2] == 2  # 2 instances
    assert len(annotations) == 2


def test_predict_returns_instances():
    model = create_model(num_classes=4)
    img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    result = predict_instances(model, img)
    assert "masks" in result
    assert "boxes" in result
    assert "labels" in result
    assert "scores" in result


def test_compute_map_returns_score():
    pred = {
        "masks": np.ones((1, 64, 64), dtype=np.uint8),
        "boxes": np.array([[10, 10, 30, 30]]),
        "labels": np.array([1]),
        "scores": np.array([0.9]),
    }
    target = {
        "masks": np.ones((1, 64, 64), dtype=np.uint8),
        "boxes": np.array([[10, 10, 30, 30]]),
        "labels": np.array([1]),
    }
    score = compute_map([pred], [target], iou_threshold=0.5)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
