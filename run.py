"""Entry point — train and evaluate the instance segmentation model."""

from segment import load_dataset, create_model, predict_instances, compute_map


def main():
    # 1. Load data
    # images, masks, annotations = load_dataset("data")

    # 2. Create model (4 classes: background + circle + rectangle + triangle)
    # model = create_model(num_classes=4)

    # 3. Train (implement your training loop here)
    # ...

    # 4. Predict on validation set
    # predictions = [predict_instances(model, img) for img in val_images]

    # 5. Evaluate
    # map_score = compute_map(predictions, val_targets, iou_threshold=0.5)
    # print(f"mAP@0.5: {map_score:.4f}")

    print("Implement the pipeline — see the stubs in segment/ and the failing tests.")


if __name__ == "__main__":
    main()
