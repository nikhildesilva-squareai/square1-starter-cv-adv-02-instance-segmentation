"""Evaluation metrics for instance segmentation."""


def compute_map(predictions: list, targets: list, iou_threshold: float = 0.5) -> float:
    """Compute mean Average Precision (mAP) at a given IoU threshold.

    Parameters
    ----------
    predictions : list[dict]
        Each dict has keys: ``masks``, ``boxes``, ``labels``, ``scores``.
    targets : list[dict]
        Each dict has keys: ``masks``, ``boxes``, ``labels``.
    iou_threshold : float
        IoU threshold for a prediction to count as a true positive.

    Returns
    -------
    float
        mAP score in [0, 1].
    """
    raise NotImplementedError("Implement compute_map using IoU-based matching.")
