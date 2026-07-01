"""Dataset loading utilities for instance segmentation."""


def load_dataset(path: str):
    """Load images and per-instance masks from the dataset directory.

    Parameters
    ----------
    path : str
        Root path containing ``images/``, ``masks/``, and ``annotations.csv``.

    Returns
    -------
    images : list[np.ndarray]
        List of RGB images as NumPy arrays (H, W, 3).
    masks : list[np.ndarray]
        List of per-instance mask arrays (H, W, N) where N = num instances.
    annotations : list[dict]
        List of annotation dicts with keys: image_id, num_instances,
        instance_types, bboxes.
    """
    raise NotImplementedError("Implement load_dataset to load images, masks, and annotations.")
