"""Model creation and inference for instance segmentation."""


def create_model(num_classes: int):
    """Create a Mask R-CNN model ready for fine-tuning.

    Parameters
    ----------
    num_classes : int
        Number of classes (including background).

    Returns
    -------
    model : torch.nn.Module
        A Mask R-CNN model with the head replaced for ``num_classes``.
    """
    raise NotImplementedError("Implement create_model using torchvision's maskrcnn_resnet50_fpn.")


def predict_instances(model, image):
    """Run inference on a single image and return instance predictions.

    Parameters
    ----------
    model : torch.nn.Module
        A trained Mask R-CNN model in eval mode.
    image : np.ndarray or torch.Tensor
        An RGB image (H, W, 3) or tensor (3, H, W).

    Returns
    -------
    dict with keys:
        - ``masks``  : np.ndarray of shape (N, H, W), binary masks per instance
        - ``boxes``  : np.ndarray of shape (N, 4), bounding boxes [x0, y0, x1, y1]
        - ``labels`` : np.ndarray of shape (N,), predicted class labels
        - ``scores`` : np.ndarray of shape (N,), confidence scores
    """
    raise NotImplementedError("Implement predict_instances for single-image inference.")
