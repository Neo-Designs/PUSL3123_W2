"""Grad-CAM (Selvaraju et al., 2017): which image regions support a prediction."""
import torch
import torch.nn.functional as F


def target_layer(model):
    """The activation before the last pooling layer: 12 x 12 positions with three blocks."""
    return model.features[-2]


def grad_cam(model, x, class_index=None):
    """Heat maps in 0-1 for a normalised batch, and the class each one explains.

    Each feature map is weighted by the mean gradient of the class score, and only regions
    that raise the score are kept.
    """
    stored = {}

    def keep(_layer, _inputs, output):
        stored["maps"] = output
        output.retain_grad()

    handle = target_layer(model).register_forward_hook(keep)
    try:
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            logits = model(x)
            if class_index is None:
                class_index = logits.argmax(1)
            model.zero_grad(set_to_none=True)
            logits.gather(1, class_index[:, None]).sum().backward()
        maps = stored["maps"]
        weights = maps.grad.mean((2, 3), keepdim=True)
        cam = F.relu((weights * maps).sum(1, keepdim=True)).detach()
    finally:
        handle.remove()
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return cam / cam.amax((1, 2), keepdim=True).clamp(min=1e-8), class_index
