"""Grad-CAM for the final convolutional feature block."""
import numpy as np
import torch
import torch.nn.functional as F


def make_gradcam(model, image_tensor, target_class=None, device=None):
    device = device or next(model.parameters()).device
    activations, gradients = {}, {}
    layer = model.features[-1]
    def save_activation(_module, _inputs, output):
        activations["value"] = output
    def save_gradient(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]
    forward_handle = layer.register_forward_hook(save_activation)
    backward_handle = layer.register_full_backward_hook(save_gradient)
    try:
        model.eval(); x = image_tensor.to(device).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        target_class = int(logits.argmax(1).item()) if target_class is None else int(target_class)
        logits[0, target_class].backward()
        acts, grads = activations["value"], gradients["value"]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()
    finally:
        forward_handle.remove(); backward_handle.remove()
