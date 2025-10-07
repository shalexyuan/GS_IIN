import math
import torch
import torch.nn.functional as F
from torchvision import transforms as T
from PIL import Image
import numpy as np
from typing import List, Tuple, Optional

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False


# ---------- Model & preprocess ----------

def _get_model(model_name: str = "dinov2_vitb14", device: Optional[str] = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load("facebookresearch/dinov2", model_name).to(device).eval()
    return model, device


def _infer_input_size_and_grid(model) -> Tuple[int, int, Tuple[int, int]]:
    size = 518  # safe default square for ViT-14
    patch = 14
    if hasattr(model, "patch_embed"):
        pe = model.patch_embed
        if hasattr(pe, "img_size"):
            img_size = pe.img_size
            size = img_size[0] if isinstance(img_size, tuple) else int(img_size)
        if hasattr(pe, "patch_size"):
            ps = pe.patch_size
            patch = ps if isinstance(ps, int) else int(ps[0])
    grid = (size // patch, size // patch)
    return size, patch, grid


def _preprocess_for_vit(pil: Image.Image, side: int):
    tfm = T.Compose([
        T.Resize(side, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(side),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    vis_tfm = T.Compose([
        T.Resize(side, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(side),
    ])
    vis_crop = vis_tfm(pil)
    x = tfm(pil).unsqueeze(0)
    return x, vis_crop


# ---------- Attention capture (compatible with current hub) ----------

def _register_attention_hooks(model):
    """
    Instead of hooking attn_drop (float in this hub), monkey-patch Attention/MemEffAttention
    forward to expose softmax(qk^T) as attention probs. Returns (attn_list, hooks)
    where hooks is a list of (module, orig_forward) to be restored.
    """
    attn_maps: List[torch.Tensor] = []
    hooks: List[Tuple[torch.nn.Module, object]] = []

    def make_forward_with_capture(mod: torch.nn.Module):
        orig_fwd = mod.forward

        def wrapped(x: torch.Tensor, *args, **kwargs):
            B, N, C = x.shape
            qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, C // mod.num_heads)
            q, k, v = torch.unbind(qkv, 2)
            q, k, v = [t.transpose(1, 2) for t in [q, k, v]]  # [B,H,N,C/H]
            scale = getattr(mod, "scale", (C // mod.num_heads) ** -0.5)
            attn = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)  # [B,H,N,N]
            attn_maps.append(attn.detach())
            x_out = attn @ v
            x_out = x_out.transpose(1, 2).contiguous().view(B, N, C)
            proj = getattr(mod, "proj", None)
            proj_drop = getattr(mod, "proj_drop", None)
            if proj is not None:
                x_out = proj(x_out)
            if proj_drop is not None:
                x_out = proj_drop(x_out)
            return x_out

        mod.forward = wrapped  # type: ignore[assignment]
        hooks.append((mod, orig_fwd))

    for m in model.modules():
        clsname = m.__class__.__name__
        if clsname in ("Attention", "MemEffAttention") and hasattr(m, "qkv"):
            make_forward_with_capture(m)

    return attn_maps, hooks


def _remove_hooks(hooks):
    for mod, orig in hooks:
        mod.forward = orig  # type: ignore[assignment]


# ---------- Attention processing ----------

def _head_fuse(attn: torch.Tensor, how: str = "mean") -> torch.Tensor:
    if how == "max":
        return attn.max(dim=1).values
    return attn.mean(dim=1)


def _get_num_register_tokens(model) -> int:
    return int(getattr(model, "num_register_tokens", 0))


def _cls_last_layer_map(attn_list: List[torch.Tensor], head_fusion: str = "mean", num_register_tokens: int = 0) -> torch.Tensor:
    A = _head_fuse(attn_list[-1], how=head_fusion)  # (B, N, N)
    B, N, _ = A.shape
    cls_row = A[:, 0, :]
    start = 1 + num_register_tokens
    patch_vec = cls_row[:, start:]  # (B, Npatch)
    n_patch = patch_vec.shape[-1]
    side = int(math.sqrt(n_patch))
    assert side * side == n_patch, f"Patch count {n_patch} is not a square"
    patch_map = patch_vec.reshape(B, 1, side, side)
    patch_map = patch_map - patch_map.amin(dim=(2, 3), keepdim=True)
    patch_map = patch_map / (patch_map.amax(dim=(2, 3), keepdim=True) + 1e-6)
    return patch_map


def _attention_rollout(attn_list: List[torch.Tensor], head_fusion: str = "mean", num_register_tokens: int = 0) -> torch.Tensor:
    A_layers = [_head_fuse(A, how=head_fusion) for A in attn_list]
    joint = None
    for A in A_layers:
        B, N, _ = A.shape
        I = torch.eye(N, device=A.device, dtype=A.dtype)[None, ...].expand(B, -1, -1)
        A_hat = A + I
        A_hat = A_hat / (A_hat.sum(dim=-1, keepdim=True) + 1e-6)
        joint = A_hat if joint is None else A_hat @ joint
    start = 1 + num_register_tokens
    cls_to_patches = joint[:, 0, start:]
    n_patch = cls_to_patches.shape[-1]
    side = int(math.sqrt(n_patch))
    assert side * side == n_patch, f"Patch count {n_patch} is not a square"
    patch_map = cls_to_patches.reshape(B, 1, side, side)
    patch_map = patch_map - patch_map.amin(dim=(2, 3), keepdim=True)
    patch_map = patch_map / (patch_map.amax(dim=(2, 3), keepdim=True) + 1e-6)
    return patch_map


def _overlay_heatmap_on_image(pil_square: Image.Image, heat_2d, alpha: float = 0.45) -> Image.Image:
    S = pil_square.size[0]
    heat = heat_2d.squeeze().detach().cpu().numpy() if isinstance(heat_2d, torch.Tensor) else heat_2d
    heat_uint8 = np.uint8(np.clip(heat, 0, 1) * 255)
    if _HAS_CV2:
        img_bgr = cv2.cvtColor(np.array(pil_square), cv2.COLOR_RGB2BGR)
        heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
        over = cv2.addWeighted(img_bgr, 1.0, heat_color, alpha, 0)
        over_rgb = cv2.cvtColor(over, cv2.COLOR_BGR2RGB)
        return Image.fromarray(over_rgb)
    else:
        r = Image.fromarray(heat_uint8, mode="L")
        zeros = Image.new("L", r.size, 0)
        heat_rgb = Image.merge("RGB", (r, zeros, zeros)).convert("RGBA")
        base = pil_square.convert("RGBA")
        heat_rgb.putalpha(Image.fromarray((heat_uint8.astype(np.float32) * (alpha)).astype(np.uint8)))
        return Image.alpha_composite(base, heat_rgb).convert("RGB")


# ---------- Public API ----------

@torch.no_grad()
def visualize_dinov2_attention(
    image_path: str,
    model_name: str = "dinov2_vitb14",
    method: str = "last",          # "last" or "rollout"
    head_fusion: str = "mean",     # "mean" or "max"
    save_path: Optional[str] = None,
):
    model, device = _get_model(model_name)
    side, patch, grid = _infer_input_size_and_grid(model)

    pil = Image.open(image_path).convert("RGB")
    x, vis_crop = _preprocess_for_vit(pil, side)
    x = x.to(device)

    attn_list, hooks = _register_attention_hooks(model)
    _ = model(x)
    _remove_hooks(hooks)

    num_reg = _get_num_register_tokens(model)
    if method == "rollout":
        patch_map = _attention_rollout(attn_list, head_fusion=head_fusion, num_register_tokens=num_reg)
    else:
        patch_map = _cls_last_layer_map(attn_list, head_fusion=head_fusion, num_register_tokens=num_reg)

    # Upsample to SxS
    Sp = vis_crop.size[0]
    heat_big = F.interpolate(patch_map, size=(Sp, Sp), mode="bilinear", align_corners=False)
    overlay = _overlay_heatmap_on_image(vis_crop, heat_big)

    if save_path:
        overlay.save(save_path)
        print(f"Saved overlay to: {save_path}")
    return overlay, vis_crop


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="dinov2_vitb14")
    parser.add_argument("--method", choices=["last", "rollout"], default="last")
    parser.add_argument("--head_fusion", choices=["mean", "max"], default="mean")
    parser.add_argument("--out", default="overlay.jpg")
    args = parser.parse_args()

    overlay, _ = visualize_dinov2_attention(
        args.image, model_name=args.model, method=args.method,
        head_fusion=args.head_fusion, save_path=args.out
    )

