import argparse
import os
from typing import Optional

import numpy as np
from PIL import Image
import torch

from .att_seg import att_saliency_binarize, load_dinov2, load_backbone, upsample_attn_mask_to_image


def save_gray(image_01: np.ndarray, path: str) -> None:
    image_01 = np.clip(image_01, 0.0, 1.0)
    img = (image_01 * 255.0).astype(np.uint8)
    Image.fromarray(img).save(path)

def save_rgb(image_01: np.ndarray, path: str) -> None:
    image_01 = np.clip(image_01, 0.0, 1.0)
    img = (image_01 * 255.0).astype(np.uint8)
    Image.fromarray(img).save(path)

def make_overlay(rgb: np.ndarray, mask01: np.ndarray, color=(0, 255, 0), alpha: float = 0.4) -> np.ndarray:
    """
    Overlay a colored mask on top of the RGB image for visualization.
    rgb: HxWx3 uint8 or float 0..1
    mask01: HxW float 0..1
    color: overlay color in RGB (0..255)
    alpha: overlay opacity on masked regions
    Returns HxWx3 float 0..1
    """
    if rgb.dtype != np.float32 and rgb.dtype != np.float64:
        base = rgb.astype(np.float32) / 255.0
    else:
        base = np.clip(rgb, 0.0, 1.0)
    h, w = base.shape[:2]
    if mask01.shape != (h, w):
        raise ValueError("Mask size mismatch with RGB image")
    color01 = np.array(color, dtype=np.float32) / 255.0
    overlay = np.tile(color01[None, None, :], (h, w, 1))
    m = np.clip(mask01[..., None], 0.0, 1.0)
    vis = base * (1 - alpha * m) + overlay * (alpha * m)
    return np.clip(vis, 0.0, 1.0)

def apply_binary_mask(rgb: np.ndarray, mask01: np.ndarray, bg_color=(0, 0, 0)) -> np.ndarray:
    """
    Apply binary mask to RGB image: keep foreground, replace background by bg_color.
    Returns HxWx3 float 0..1
    """
    if rgb.dtype != np.float32 and rgb.dtype != np.float64:
        base = rgb.astype(np.float32) / 255.0
    else:
        base = np.clip(rgb, 0.0, 1.0)
    h, w = base.shape[:2]
    if mask01.shape != (h, w):
        raise ValueError("Mask size mismatch with RGB image")
    bg = np.array(bg_color, dtype=np.float32) / 255.0
    bg = np.tile(bg[None, None, :], (h, w, 1))
    m = (mask01 > 0.5).astype(np.float32)[..., None]
    comp = base * m + bg * (1 - m)
    return np.clip(comp, 0.0, 1.0)

def save_with_alpha(rgb: np.ndarray, mask01: np.ndarray, path: str) -> None:
    """
    Save an RGBA PNG where alpha is the mask (foreground opaque, background transparent).
    """
    if rgb.dtype != np.float32 and rgb.dtype != np.float64:
        base = rgb.astype(np.float32) / 255.0
    else:
        base = np.clip(rgb, 0.0, 1.0)
    alpha = np.clip(mask01, 0.0, 1.0)
    rgba = np.concatenate([base, alpha[..., None]], axis=-1)
    rgba = (rgba * 255.0).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(path)

def remap_soft_mask(mask01: np.ndarray, clip_low: float = 0.1, clip_high: float = 0.99, gamma: float = 1.5) -> np.ndarray:
    """
    Improve soft mask clarity by clipping percentile tails and applying gamma.
    Returns mask in [0,1].
    """
    m = np.clip(mask01.astype(np.float32), 0.0, 1.0)
    lo = np.quantile(m, np.clip(clip_low, 0.0, 1.0))
    hi = np.quantile(m, np.clip(clip_high, 0.0, 1.0))
    if hi <= lo + 1e-6:
        return m
    m = (m - lo) / (hi - lo)
    m = np.clip(m, 0.0, 1.0)
    if gamma is not None and gamma > 0:
        m = np.power(m, gamma)
    return np.clip(m, 0.0, 1.0)

def apply_soft_focus(rgb: np.ndarray, mask01: np.ndarray, bg_dim: float = 0.2) -> np.ndarray:
    """
    Keep foreground close to original, dim background to bg_dim.
    out = rgb * (bg_dim + (1-bg_dim)*mask)
    """
    if rgb.dtype != np.float32 and rgb.dtype != np.float64:
        base = rgb.astype(np.float32) / 255.0
    else:
        base = np.clip(rgb, 0.0, 1.0)
    m = np.clip(mask01.astype(np.float32), 0.0, 1.0)[..., None]
    k = float(np.clip(bg_dim, 0.0, 1.0))
    out = base * (k + (1.0 - k) * m)
    return np.clip(out, 0.0, 1.0)

def colorize_heatmap(map01: np.ndarray) -> np.ndarray:
    """
    Simple heatmap: blue -> yellow -> red through two linear segments.
    Input: HxW in [0,1]; Output: HxWx3 float in [0,1].
    """
    v = np.clip(map01.astype(np.float32), 0.0, 1.0)
    h, w = v.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    # segment 1: 0..0.5, blue(0,0,1) -> yellow(1,1,0)
    m1 = v < 0.5
    if np.any(m1):
        t = (v[m1] / 0.5)
        out[m1, 0] = t                 # R: 0 -> 1
        out[m1, 1] = t                 # G: 0 -> 1
        out[m1, 2] = 1.0 - t           # B: 1 -> 0
    # segment 2: 0.5..1.0, yellow(1,1,0) -> red(1,0,0)
    m2 = ~m1
    if np.any(m2):
        t = (v[m2] - 0.5) / 0.5
        out[m2, 0] = 1.0               # R: 1
        out[m2, 1] = 1.0 - t           # G: 1 -> 0
        out[m2, 2] = 0.0               # B: 0
    return np.clip(out, 0.0, 1.0)

def overlay_colormap(rgb: np.ndarray, map01: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """
    Overlay a colorized heatmap onto an RGB image. Alpha is scaled by map intensity.
    """
    if rgb.dtype != np.float32 and rgb.dtype != np.float64:
        base = rgb.astype(np.float32) / 255.0
    else:
        base = np.clip(rgb, 0.0, 1.0)
    heat = colorize_heatmap(map01)
    m = np.clip(map01[..., None], 0.0, 1.0)
    vis = base * (1 - alpha * m) + heat * (alpha * m)
    return np.clip(vis, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="Run attention saliency binarization on an input image")
    parser.add_argument("image", type=str, help="Path to input image (any size)")
    parser.add_argument("--outdir", type=str, default="att_seg_out", help="Output directory")
    parser.add_argument("--model", type=str, default="dinov3_vitg14", help="DINOv2 model name")
    parser.add_argument("--thresholding", type=str, default="otsu", choices=["otsu", "bimodal", "bi-modal", "hard", "fixed"], help="Thresholding method")
    parser.add_argument("--saliency", type=str, default="cls_sim", choices=["cls_sim", "rollout", "cls_cam"], help="Saliency method: cls_sim, rollout, or cls_cam (classification head Grad-CAM)")
    parser.add_argument("--discard_ratio", type=float, default=0.0, help="Rollout: fraction of lowest attentions to discard")
    parser.add_argument("--soft_gamma", type=float, default=1.5, help="Gamma to boost soft attention contrast (>=1 makes FG crisper)")
    parser.add_argument("--soft_clip_low", type=float, default=0.1, help="Lower clip percentile for soft attention remap (0..1)")
    parser.add_argument("--soft_clip_high", type=float, default=0.99, help="Upper clip percentile for soft attention remap (0..1)")
    parser.add_argument("--bg_dim", type=float, default=0.2, help="Background dim factor for soft focus composite (0..1)")
    parser.add_argument("--hard_thr", type=float, default=0.5, help="Threshold in [0,1] when --thresholding hard/fixed")
    parser.add_argument("--class_idx", type=int, default=None, help="For cls_cam: class index to target (default: top-1)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load image
    pil = Image.open(args.image).convert("RGB")
    img = np.array(pil)
    H0, W0 = img.shape[0], img.shape[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_backbone(args.model, device=device)

    out = att_saliency_binarize(
        img,
        model=model,
        thresholding=args.thresholding,
        threshold_value=args.hard_thr,
        saliency_method=args.saliency,
        class_idx=args.class_idx,
        discard_ratio=args.discard_ratio,
    )

    attn_t = out["attn_map"]  # [1,1,h,w]
    mask_t = out["mask"]      # [1,1,h,w]
    attn = attn_t[0, 0].cpu().numpy()
    mask = mask_t[0, 0].cpu().numpy()

    # Save token-grid sized visualizations (attention as heatmap by default)
    save_rgb(colorize_heatmap(attn), os.path.join(args.outdir, "attn.png"))
    # Also keep grayscale for reference
    save_gray(attn, os.path.join(args.outdir, "attn_gray.png"))
    save_gray(mask, os.path.join(args.outdir, "mask.png"))

    # Also save full-resolution (original image size) maps
    attn_full_t, mask_full_t = upsample_attn_mask_to_image(attn_t, mask_t, (H0, W0))
    attn_full = attn_full_t[0, 0].detach().cpu().numpy()
    mask_full = mask_full_t[0, 0].detach().cpu().numpy()
    # Save full-resolution attention as heatmap by default
    save_rgb(colorize_heatmap(attn_full), os.path.join(args.outdir, "attn_fullres.png"))
    # Also keep grayscale for reference
    save_gray(attn_full, os.path.join(args.outdir, "attn_fullres_gray.png"))
    save_gray(mask_full, os.path.join(args.outdir, "mask_fullres.png"))

    print("Saved:")
    print(os.path.join(args.outdir, "attn.png"))
    print(os.path.join(args.outdir, "attn_gray.png"))
    print(os.path.join(args.outdir, "mask.png"))
    print(os.path.join(args.outdir, "attn_fullres.png"))
    print(os.path.join(args.outdir, "attn_fullres_gray.png"))
    print(os.path.join(args.outdir, "mask_fullres.png"))

    # Visualize mask on the original image
    mask_full_bin = (mask_full > 0.5).astype(np.float32)
    overlay = make_overlay(img, mask_full, color=(0, 255, 0), alpha=0.4)
    masked = apply_binary_mask(img, mask_full_bin, bg_color=(0, 0, 0))
    save_rgb(overlay, os.path.join(args.outdir, "overlay_fullres.png"))
    save_rgb(masked, os.path.join(args.outdir, "masked_fullres.png"))
    # Also save RGBA cutout for easy compositing
    save_with_alpha(img, mask_full, os.path.join(args.outdir, "cutout_fullres.png"))

    # Visualize original attention map as a soft overlay (red tint, intensity=attn)
    attn_overlay = make_overlay(img, attn_full, color=(255, 0, 0), alpha=0.6)
    save_rgb(attn_overlay, os.path.join(args.outdir, "attn_overlay_fullres.png"))

    # Heatmap visualizations from soft attention
    attn_heat = colorize_heatmap(attn_full)
    save_rgb(attn_heat, os.path.join(args.outdir, "attn_heatmap_fullres.png"))
    attn_heat_overlay = overlay_colormap(img, attn_full, alpha=0.6)
    save_rgb(attn_heat_overlay, os.path.join(args.outdir, "attn_heat_overlay_fullres.png"))

    # Soft-masked composites using attention as alpha (enhanced clarity)
    attn_soft = remap_soft_mask(attn_full, clip_low=args.soft_clip_low, clip_high=args.soft_clip_high, gamma=args.soft_gamma)
    soft_masked = (img.astype(np.float32) / 255.0) * attn_soft[..., None]
    save_rgb(soft_masked, os.path.join(args.outdir, "soft_masked_fullres.png"))
    soft_focus = apply_soft_focus(img, attn_soft, bg_dim=args.bg_dim)
    save_rgb(soft_focus, os.path.join(args.outdir, "soft_focus_fullres.png"))
    save_with_alpha(img, attn_soft, os.path.join(args.outdir, "soft_cutout_fullres.png"))

    print(os.path.join(args.outdir, "overlay_fullres.png"))
    print(os.path.join(args.outdir, "masked_fullres.png"))
    print(os.path.join(args.outdir, "cutout_fullres.png"))
    print(os.path.join(args.outdir, "attn_overlay_fullres.png"))
    print(os.path.join(args.outdir, "attn_heatmap_fullres.png"))
    print(os.path.join(args.outdir, "attn_heat_overlay_fullres.png"))
    print(os.path.join(args.outdir, "soft_masked_fullres.png"))
    print(os.path.join(args.outdir, "soft_focus_fullres.png"))
    print(os.path.join(args.outdir, "soft_cutout_fullres.png"))
    print(f"fg_feat shape: {tuple(out['fg_feat'].shape)}  bg_feat shape: {tuple(out['bg_feat'].shape)}")


if __name__ == "__main__":
    main()
