import math
from typing import Dict, Optional, Tuple, Union, List

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image


TensorOrArray = Union[torch.Tensor, np.ndarray]


def _to_tensor_image(img: TensorOrArray, device: torch.device) -> torch.Tensor:
    """
    Convert input image to 3xHxW float tensor in [0,1] on the given device.
    Accepts HxWx3 numpy array, HxWx3 torch tensor, or CHW torch tensor.
    """
    if isinstance(img, np.ndarray):
        t = torch.from_numpy(img)
    else:
        t = img
    if t.dim() == 3 and t.shape[-1] == 3:  # HWC
        t = t.permute(2, 0, 1)
    if t.dim() != 3 or t.shape[0] != 3:
        raise ValueError("Expected image with shape HxWx3 or 3xHxW")
    t = t.to(device=device, dtype=torch.float32)
    # Assume input possibly in 0..255 or 0..1; normalize to 0..1
    if t.max() > 1.5:
        t = t / 255.0
    return t


def _dinov2_preprocess() -> transforms.Compose:
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]
    scale_size = 256
    crop_size = 224
    interpolation = transforms.InterpolationMode.BICUBIC
    return transforms.Compose([
        transforms.Resize(scale_size, interpolation=interpolation, antialias=True),
        transforms.CenterCrop(crop_size),
        transforms.Normalize(norm_mean, norm_std),
    ])


def load_dinov2(model_name: str = "dinov2_vits14", device: Optional[torch.device] = None) -> torch.nn.Module:
    """
    Load a DINOv2 ViT model via torch.hub. Default is small/14.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.hub.load("facebookresearch/dinov2", model_name)
    model = model.to(device)
    model.eval()
    return model


def load_backbone(model_name: str, device: Optional[torch.device] = None) -> torch.nn.Module:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = model_name.strip()
    dinov3_alias = {"dinov3_vit7b16": "facebook/dinov3-vit7b16-pretrain-lvd1689m"}
    is_dinov2 = name.startswith("dinov2_")
    is_dinov3 = name.startswith("dinov3_") or name.startswith("facebook/") or "dinov3" in name
    if is_dinov2:
        return load_dinov2(model_name=name, device=device)
    if is_dinov3:
        try:
            from transformers import AutoModel
        except Exception as e:
            raise RuntimeError("Transformers is required for DINOv3 models. Please `pip install transformers`.") from e
        hf_id = dinov3_alias.get(name, name)
        model = AutoModel.from_pretrained(hf_id)
        model = model.to(device)
        model.eval()
        return model
    return load_dinov2(model_name=name, device=device)


def _get_patch_tokens_dinov2(model: torch.nn.Module, img_chw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """
    Compute last-layer normalized CLS and patch tokens from DINOv2 forward_features.

    Returns (cls_token[B,C], patch_tokens[B,H*W,C], (H, W)).
    """
    prep = _dinov2_preprocess()
    inp = prep(img_chw).unsqueeze(0)  # [1,3,H,W]
    with torch.no_grad():
        feats = model.forward_features(inp)
        # Common keys: 'x_norm_clstoken' (B,C), 'x_norm_patchtokens' (B, N, C)
        if "x_norm_patchtokens" not in feats:
            raise RuntimeError("DINOv2 forward_features did not return 'x_norm_patchtokens'.")
        patch_tokens = feats["x_norm_patchtokens"]  # [B, N, C]
        if "x_norm_clstoken" in feats:
            cls = feats["x_norm_clstoken"]  # [B, C]
        else:
            # Fallback: mean pool tokens as pseudo-CLS
            cls = patch_tokens.mean(dim=1)

    # Infer patch grid size assuming square grid
    n = patch_tokens.shape[1]
    h = int(math.sqrt(n))
    w = n // h
    if h * w != n:
        # If non-square, approximate as (h, w) with h=floor(sqrt(n))
        h = int(math.floor(math.sqrt(n)))
        w = n // h
    return cls, patch_tokens, (h, w)


def _collect_attn_probs_dinov2(model: torch.nn.Module, inp_bchw: torch.Tensor) -> List[torch.Tensor]:
    """
    Collect attention probability tensors from each transformer block by temporarily
    monkey-patching the Attention forward to expose softmax(qk^T) as a tensor.
    Works with current DINOv2 hub where attn_drop is a float, not a Dropout module.
    Returns a list of tensors [B, heads, 1+N, 1+N].
    """
    attn_list: List[torch.Tensor] = []

    # Identify attention-like modules by class name to avoid importing hub internals
    targets: List[torch.nn.Module] = []
    for m in model.modules():
        clsname = m.__class__.__name__
        if clsname in ("Attention", "MemEffAttention") and hasattr(m, "qkv"):
            targets.append(m)

    original_forwards = {}

    def make_forward_with_capture(mod: torch.nn.Module):
        orig_fwd = mod.forward
        original_forwards[mod] = orig_fwd

        def wrapped(x: torch.Tensor, *args, **kwargs):
            # Re-implement standard attention to expose attn probs
            B, N, C = x.shape
            qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, C // mod.num_heads)
            q, k, v = torch.unbind(qkv, 2)
            q, k, v = [t.transpose(1, 2) for t in [q, k, v]]  # [B,H,N,C/H]
            # scale from module if present, else compute
            scale = getattr(mod, "scale", (C // mod.num_heads) ** -0.5)
            attn = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)  # [B,H,N,N]
            attn_list.append(attn)
            x_out = attn @ v  # [B,H,N,C/H]
            x_out = x_out.transpose(1, 2).contiguous().view(B, N, C)
            # downstream projection path mirrors original forward
            proj = getattr(mod, "proj", None)
            proj_drop = getattr(mod, "proj_drop", None)
            if proj is not None:
                x_out = proj(x_out)
            if proj_drop is not None:
                x_out = proj_drop(x_out)
            return x_out

        mod.forward = wrapped  # type: ignore[assignment]

    try:
        for m in targets:
            make_forward_with_capture(m)
        with torch.no_grad():
            _ = model.forward_features(inp_bchw)
    finally:
        # restore
        for m, f in original_forwards.items():
            m.forward = f  # type: ignore[assignment]

    return attn_list


def _attention_rollout(attn_list: List[torch.Tensor], discard_ratio: float = 0.0) -> torch.Tensor:
    """
    Standard attention rollout: average heads, add identity residual per layer,
    row-normalize, and multiply across layers. Returns [B, 1+N, 1+N].
    """
    if len(attn_list) == 0:
        raise RuntimeError("No attention maps collected from model blocks.")

    fused: List[torch.Tensor] = []
    for A in attn_list:
        # A: [B, heads, 1+N, 1+N]
        A = A.mean(dim=1)  # [B, 1+N, 1+N]
        A = torch.clamp(A, min=0.0)
        if discard_ratio > 0:
            # threshold per-batch via quantile to drop low attention
            q = torch.quantile(A.reshape(A.shape[0], -1), discard_ratio, dim=1)
            q = q.view(-1, 1, 1)
            A = torch.where(A < q, torch.zeros_like(A), A)
        A = A / (A.sum(dim=-1, keepdim=True) + 1e-6)
        fused.append(A)

    B, L, _ = fused[0].shape
    I = torch.eye(L, device=fused[0].device, dtype=fused[0].dtype).unsqueeze(0)  # [1,L,L]
    R = I.repeat(B, 1, 1)
    for A in fused:
        A_hat = A + I
        A_hat = A_hat / (A_hat.sum(dim=-1, keepdim=True) + 1e-6)
        R = A_hat @ R
    return R


def rollout_saliency_from_image(
    model: torch.nn.Module,
    img_chw: torch.Tensor,
    token_hw: Optional[Tuple[int, int]] = None,
    discard_ratio: float = 0.0,
) -> torch.Tensor:
    """
    Compute an attention rollout saliency map [1,1,h,w] from a CHW image tensor
    using the same preprocessing as token extraction.
    """
    prep = _dinov2_preprocess()
    inp = prep(img_chw).unsqueeze(0)  # [1,3,H,W]
    attn_list = _collect_attn_probs_dinov2(model, inp)
    R = _attention_rollout(attn_list, discard_ratio=discard_ratio)  # [1,1+N,1+N]
    vec = R[:, 0, 1:]  # [1,N]
    n = vec.shape[-1]
    if token_hw is None:
        h = int(math.sqrt(n))
        w = n // h
    else:
        h, w = token_hw
    attn = vec.view(1, 1, h, w)
    # Normalize to 0..1 for visualization and binarization
    attn = attn - attn.amin(dim=(2, 3), keepdim=True)
    attn = attn / (attn.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6))
    return attn


def gradcam_cls_head_saliency(
    model: torch.nn.Module,
    img_chw: torch.Tensor,
    token_hw: Optional[Tuple[int, int]] = None,
    class_idx: Optional[int] = None,
) -> torch.Tensor:
    """
    Class-specific Grad-CAM over patch tokens using the classification head.
    Requires the model to expose a classifier head (e.g., model.head).
    Produces [1,1,h,w] map normalized to 0..1.
    """
    if not hasattr(model, 'head') or not isinstance(getattr(model, 'head'), torch.nn.Module):
        raise RuntimeError('Model has no classification head; cannot compute class-specific CAM')
    prep = _dinov2_preprocess()
    inp = prep(img_chw).unsqueeze(0)  # [1,3,H,W]
    inp = inp.requires_grad_(True)
    with torch.enable_grad():
        feats = model.forward_features(inp)
        if 'x_norm_patchtokens' not in feats:
            raise RuntimeError("forward_features missing x_norm_patchtokens")
        patch_tokens = feats['x_norm_patchtokens']  # [1,N,C]
        cls = feats.get('x_norm_clstoken', patch_tokens.mean(dim=1))  # [1,C]
        patch_tokens.retain_grad()
        logits = model.head(cls)  # [1,num_classes]
        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())
        score = logits[0, class_idx]
        score.backward(retain_graph=True)
        grads = patch_tokens.grad  # [1,N,C]
        cam_tokens = None
        if grads is not None:
            weights = grads.mean(dim=1, keepdim=True)  # [1,1,C]
            cam_tokens = torch.relu((patch_tokens * weights).sum(dim=-1, keepdim=True))  # [1,N,1]
        else:
            # Fallback: gradient-weighted attention of the last block
            attns = []
            grad_attns = []
            original = {}
            def wrap_attn(mod):
                orig = mod.forward
                def wrapped(x: torch.Tensor, *args, **kwargs):
                    B,N,C = x.shape
                    qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, C // mod.num_heads)
                    q,k,v = torch.unbind(qkv, 2)
                    q,k,v = [t.transpose(1,2) for t in [q,k,v]]
                    scale = getattr(mod, 'scale', (C // mod.num_heads) ** -0.5)
                    attn = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
                    attns.append(attn)
                    attn.retain_grad()
                    out = attn @ v
                    out = out.transpose(1,2).contiguous().view(B,N,C)
                    if getattr(mod, 'proj', None) is not None:
                        out = mod.proj(out)
                    if getattr(mod, 'proj_drop', None) is not None:
                        out = mod.proj_drop(out)
                    return out
                original[mod] = orig
                mod.forward = wrapped
            targets = []
            for m in model.modules():
                if m.__class__.__name__ in ('Attention','MemEffAttention') and hasattr(m,'qkv'):
                    targets.append(m)
            for m in targets:
                wrap_attn(m)
            # forward again with hooks
            feats2 = model.forward_features(inp)
            cls2 = feats2.get('x_norm_clstoken', feats2['x_norm_patchtokens'].mean(dim=1))
            logits2 = model.head(cls2)
            logits2[0, class_idx].backward(retain_graph=True)
            # take last layer attn and its grad
            if len(attns)>0 and attns[-1].grad is not None:
                A = attns[-1]   # [1,H,N,N]
                G = attns[-1].grad  # [1,H,N,N]
                w = G.mean(dim=(2,3), keepdim=True)  # [1,H,1,1]
                A_fused = (A * w).sum(dim=1)  # [1,N,N]
                # CLS row to patches
                n = A_fused.shape[-1]-1
                if token_hw is None:
                    h = int(math.sqrt(n)); w_ = n // h
                else:
                    h, w_ = token_hw
                vec = A_fused[:, 0, 1:1+n].view(1,1,h,w_)
                cam = vec - vec.amin(dim=(2,3), keepdim=True)
                cam = cam / (cam.amax(dim=(2,3), keepdim=True).clamp_min(1e-6))
                for m,orig in original.items():
                    m.forward = orig
                return cam
            for m,orig in original.items():
                m.forward = orig
            raise RuntimeError('Unable to compute gradients for CAM')
        n = cam_tokens.shape[1]
        if token_hw is None:
            h = int(math.sqrt(n)); w = n // h
        else:
            h, w = token_hw
        cam = cam_tokens.transpose(1,2).view(1,1,h,w)
        cam = cam - cam.amin(dim=(2,3), keepdim=True)
        cam = cam / (cam.amax(dim=(2,3), keepdim=True).clamp_min(1e-6))
        return cam


def _get_patch_tokens_hf_vit(model: torch.nn.Module, img_chw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    prep = _dinov2_preprocess()
    inp = prep(img_chw).unsqueeze(0)
    with torch.no_grad():
        try:
            out = model(pixel_values=inp)
        except Exception:
            out = model(inp)
        if hasattr(out, 'last_hidden_state'):
            hidden = out.last_hidden_state
        elif isinstance(out, (list, tuple)):
            hidden = out[0]
        else:
            hidden = out['last_hidden_state']
        cls = hidden[:, 0, :]
        patch_tokens = hidden[:, 1:, :]
    n = patch_tokens.shape[1]
    h = int(math.sqrt(n))
    w = n // h
    if h * w != n:
        h = int(math.floor(math.sqrt(n)))
        w = n // h
    return cls, patch_tokens, (h, w)


def get_cls_and_tokens(model: torch.nn.Module, img_chw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    try:
        return _get_patch_tokens_dinov2(model, img_chw)
    except Exception:
        return _get_patch_tokens_hf_vit(model, img_chw)


def attention_from_cls_similarity(cls: torch.Tensor, patch_tokens: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
    """
    Construct an attention-like saliency map as cosine similarity between CLS and patch tokens.

    Returns attention map [1, 1, H, W] in 0..1.
    """
    cls = torch.nn.functional.normalize(cls, dim=-1)
    patches = torch.nn.functional.normalize(patch_tokens, dim=-1)
    sim = torch.einsum("bc,bnc->bn", cls, patches)  # [B, N]
    b = sim.shape[0]
    attn = sim.view(b, 1, hw[0], hw[1])
    # Normalize per-sample to 0..1
    attn = attn - attn.amin(dim=(2, 3), keepdim=True)
    denom = attn.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    attn = attn / denom
    return attn


def _otsu_threshold(values: np.ndarray) -> float:
    """
    Compute Otsu threshold for values in [0,1].
    """
    vals = np.clip(values.astype(np.float64), 0.0, 1.0)
    hist, bin_edges = np.histogram(vals, bins=256, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    prob = hist / hist.sum()
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * (bin_edges[:-1] + bin_edges[1:]) / 2.0)
    mu_t = mu[-1]
    sigma_b_sq = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega) + 1e-12)
    sigma_b_sq[~np.isfinite(sigma_b_sq)] = -1.0
    idx = int(np.argmax(sigma_b_sq))
    thr = (bin_edges[idx] + bin_edges[idx + 1]) / 2.0
    return float(thr)


def binarize_attention(attn_map: torch.Tensor, method: str = "otsu", thr_value: float = 0.5) -> torch.Tensor:
    """
    Binarize an attention map [1,1,H,W] to a mask [1,1,H,W] with values {0,1}.
    """
    if attn_map.dim() != 4 or attn_map.shape[1] != 1:
        raise ValueError("Expected attention map shape [B,1,H,W]")
    attn_np = attn_map.detach().cpu().numpy()
    mask = np.zeros_like(attn_np, dtype=np.float32)
    for i in range(attn_np.shape[0]):
        a = attn_np[i, 0]
        if method.lower() == "otsu":
            thr = _otsu_threshold(a)
        elif method.lower() in ("bimodal", "bi-modal"):
            # simple bimodal: mid-point between two histogram peaks
            hist, bin_edges = np.histogram(a, bins=256, range=(0.0, 1.0))
            peaks = hist.argsort()[-2:]
            lo, hi = np.sort(peaks)
            thr = (bin_edges[lo] + bin_edges[hi + 1]) / 2.0
        elif method.lower() in ("hard", "fixed"):
            thr = float(np.clip(thr_value, 0.0, 1.0))
        else:
            raise ValueError(f"Unknown thresholding method: {method}")
        mask[i, 0] = (a >= thr).astype(np.float32)
    return torch.from_numpy(mask).to(attn_map.device)


def _resize_mask_to_tokens(mask: torch.Tensor, token_hw: Tuple[int, int]) -> torch.Tensor:
    """
    Resize a binary mask [1,1,H,W] to patch grid [1,1,h,w] using nearest.
    """
    return torch.nn.functional.interpolate(mask, size=token_hw, mode="nearest")


def extract_fg_bg_features_from_tokens(
    patch_tokens: torch.Tensor,  # [1, N, C]
    mask_tokens_hw: torch.Tensor,  # [1,1,h,w] in {0,1}
    token_hw: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute mean feature for foreground and background.
    Returns (fg_feat[C], bg_feat[C]).
    """
    b, n, c = patch_tokens.shape
    assert b == 1, "Batch size >1 not supported in this helper"
    h, w = token_hw
    mask_tokens = mask_tokens_hw.view(b, 1, h * w)  # [1,1,N]
    mask_tokens = mask_tokens[..., :n]  # guard if minor mismatch

    fg_sel = mask_tokens.bool().squeeze(0).squeeze(0)  # [N]
    bg_sel = ~fg_sel
    tokens = patch_tokens.squeeze(0)  # [N,C]
    # Avoid empty selection
    if fg_sel.any():
        fg_feat = tokens[fg_sel].mean(dim=0)
    else:
        fg_feat = tokens.mean(dim=0)
    if bg_sel.any():
        bg_feat = tokens[bg_sel].mean(dim=0)
    else:
        bg_feat = tokens.mean(dim=0)
    return fg_feat, bg_feat



def _orthogonalize_features(fg: torch.Tensor, bg: torch.Tensor):
    """
    Given 1-D feature tensors fg and bg (shape [C]), return
    q_obj: fg orthogonalized w.r.t. bg, L2-normalized
    q_ctx: bg orthogonalized w.r.t. fg, L2-normalized
    """
    # Ensure 1-D
    fg1 = fg.view(-1)
    bg1 = bg.view(-1)
    # Normalize inputs
    eps = 1e-6
    fg_n = fg1 / (fg1.norm(p=2) + eps)
    bg_n = bg1 / (bg1.norm(p=2) + eps)
    # Remove projection components
    proj_fg_on_bg = (fg_n @ bg_n) * bg_n
    proj_bg_on_fg = (bg_n @ fg_n) * fg_n
    q_obj = fg_n - proj_fg_on_bg
    q_ctx = bg_n - proj_bg_on_fg
    # Normalize outputs, guard near-zero
    q_obj_norm = q_obj.norm(p=2)
    if q_obj_norm < eps:
        q_obj = fg_n
    else:
        q_obj = q_obj / q_obj_norm
    q_ctx_norm = q_ctx.norm(p=2)
    if q_ctx_norm < eps:
        q_ctx = bg_n
    else:
        q_ctx = q_ctx / q_ctx_norm
    return q_obj, q_ctx

def att_saliency_binarize(
    image: TensorOrArray,
    model: Optional[torch.nn.Module] = None,
    model_name: str = "dinov2_vits14",
    device: Optional[Union[str, torch.device]] = None,
    thresholding: str = "otsu",
    threshold_value: float = 0.5,
    saliency_method: str = "cls_sim",  # or "rollout" or "cls_cam"
    class_idx: Optional[int] = None,
    discard_ratio: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """
    Main entry: given a target image, compute an attention-like saliency map
    from the last layer tokens, binarize, and return foreground/background features.

    Returns dict with keys:
      - attn_map: [1,1,H',W'] attention map (0..1)
      - mask: [1,1,H',W'] binary mask
      - fg_feat: [C]
      - bg_feat: [C]
      - patch_tokens: [1,N,C]
      - token_hw: (h,w)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    # Load model if not provided
    if model is None:
        model = load_dinov2(model_name=model_name, device=device)

    img_chw = _to_tensor_image(image, device)

    # Get last-layer tokens and a CLS reference
    cls, patch_tokens, token_hw = get_cls_and_tokens(model, img_chw)

    # Build attention map
    if saliency_method == "cls_sim":
        attn = attention_from_cls_similarity(cls, patch_tokens, token_hw)  # [1,1,h,w]
    elif saliency_method == "rollout":
        attn = rollout_saliency_from_image(model, img_chw, token_hw=token_hw, discard_ratio=discard_ratio)
    
    elif saliency_method == "cls_cam":
        attn = gradcam_cls_head_saliency(model, img_chw, token_hw=token_hw, class_idx=class_idx)
    else:
        raise ValueError(f"Unknown saliency_method: {saliency_method}")

    # Binarize for a hard foreground/background split
    mask = binarize_attention(attn, method=thresholding, thr_value=threshold_value)  # [1,1,h,w]

    # Features
    fg_feat, bg_feat = extract_fg_bg_features_from_tokens(patch_tokens, mask, token_hw)

    # Also compute soft-attention-weighted features (no hard threshold)
    # Treat attn in [0,1] as soft foreground probability per token
    h, w = token_hw
    weights = attn.view(1, 1, h * w)[..., : patch_tokens.shape[1]]  # [1,1,N]
    weights = weights.clamp(0.0, 1.0)
    tokens = patch_tokens  # [1,N,C]
    wsum = weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # [1,1,1]
    fg_feat_soft = (tokens * weights.transpose(1, 2)).sum(dim=1) / wsum.squeeze(-1)  # [1,C]
    bg_weights = 1.0 - weights
    bwsum = bg_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    bg_feat_soft = (tokens * bg_weights.transpose(1, 2)).sum(dim=1) / bwsum.squeeze(-1)  # [1,C]

    
    # Orthogonalized features (hard-mask derived)
    q_obj, q_ctx = _orthogonalize_features(fg_feat, bg_feat)
    # Orthogonalized features (soft-attention derived)
    q_obj_soft, q_ctx_soft = _orthogonalize_features(fg_feat_soft.squeeze(0), bg_feat_soft.squeeze(0)) if fg_feat_soft.dim()==2 else _orthogonalize_features(fg_feat_soft, bg_feat_soft)
    return {
        "attn_map": attn.detach(),
        "mask": mask.detach(),
        "fg_feat": fg_feat.detach(),
        "bg_feat": bg_feat.detach(),
        "q_obj": q_obj.detach(),
        "q_ctx": q_ctx.detach(),
        "fg_feat_soft": fg_feat_soft.squeeze(0).detach(),
        "bg_feat_soft": bg_feat_soft.squeeze(0).detach(),
        "q_obj_soft": q_obj_soft.detach(),
        "q_ctx_soft": q_ctx_soft.detach(),
        "patch_tokens": patch_tokens.detach(),
        "token_hw": torch.tensor(token_hw, device=patch_tokens.device),
    }


def upsample_attn_mask_to_image(
    attn_map: torch.Tensor,
    mask: torch.Tensor,
    orig_hw: Tuple[int, int],
    scale_size: int = 256,
    crop_size: int = 224,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Map token-grid attention and mask back to the original image size by
    approximately inverting the preprocessing (Resize(shorter=256) + CenterCrop(224)).

    Inputs:
      - attn_map: [1,1,h,w] attention map (0..1)
      - mask:     [1,1,h,w] binary mask
      - orig_hw:  (H0, W0) of the original image

    Returns:
      - attn_full: [1,1,H0,W0]
      - mask_full: [1,1,H0,W0]
    """
    if attn_map.dim() != 4 or attn_map.shape[1] != 1:
        raise ValueError("attn_map expected shape [B,1,h,w]")
    if mask.shape != attn_map.shape:
        raise ValueError("mask must have the same shape as attn_map")

    device = attn_map.device
    b, _, h, w = attn_map.shape
    if b != 1:
        raise ValueError("Only batch size 1 supported for upsampling helper")

    H0, W0 = orig_hw
    # 1) Upsample token-grid to crop_size x crop_size
    attn_224 = F.interpolate(attn_map, size=(crop_size, crop_size), mode="bilinear", align_corners=False)
    mask_224 = F.interpolate(mask, size=(crop_size, crop_size), mode="nearest")

    # 2) Forward compute Resize(shorter=scale_size) on original image to get (H1, W1)
    if H0 <= W0:
        H1 = scale_size
        W1 = int(round(W0 * (scale_size / float(H0))))
    else:
        W1 = scale_size
        H1 = int(round(H0 * (scale_size / float(W0))))

    # 3) Center place the 224x224 crop back into an empty (H1,W1) canvas
    canvas_attn = torch.zeros((1, 1, H1, W1), device=device, dtype=attn_224.dtype)
    canvas_mask = torch.zeros((1, 1, H1, W1), device=device, dtype=mask_224.dtype)
    ty = max(0, (H1 - crop_size) // 2)
    tx = max(0, (W1 - crop_size) // 2)
    canvas_attn[:, :, ty:ty + crop_size, tx:tx + crop_size] = attn_224
    canvas_mask[:, :, ty:ty + crop_size, tx:tx + crop_size] = mask_224

    # 4) Resize back to original size (H0, W0)
    attn_full = F.interpolate(canvas_attn, size=(H0, W0), mode="bilinear", align_corners=False)
    mask_full = F.interpolate(canvas_mask, size=(H0, W0), mode="nearest")
    return attn_full, mask_full

# --------------------------
# Test/Debug Visualization
# --------------------------

def _colorize_heatmap_np(map01: np.ndarray) -> np.ndarray:
    v = np.clip(map01.astype(np.float32), 0.0, 1.0)
    h, w = v.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    m1 = v < 0.5
    if np.any(m1):
        t = (v[m1] / 0.5)
        out[m1, 0] = t
        out[m1, 1] = t
        out[m1, 2] = 1.0 - t
    m2 = ~m1
    if np.any(m2):
        t = (v[m2] - 0.5) / 0.5
        out[m2, 0] = 1.0
        out[m2, 1] = 1.0 - t
        out[m2, 2] = 0.0
    return np.clip(out, 0.0, 1.0)


def _overlay_colormap_np(rgb: np.ndarray, map01: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    if rgb.dtype != np.float32 and rgb.dtype != np.float64:
        base = rgb.astype(np.float32) / 255.0
    else:
        base = np.clip(rgb, 0.0, 1.0)
    heat = _colorize_heatmap_np(map01)
    m = np.clip(map01[..., None], 0.0, 1.0)
    vis = base * (1 - alpha * m) + heat * (alpha * m)
    return np.clip(vis, 0.0, 1.0)


def test_visualize_q_features(image_path: str, outdir: str, model_name: str = "dinov2_vits14", saliency_method: str = "cls_sim", discard_ratio: float = 0.0) -> None:
    import os
    os.makedirs(outdir, exist_ok=True)
    pil = Image.open(image_path).convert("RGB")
    img_np = np.array(pil)
    H0, W0 = img_np.shape[0], img_np.shape[1]
    try:
        model = load_backbone(model_name)
    except Exception:
        model = load_dinov2(model_name)
    out = att_saliency_binarize(image=img_np, model=model, thresholding="otsu", saliency_method=saliency_method, discard_ratio=discard_ratio)
    attn = out["attn_map"]
    mask = out["mask"]
    patch_tokens = out["patch_tokens"][0]
    token_hw_t = out["token_hw"]
    token_h, token_w = int(token_hw_t[0].item()), int(token_hw_t[1].item())
    tokens_n = torch.nn.functional.normalize(patch_tokens, dim=-1)
    q_obj = torch.nn.functional.normalize(out["q_obj"], dim=0)
    q_ctx = torch.nn.functional.normalize(out["q_ctx"], dim=0)
    cos_q = torch.dot(q_obj, q_ctx).item()
    print(f"cos(q_obj, q_ctx) = {cos_q:.4f}")
    sim_obj = (tokens_n @ q_obj).view(token_h, token_w)
    sim_ctx = (tokens_n @ q_ctx).view(token_h, token_w)
    def _norm01(x: torch.Tensor) -> torch.Tensor:
        x = x - x.min()
        return x / (x.max().clamp_min(1e-6))
    sim_obj_01 = _norm01(sim_obj).unsqueeze(0).unsqueeze(0)
    sim_ctx_01 = _norm01(sim_ctx).unsqueeze(0).unsqueeze(0)
    zero_mask = torch.zeros_like(sim_obj_01)
    attn_full, _ = upsample_attn_mask_to_image(attn, mask, (H0, W0))
    obj_full, _ = upsample_attn_mask_to_image(sim_obj_01, zero_mask, (H0, W0))
    ctx_full, _ = upsample_attn_mask_to_image(sim_ctx_01, zero_mask, (H0, W0))
    attn_full_np = attn_full[0, 0].detach().cpu().numpy()
    obj_full_np = obj_full[0, 0].detach().cpu().numpy()
    ctx_full_np = ctx_full[0, 0].detach().cpu().numpy()
    Image.fromarray((_colorize_heatmap_np(attn_full_np) * 255).astype(np.uint8)).save(os.path.join(outdir, "attn_full_heat.png"))
    Image.fromarray((_overlay_colormap_np(img_np, obj_full_np, alpha=0.6) * 255).astype(np.uint8)).save(os.path.join(outdir, "q_obj_overlay.png"))
    Image.fromarray((_overlay_colormap_np(img_np, ctx_full_np, alpha=0.6) * 255).astype(np.uint8)).save(os.path.join(outdir, "q_ctx_overlay.png"))
    mask_tokens = torch.nn.functional.interpolate(mask, size=(token_h, token_w), mode="nearest")[0, 0] > 0.5
    fg_tokens = tokens_n[mask_tokens.flatten()]
    bg_tokens = tokens_n[~mask_tokens.flatten()]
    fg_sim = (fg_tokens @ q_obj).mean().item() if fg_tokens.numel() > 0 else float('nan')
    bg_sim = (bg_tokens @ q_obj).mean().item() if bg_tokens.numel() > 0 else float('nan')
    print(f"mean cos(q_obj, FG tokens) = {fg_sim:.4f}")
    print(f"mean cos(q_obj, BG tokens) = {bg_sim:.4f}")

