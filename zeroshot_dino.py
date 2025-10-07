import os
import torch
from tqdm import tqdm
from functools import partial
import numpy as np
import einops
import argparse
from PIL import Image
import open3d as o3d
import torch.nn.functional as F
from utils.graphics_utils import focal2fov
from scene import GaussianModel, load_data, render, Camera, PipelineParams
from pose_estimation.sampling import generate_all_possible_rays_with_dino
from pose_estimation.error_computation import (
    compute_translation_error,
    compute_angular_error,
)
from statistics import mean
from torchvision import transforms
from pose_estimation.line_intersection import (
    compute_line_intersection_impl2,
    exclude_negatives,
    make_rotation_mat,
)

def compose_camera_input(c2w_matrix, K, device):
    w2c = np.linalg.inv(c2w_matrix)
    R = np.transpose(w2c[:3, :3])
    T = w2c[:3, 3]
    width = int((K[0, 2] + 0.5) * 2)
    height = int((K[1, 2] + 0.5) * 2)
    FovY = focal2fov(K[1, 1], height)
    FovX = focal2fov(K[0, 0], width)
    image = torch.zeros((3, height, width)).float().to(device)
    
    camera = Camera(R, T, FovX, FovY, image)
    return camera

def render_camera(c2w_matrix, K, gs_model, device):
    camera = compose_camera_input(c2w_matrix.cpu().numpy(), K, device)
    
    parser = argparse.ArgumentParser()
    pipeline = PipelineParams(parser)    
    bg_color = torch.tensor([1.0, 1.0, 1.0], device=device).float()

    render_image = render(camera, gs_model, pipeline, bg_color)["render"]
    render_image_np = render_image.detach().cpu().numpy().transpose(1, 2, 0)
    render_image_np = (render_image_np * 255).astype(np.uint8)
    return render_image_np

def load_model(splat_filepath, device, sh_degrees=0):
    # Load 3DGS gaussian model
    model = GaussianModel(sh_degrees)
    model.load_ply(splat_filepath)
    model = model.to(device)

    for param in model.parameters():
        param.requires_grad = False
    return model

def explore_model(model: GaussianModel, dino_features: np.ndarray):
    point, dirs, rgb, dino_features = generate_all_possible_rays_with_dino(
        model,
        dino_features,
        sample_quadricell_targets=50,
    )
    return point, dirs, rgb, dino_features

def load_dino_model(device):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model = model.to(device)
    return model

def get_img_dino_feature(model, img):
    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=img.device)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=img.device)
    
    scale_size = 14
    resize_size = 256
    crop_size = 224
    interpolation = transforms.InterpolationMode.BICUBIC
    transformations = transforms.Compose([
        transforms.Resize(resize_size, interpolation=interpolation, antialias=True),
        transforms.CenterCrop(crop_size),
        transforms.Normalize(norm_mean, norm_std),
    ])
    h = crop_size // scale_size
    w = crop_size // scale_size
    
    permuted_img = img[None].permute(0, 3, 1, 2)  # [B, H, W, 3] => [B, 3, H, W]
    norm_img = transformations(permuted_img)

    with torch.no_grad():
        img_features = model.forward_features(norm_img)['x_norm_patchtokens'][0]
        img_features = img_features.reshape(h, w, -1)
        img_features = img_features.permute(2, 0, 1)    # [c, h, w]
    return img_features

def get_topk_ray_ind_weights(dino_model, img, rays_ori, rays_dirs, rays_rgb, dino_features, k=100):
    img_features = get_img_dino_feature(dino_model, img)
    img_features_lc = einops.rearrange(img_features, 'c h w -> (h w) c')

    dino_norm = F.normalize(dino_features, p=2, dim=1)
    feat_norm = F.normalize(img_features_lc, p=2, dim=1)
    similarity_scores_ln = feat_norm @ dino_norm.T

    score_n = torch.sum(similarity_scores_ln, dim=0)
    chunk_topk = torch.topk(score_n, k=k)
    
    return chunk_topk.indices, chunk_topk.values

# use cameras_info as input to quantize errors
def estimate_pose(
    cameras_info,
    dino_model,
    rays_ori,
    rays_dirs,
    rays_rgb,
    dino_features,
):
    dino_model.eval()

    results = []
    translation_errors = []
    angular_errors = []
    for img_idx, camera_info in enumerate(tqdm(cameras_info)):
        w2c = torch.eye(4, dtype=torch.float32, device=rays_ori.device)
        w2c[:3, :3] = torch.transpose(torch.from_numpy(camera_info.R), -1, -2).to(rays_ori.device)
        w2c[:3, -1] = torch.from_numpy(camera_info.T).to(rays_ori.device)
        c2w = torch.inverse(w2c)
        gt_c2w = c2w

        tensor_image = torch.from_numpy(np.array(camera_info.image))
        obs_img = tensor_image.to(rays_ori.device, dtype=torch.float32)
        obs_img = obs_img / 255.0

        if obs_img.shape[-1] == 4:
            mask_img = obs_img[..., -1] > 0.3
            obs_img = torch.multiply(obs_img[..., :3], obs_img[..., -1:]) + (1 - obs_img[..., -1:])
        else:
            mask_img = torch.ones_like(obs_img[..., -1], dtype=torch.bool, device=rays_ori.device)

        idx, weights = get_topk_ray_ind_weights(dino_model, obs_img, rays_ori, rays_dirs, rays_rgb, dino_features)
        camera_up_dir = torch.tensor([0.0, 1.0, 0.0], device=rays_ori.device).float()

        unique_elements, counts = torch.unique(rays_ori[idx], return_counts=True, dim=0)
        mask = torch.isin(rays_ori[idx], unique_elements[counts == 1], assume_unique=True).any(dim=1)
        idx = idx[mask]
        weights = weights[mask]

        weights = torch.divide(weights, torch.sum(weights))
        camera_optical_center = compute_line_intersection_impl2(rays_ori[idx], rays_dirs[idx])
        weights = torch.multiply(
            weights,
            exclude_negatives(camera_optical_center, rays_ori[idx], rays_dirs[idx]),
        )
        weights = torch.divide(weights, torch.sum(weights))
        camera_optical_center = compute_line_intersection_impl2(rays_ori[idx], rays_dirs[idx])

        camera_watch_dir = torch.multiply(rays_dirs[idx], weights[:, None]).sum(dim=0)
        camera_watch_dir = torch.divide(camera_watch_dir, torch.linalg.norm(camera_watch_dir, dim=-1, keepdim=True))

        c2w_matrix = torch.eye(4, dtype=rays_ori.dtype, device=rays_ori.device)
        w2c_rotation_matrix = make_rotation_mat(-camera_watch_dir, camera_up_dir)
        if torch.linalg.det(w2c_rotation_matrix) < 1.0e-7:
            print("extracted rotation matrix is singular")
            w2c_rotation_matrix = torch.eye(3)
        c2w_matrix[:3, :3] = torch.linalg.inv(w2c_rotation_matrix)
        c2w_matrix[:3, -1] = camera_optical_center

        if torch.isnan(c2w_matrix).any():
            print("wrong c2w")
            c2w_matrix = torch.eye(4, dtype=rays_ori.dtype, device=rays_ori.device)

        gt_camera_position = (
            torch.tensor(
                [0.0, 0.0, 0.0, 1.0], dtype=rays_ori.dtype, device=rays_ori.device
            ).reshape(1, 4)
            @ gt_c2w[:3, :].T
        )
        
        pred_camera_position = (
            torch.tensor(
                [0.0, 0.0, 0.0, 1.0], dtype=rays_ori.dtype, device=rays_ori.device
            ).reshape(1, 4)
            @ c2w_matrix[:3, :].T
        )

        translation_error = compute_translation_error(gt_camera_position, pred_camera_position)
        angular_error = compute_angular_error(c2w_matrix[:3, :3], gt_c2w[:3, :3])

        translation_errors.append(translation_error.item())
        angular_errors.append(angular_error.item())

        gt_image = np.array(camera_info.image)
        pred_image = render_camera(c2w_matrix, K, gs_model, device)
        concat_image = np.concatenate([gt_image, pred_image], axis=1)

        results.append({
            "pred_c2w": c2w_matrix.cpu().numpy(),
            "gt_c2w": gt_c2w.cpu().numpy(),
            "concat_image": concat_image,
        })
    
    avg_translation_error = mean(translation_errors)
    avg_angular_error = mean(angular_errors)
    print("Average translation error: ", avg_translation_error)
    print("Average angular error: ", avg_angular_error)

    return results


def get_topk_points(dino_model, img, dino_features, k=100):
    img_features = get_img_dino_feature(dino_model, img)
    img_features_lc = einops.rearrange(img_features, 'c h w -> (h w) c')

    dino_norm = F.normalize(dino_features, p=2, dim=1)
    feat_norm = F.normalize(img_features_lc, p=2, dim=1)
    similarity_scores_ln = feat_norm @ dino_norm.T
    
    score_n = torch.sum(similarity_scores_ln, dim=0)
    chunk_topk = torch.topk(score_n, k=k)
    
    return chunk_topk.indices, chunk_topk.values


device = "cuda"
lock_backbone = True
global_args = {
    "sh_degree": 0,
    "white_background": False,
    "load_train": False,
}

# suppose all scene share only one id checkpoint
save_folder = "/home/mmvc/ExternalStorage/yijie/code/gs-navigate/6dgs_logs"
os.makedirs(save_folder, exist_ok=True)
root_folder = "/home/mmvc/ExternalStorage/yijie/code/gs-navigate/gs_collect_data"
scene_name = "4ok3usBNeis"
scene_folder = os.path.join(root_folder, scene_name)
K_path = os.path.join(scene_folder, "K.npy")
K = np.load(K_path)
splat_filepath = os.path.join(scene_folder, "dinov2", "gaussians.ply")
dino_path = os.path.join(scene_folder, "dinov2", "features.npy")
dino_features = np.load(dino_path)
dino_features = torch.from_numpy(dino_features).to(device)

gs_model = load_model(splat_filepath, device)
scene_info = load_data(scene_folder, global_args)
dino_model = load_dino_model(device)
image = scene_info.test_cameras[16].image
image_np = np.array(image)
image_tensor = torch.from_numpy(image_np / 255.0).to(device).float()

rays_ori, rays_dirs, rays_rgb, dino_features = explore_model(gs_model, dino_features)

topk_points_indices, _ = get_topk_points(dino_model, image_tensor, dino_features)
all_xyz = gs_model.get_xyz
filtered_xyz = all_xyz[topk_points_indices]
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(filtered_xyz.cpu().numpy())
o3d.io.write_point_cloud(os.path.join("topk_points.ply"), pcd)
exit()

results = estimate_pose(scene_info.test_cameras, dino_model, rays_ori, rays_dirs, rays_rgb, dino_features)

for i, result in enumerate(results):
    concat_image = result["concat_image"]
    Image.fromarray(concat_image).save(os.path.join(save_folder, f"{i}.png"))
