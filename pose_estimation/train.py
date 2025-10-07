from typing import Optional, Tuple, Callable

import numpy as np
import torch
import wandb
from pose_estimation.distance_based_loss import DistanceBasedScoreLoss, DistanceBasedScoreLossOrientation

from pose_estimation.test import test_pose_estimation, test_pose_estimation_with_orientation
from scene.scene_structure import SceneInfo
from utils.graphics_utils import fov2focal
from transformers.optimization import Adafactor



def train_id_module(
    ckpt_path,
    dino_features,
    device,
    id_module,
    rays_generator,
    scene_info: SceneInfo,
    scene_name,
    use_wandb: bool = False,
    start_iterations: int = 0,
    renewal_every_n_iterations: int = 10,
    display_every_n_iterations: int = 20,
    val_every_n_iterations: int = 20,
    n_iterations: int = 1000,
    gradient_accumulation_steps: int = 32,
    lock_backbone: bool = True,
    train_with_orientation: bool = False,
):
    id_module.train()
    
    if lock_backbone:
        id_module.backbone_wrapper.eval()
        add_parameters = []
    else:
        add_parameters = list(id_module.backbone_wrapper.parameters())
    
    parameters = [p for n, p in id_module.named_parameters() if not n.startswith('backbone_wrapper')]
    parameters.extend(add_parameters)
    optimizer = Adafactor(parameters)
    if train_with_orientation:
        loss_fn = DistanceBasedScoreLossOrientation()
    else:
        loss_fn = DistanceBasedScoreLoss()
    running_loss = 0.0

    rays_ori, rays_dirs, rays_rgb, dinos = None, None, None, None
    target_scores = None
    for iteration in range(start_iterations, n_iterations):
        if iteration % renewal_every_n_iterations == 0:
            rays_ori, rays_dirs, rays_rgb, dinos = rays_generator() # if dino_features is not None, dinos is an empty list []
        optimizer.zero_grad()

        img_idx = torch.randint(
            0,
            len(scene_info.train_cameras),
            (gradient_accumulation_steps,),
            dtype=torch.long,
            device=device,
        )

        accumulation_loss = 0.0
        accumulation_cam_up = 0.0
        accumulation_scores_loss = 0.0
        for gradient_accumulation_step in range(gradient_accumulation_steps):
            gradient_camera_info = scene_info.train_cameras[
                img_idx[gradient_accumulation_step]
            ]
            tensor_image = torch.from_numpy(np.array(gradient_camera_info.image))
            train_img = tensor_image.to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            train_img = train_img / 255.0
            if train_img.shape[-1] == 4:
                train_img_mask = train_img[..., -1] > 0.3
                train_img = torch.multiply(train_img[..., :3], train_img[..., -1:]) + (
                    1 - train_img[..., -1:]
                )
            else:
                train_img_mask = torch.ones_like(
                    train_img[..., -1], dtype=torch.bool, device=device
                )

            w2c = torch.eye(4, dtype=torch.float32, device=device)
            w2c[:3, :3] = torch.transpose(
                torch.from_numpy(gradient_camera_info.R), -1, -2
            ).to(device, non_blocking=True)
            w2c[:3, -1] = torch.from_numpy(gradient_camera_info.T).to(
                device, non_blocking=True
            )
            c2w = torch.inverse(w2c)

            target_camera_pose = c2w
            focalX = fov2focal(gradient_camera_info.FovX, gradient_camera_info.width)
            focalY = fov2focal(gradient_camera_info.FovY, gradient_camera_info.height)
            target_camera_intrinsic = torch.tensor(
                [
                    [focalX, 0.0, gradient_camera_info.width / 2],
                    [0.0, focalY, gradient_camera_info.height / 2],
                    [0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
                device=device,
            )

            # Make predictions for this batch
            if train_with_orientation:
                scores, attn_map, img_features, rays_idx, scores_orientation, attn_map_orientation = id_module(
                    train_img, train_img_mask, rays_ori, rays_dirs, rays_rgb, dinos
                )
            else:
                scores, attn_map, img_features, rays_idx = id_module(
                    train_img, train_img_mask, rays_ori, rays_dirs, rays_rgb, dinos
                )

            if train_with_orientation:
                loss_score, target_scores, target_scores_orientation = loss_fn(
                    scores,
                    scores_orientation,
                    target_camera_pose,
                    target_camera_intrinsic,
                    rays_ori[rays_idx],
                    rays_dirs[rays_idx],
                    attn_map.shape[-2],
                    id_module.backbone_wrapper.backbone_wh,
                )
            else:
                loss_score, target_scores = loss_fn(
                    scores,
                    target_camera_pose,
                    target_camera_intrinsic,
                    rays_ori[rays_idx],
                    rays_dirs[rays_idx],
                    attn_map.shape[-2],
                    id_module.backbone_wrapper.backbone_wh,
                    model_up=model_up,
                )

            combined_loss_score = loss_score
            if combined_loss_score.isnan().any():
                continue

            # Compute the loss and its gradients
            loss = combined_loss_score / gradient_accumulation_steps
            loss.backward()

            accumulation_loss += combined_loss_score.item()
            accumulation_scores_loss += loss_score.item() / gradient_accumulation_steps

        # Adjust learning weights
        optimizer.step()

        if use_wandb:
            wandb.log({
                "train_loss": accumulation_loss,
                "train_loss_score": accumulation_scores_loss,
            })

        # Gather data and report
        running_loss += accumulation_loss
        if iteration % display_every_n_iterations == display_every_n_iterations - 1:
            last_loss = running_loss / display_every_n_iterations  # loss per batch
            print(f"[{iteration}] loss: {last_loss}")
            running_loss = 0.0

        if iteration % val_every_n_iterations == val_every_n_iterations - 1:
            print("Eval on train...")
            if train_with_orientation:
                (
                    _,
                    train_avg_translation_error,
                    train_avg_angular_error,
                    train_avg_score,
                    train_recall,
                ) = test_pose_estimation_with_orientation(
                    scene_info.train_cameras,
                    id_module,
                    rays_ori,
                    rays_dirs,
                    rays_rgb,
                    dinos,
                    scene_name=scene_name,
                    loss_fn=loss_fn,
                )
            else:
                (
                    _,
                    train_avg_translation_error,
                    train_avg_angular_error,
                    train_avg_score,
                    train_recall,
                ) = test_pose_estimation(
                    scene_info.train_cameras,
                    id_module,
                    rays_ori,
                    rays_dirs,
                    rays_rgb,
                    model_up,
                    scene_name=scene_name,
                    loss_fn=loss_fn,
                )

            if use_wandb:
                wandb.log({
                    "train_avg_translation_error": train_avg_translation_error,
                    "train_avg_angular_error": train_avg_angular_error,
                    "train_avg_loss_score": train_avg_score,
                    # "train_recall": train_recall,
                })

            print("Eval on validation...")
            if train_with_orientation:
                (
                    _,
                    val_avg_translation_error,
                    val_avg_angular_error,
                    val_avg_score,
                    val_recall,
                ) = test_pose_estimation_with_orientation(
                    scene_info.test_cameras,
                    id_module,
                    rays_ori,
                    rays_dirs,
                    rays_rgb,
                    dinos,
                    scene_name=scene_name,
                    loss_fn=loss_fn,
                )
            else:
                (
                    _,
                    val_avg_translation_error,
                    val_avg_angular_error,
                    val_avg_score,
                    val_recall,
                ) = test_pose_estimation(
                    scene_info.test_cameras,
                    id_module,
                    rays_ori,
                    rays_dirs,
                    rays_rgb,
                    model_up,
                    scene_name=scene_name,
                    loss_fn=loss_fn,
                )

            if use_wandb:
                wandb.log({
                    "val_avg_translation_error": val_avg_translation_error,
                    "val_avg_angular_error": val_avg_angular_error,
                    "val_avg_loss_score": val_avg_score,
                })

            id_module.train()
            if lock_backbone:
                id_module.backbone_wrapper.eval()

    torch.save(
        {
            "epoch": n_iterations,
            "model_state_dict": id_module.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "running_loss": running_loss,
        },
        ckpt_path,
    )
