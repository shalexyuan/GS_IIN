import json
import os
import traceback
from functools import partial
from typing import Any
import numpy as np
import torch
import wandb
import yaml
from tqdm import tqdm
import configargparse
from pose_estimation.identification_module import IdentificationModuleNoUp
from pose_estimation.sampling import generate_all_possible_rays_from_navigable_positions, generate_all_possible_rays
from pose_estimation.test import test_pose_estimation, test_pose_estimation_with_orientation
from pose_estimation.train import train_id_module
from scene import GaussianModel, load_data
from pose_estimation.distance_based_loss import DistanceBasedScoreLoss, DistanceBasedScoreLossOrientation


def load_model(splat_filepath, device, sh_degrees=3):
    # Load 3DGS gaussian model
    model = GaussianModel(sh_degrees)
    model.load_ply(splat_filepath)
    model = model.to(device)

    for param in model.parameters():
        param.requires_grad = False
    return model


def pretrain_single_scene(
    exp_name: str,
    scene_filepath: str,
    splat_filepath: str,
    id_module_path: str,
    dino_feature_path: str,
    global_args,
    scene_name: str,
    use_dino: bool,
    starting_seed: int,
    lock_backbone: bool = True,
    device: str = "cuda",
    use_wandb: bool = False,
    train_with_orientation: bool = False,
    backbone_type: str = "dino",
):
    torch.manual_seed(starting_seed)
    gs_model = load_model(splat_filepath, device, sh_degrees=global_args["sh_degree"])
    scene_info = load_data(scene_filepath, global_args)
    if use_dino:
        dino_features = np.load(dino_feature_path)
        dino_features = torch.from_numpy(dino_features).to(device)
    else:
        dino_features = None

    id_module = (
        IdentificationModuleNoUp(backbone_type=backbone_type, train_with_orientation=train_with_orientation, use_dino=use_dino)
        .to(device, non_blocking=True)
        .train()
    )

    if lock_backbone:
        for parameter in id_module.backbone_wrapper.parameters():
            parameter.require_grad = False

    start_iterations = 0
    id_module_ckpt_path = os.path.join(id_module_path, f"id_module_{exp_name}.th")
    if os.path.exists(id_module_ckpt_path):
        print("Checkpoint already exist, skip training phase")
        ckpt_dict = torch.load(id_module_ckpt_path, map_location=device)
        id_module.load_state_dict(ckpt_dict["model_state_dict"])
        start_iterations = ckpt_dict["epoch"]
    
    generator_callable = partial(explore_model, gs_model, dino_features)

    train_id_module(
        id_module_ckpt_path,
        dino_features,
        device,
        id_module,
        generator_callable,
        scene_info,
        scene_name,
        use_wandb=use_wandb,
        start_iterations=start_iterations,
        lock_backbone=lock_backbone,
        train_with_orientation=train_with_orientation
    )

    print("Training complete starting testing phase...")
    print("Testing overfit performances...")
    rays_ori, rays_dirs, rays_rgb, dinos = explore_model(gs_model, dino_features)

    if train_with_orientation:
        loss_fn = DistanceBasedScoreLossOrientation()
    else:
        loss_fn = DistanceBasedScoreLoss()

    if train_with_orientation:
        (
            _,
            overfit_avg_translation_error,
            overfit_avg_angular_error,
            overfit_avg_score,
            overfit_recall,
        ) = test_pose_estimation_with_orientation(
            scene_info.test_cameras,
            id_module,
            rays_ori,
            rays_dirs,
            rays_rgb,
            dinos,
            scene_name=scene_name,
            loss_fn=loss_fn
        )
    else:
        (
            _,
            overfit_avg_translation_error,
            overfit_avg_angular_error,
            overfit_avg_score,
            overfit_recall,
        ) = test_pose_estimation(
            scene_info.test_cameras,
            id_module,
            rays_ori,
            rays_dirs,
            rays_rgb,
            model_up,
            scene_name=scene_name,
            loss_fn=loss_fn
        )
    
    print("Overfit AVG translation error: ", overfit_avg_translation_error)
    print("Overfit AVG angular error: ", overfit_avg_angular_error)
    print("Overfit AVG score error: ", overfit_avg_score)
    print("Overfit recall: ", overfit_recall)

    print("Testing performances on same points...")
    if train_with_orientation:
        (
            test_results,
            test_avg_translation_error,
            test_avg_angular_error,
            test_avg_score,
            test_recall,
        ) = test_pose_estimation_with_orientation(
            scene_info.test_cameras,
            id_module,
            rays_ori,
            rays_dirs,
            rays_rgb,
            dinos,
            scene_name=scene_name,
            save=False,
            save_all=False
        )
    else:
        (
            test_results,
            test_avg_translation_error,
            test_avg_angular_error,
            test_avg_score,
            test_recall,
        ) = test_pose_estimation(
            scene_info.test_cameras,
            id_module,
            rays_ori,
            rays_dirs,
            rays_rgb,
            model_up,
            scene_name=scene_name,
            save=False,
            save_all=False
        )

    print("Test AVG translation error: ", test_avg_translation_error)
    print("Test AVG angular error: ", test_avg_angular_error)
    print("Test AVG score error: ", test_avg_score)
    print("Test recall: ", test_recall)

    return test_results


def cache_model_on_gpu(ckpt_path, device):
    model = load_model(ckpt_path, device)
    model.eval()
    model = model.to(device, non_blocking=True)


def explore_model(model: GaussianModel, dino_features=None):
    point, dirs, rgb, dinos = generate_all_possible_rays(
        model,
        sample_quadricell_targets=50,
        dino_features=dino_features,
    )
    return point, dirs, rgb, dinos


def parse_args():
    parser = configargparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--train_config",
        type=str,
        default="/home/mmvc/robot2/yijie/code/gs-navigate/configs/6dgs_train/default.yaml",
        help="train config file",
    )
    parser.add_argument(
        "--start_idx",
        type=int,
        default=0,
        help="start index",
    )
    parser.add_argument(
        "--end_idx",
        type=int,
        default=1,
        help="end index",
    )

    args = parser.parse_args()
    return args


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    args = parse_args()
    config_path = args.train_config
    config = yaml.safe_load(open(config_path, "r"))
    scene_folder = config["exp_path"]
    scene_names = sorted(os.listdir(scene_folder))
    scene_names = [scene_name for scene_name in scene_names if os.path.isdir(os.path.join(scene_folder, scene_name))]
    start_idx = max(0, args.start_idx)
    end_idx = min(len(scene_names), args.end_idx)

    use_wandb = config["use_wandb"]
    exp_name = config["exp_name"]
    out_json_name = config["out_path"]
    use_dino = config["use_dino"]

    global_args = {
        "sh_degree": 0,
        "white_background": False,
        "load_train": True,
    }
    
    for i in tqdm(range(start_idx, end_idx)):
        scene_name = scene_names[i]
        scene_filepath = os.path.join(scene_folder, scene_name)

        if use_dino:
            splat_filepath = os.path.join(scene_filepath, 'dinov2', "gaussians.ply")
            dino_feature_path = os.path.join(scene_filepath, 'dinov2', "features.npy")
        else:
            splat_filepath = os.path.join(scene_filepath, 'merged_coarse.ply')
            dino_feature_path = None

        id_module_path = os.path.join(scene_filepath, 'id_module')
        os.makedirs(id_module_path, exist_ok=True)
        json_save_path = os.path.join(id_module_path, out_json_name)

        scene_exp_name = f"{exp_name}_{scene_name}"
        if use_wandb:
            wandb.init(project="6dgs", name=scene_exp_name)

        results = []

        print(f"Training {scene_name}")
        scene_results = pretrain_single_scene(
            scene_exp_name,
            scene_filepath,
            splat_filepath,
            id_module_path,
            dino_feature_path,
            global_args,
            scene_name,
            use_dino=use_dino,
            starting_seed=55176280,
            device=device,
            use_wandb=use_wandb,
            train_with_orientation=config["train_with_orientation"],
            backbone_type=config["backbone_type"],
        )

        results.extend(scene_results)

        print("Saving results")
        with open(json_save_path, "w") as fh:
            json.dump(results, fh)


if __name__ == "__main__":
    torch.manual_seed(71170)
    main()
