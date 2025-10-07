import argparse
import os
import numpy
import numpy as np
import random
import torch
import cv2
import math
from math import pi
import quaternion
from PIL import Image
import torchvision
from torchvision import transforms
import gym
import time
from model import Semantic_Mapping, SemanticPredMaskRCNN
from config import HabitatChallengeConfigPlugin
from omegaconf import DictConfig
from constants import *
import habitat
from habitat.config.default_structured_configs import register_hydra_plugin
from habitat_baselines.config.default import get_config
import utils.pose_utils as pu
import utils.visualization as vu
from lightglue import LightGlue, SuperPoint, DISK
from lightglue.utils import load_image, rbd, match_pair , numpy_image_to_torch
from utils.fmm_planner import FMMPlanner
import skimage
from skimage.draw import line_aa, line
import open3d as o3d
import habitat_sim

from scene import load_data, GaussianModel, render, Camera, PipelineParams
from ocs.att_seg import att_saliency_binarize, load_dinov2
from utils.graphics_utils import focal2fov
from pose_estimation.identification_module import IdentificationModuleNoUp
from pose_estimation.sampling import generate_all_possible_rays
from pose_estimation.line_intersection import (
    compute_line_intersection_impl2,
    exclude_negatives,
    make_rotation_mat,
)



class GSAgent(habitat.Agent):
    def __init__(self, task_config: DictConfig):
        self._task_config = task_config
        self.device = "cuda"
        self.seed_everything(task_config.seed)
        self.log_dir = task_config.log_dir
        self.exp_name = task_config.exp_name
        os.makedirs(self.log_dir, exist_ok=True)
        self.video_dir = os.path.join(self.log_dir, self.exp_name, "videos")
        os.makedirs(self.video_dir, exist_ok=True)
        self.log_file = os.path.join(self.log_dir, self.exp_name, "log.txt")

        # Collect data params
        self.only_collect_navigable_positions = task_config.only_collect_navigable_positions
        if self.only_collect_navigable_positions == 0:
            self.collect_distance_gap = 0.5
        else:
            self.collect_distance_gap = 0.1
        self.gs_folder = os.path.join(os.path.join(os.path.dirname(os.path.dirname(task_config['habitat']['dataset']['scenes_dir'])), 
                                      "gs_data", task_config['habitat']['dataset']['split']))
        self.collect_data = task_config.collect_data
        if self.collect_data == 1:
            os.makedirs(self.gs_folder, exist_ok=True)
            self.collected_scenes = []
            self.map_walk_size = 50
            self.theta_lst = [0, pi / 4, pi / 2, pi * 3. / 4, pi, pi * 5. / 4, pi * 3. / 2, pi * 7. / 4]
            x = np.arange(-self.map_walk_size, self.map_walk_size, self.collect_distance_gap)
            z = np.arange(-self.map_walk_size, self.map_walk_size, self.collect_distance_gap)
            self.xv, self.zv = np.meshgrid(x, z)
            self.grid_H, self.grid_W = self.zv.shape
            self.xs = []
            self.zs = []
            self.navigable_positions = []
            for grid_z in range(self.grid_H):
                for grid_x in range(self.grid_W):
                    self.xs.append(self.xv[grid_z, grid_x])
                    self.zs.append(self.zv[grid_z, grid_x])
            self.num_collect_frames = len(self.xs)
        # Collect data params

        self.res = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((task_config.frame_height, task_config.frame_width)),
        ])

        self.focal_length_x = (task_config.env_frame_width - 1) / 2.0
        self.focal_length_y = (task_config.env_frame_height - 1) / 2.0

        self.scene_name = None

        self.last_sim_location = None
        self.last_action = None
        self.found_goal = 0     # 0: not found, 1: found
        self.pred_box = []
        self.frontier_vis = None

        if self._task_config.visualize or self._task_config.print_images:
            self.rgb_vis = None
            self.vis_image = None
            self.legend = cv2.imread('./docs/legend.png')

        self.action_cnt = 0
        self.sensor_pose = None

        # TODO: 这几个有啥用
        self.goal_idx = 0
        self.goal_name = None
        self.gt_goal_idx = 0
        self.goal_object_id = 0

        self.instance_imagegoal = None
        self.been_stuck = False
        self.stuck_goal = None
        self.visited = None
        self.visited_vis = None
        self.collision_map = None
        self.goal_map_mask = None
        self.obs = None
        self.obs_tensor = None
        self.raw_obs = None
        self.found_gs_target = False

        self.curr_loc = None
        self.last_loc = None
        self.col_width = None
        self.selem = skimage.morphology.disk(3)

        self.agent_height = torch.from_numpy(np.array([task_config.camera_height])).float().to(self.device)

        self.episode_success = []
        self.episode_spl = []
        self.episode_dist = []

        # Initialize map variables:
        # Full map consists of multiple channels containing the following:
        # 1. Obstacle Map
        # 2. Exploread Area
        # 3. Current Agent Location
        # 4. Past Agent Locations
        # 5,6,7,.. : Semantic Categories
        self.nc = task_config.num_sem_categories + 4  # num channels

        # Calculating full and local map sizes
        self.map_size = task_config.map_size_cm // task_config.map_resolution
        self.full_w, self.full_h = self.map_size, self.map_size
        self.local_w, self.local_h = self.full_w // task_config.global_downscaling, self.full_h // task_config.global_downscaling

        # Initialize full and local maps
        self.full_map = torch.zeros(self.nc, self.full_h, self.full_w, device=self.device).float()
        self.local_map = torch.zeros(self.nc, self.local_h, self.local_w, device=self.device).float()

        # Initialize full and local pose
        self.full_pose = torch.zeros(3, device=self.device)
        self.local_pose = torch.zeros(3, device=self.device)
        self.init_local_pose = torch.zeros(3, device=self.device)
        self.init_global_pose = None

        # Origin of the local map
        self.origin = np.zeros(3)   

        # Lambda for the local map
        self.lmb = np.zeros(4).astype(np.int32)

        # Planner pose inputs has 7 dimensions
        # 1-3 store continuous global agent location
        # 4-7 store local map boundaries
        self.planner_pose_inputs = np.zeros(7)
        
        self.sem_map_module = Semantic_Mapping(self._task_config).to(self.device)
        self.sem_map_module.eval()

        # TODO: CPU 预测？速度会慢吧
        self.extractor = DISK(max_num_keypoints=2048).eval().to(self.device)
        self.matcher = LightGlue(features='disk').eval().to(self.device)
        self.sem_pred = SemanticPredMaskRCNN(self._task_config)

        self.global_goal = np.zeros((self.full_w, self.full_h))
        self.goal_map = np.zeros((self.local_h, self.local_w))

        self.start_time = time.time()
        self.end_time = None
        self.log_every_n_actions = 10

        # 3dgs predicted position and rotation
        self.pred_position = None
        self.pred_rotation = None
        self.gs_target_xyo = None

        # Attention saliency (target-only) resources
        self.att_seg_model = None
        self.target_attn_map = None
        self.target_mask = None
        self.target_fg_feat = None
        self.target_bg_feat = None
            self.target_q_obj = None
            self.target_q_ctx = None
                self.target_q_obj = None
                self.target_q_ctx = None

        # Attempt to load DINOv2 once for attention saliency
        try:
            device_obj = torch.device(self.device) if isinstance(self.device, str) else self.device
            self.att_seg_model = load_dinov2(device=device_obj)
        except Exception as e:
            # Model can be loaded later or skipped if offline; keep running
            self.att_seg_model = None

    def reset(self, observations, current_episode):
        name2index = {
            "chair": 0,
            "sofa": 1,
            "plant": 2,
            "bed": 3,
            "toilet": 4,
            "tv_monitor": 5,
        }

        self.scene_name = current_episode.scene_id.split("/")[-1].split(".")[0]
        self.episode_id = current_episode.episode_id

        self.action_cnt = 0

        self.last_action = None
        self.rgb_vis = None
        self.frontier_vis = None

        self.global_goal = np.zeros((self.full_w, self.full_h))
        self.goal_map = np.zeros((self.local_h, self.local_w))
        self.pred_box = []

        self.goal_idx = 0
        goal_name = current_episode.object_category
        self.goal_name = goal_name
        self.gt_goal_idx = name2index[goal_name]
        self.goal_object_id = current_episode.goal_object_id
        self.instance_imagegoal = observations["instance_imagegoal"]
        self.been_stuck = False
        self.found_gs_target = False
        self.stuck_goal = None
        self.obs = None
        self.obs_tensor = None
        self.raw_obs = None
        self.found_gs_target = 0

        self.curr_loc = [self._task_config.map_size_cm / 100.0 / 2.0,
                         self._task_config.map_size_cm / 100.0 / 2.0, 0.]
        self.last_loc = None
        self.col_width = 1

        self.visited = np.zeros((self.full_h, self.full_w))
        self.visited_vis = np.zeros((self.full_h, self.full_w))
        self.collision_map = np.zeros((self.full_h, self.full_w))
        self.goal_map_mask = np.ones((self.full_h, self.full_w))

        self.init_map_and_pose()

        self.last_sim_location = self.get_sim_location(observations['position'], observations['rotation'])
        self.sensor_pose = [0., 0., 0.]

        self.start_position = observations['position']
        self.start_rotation = observations['rotation']
        self.agent_height = self.start_position[1]
        s_dx, s_dy, s_do = self.get_sim_location(self.start_position, self.start_rotation)
        self.init_global_pose = torch.tensor([s_dx, s_dy, s_do], device=self.device)
        
        self.scene_gs_folder = os.path.join(self.gs_folder, self.scene_name)

        if self.collect_data == 0:
            self.pred_position, self.pred_rotation = self.load_gs_and_set_goal()
            self.gs_target_xyo = self.get_sim_location(self.pred_position, self.pred_rotation)
            dx, dy, do = pu.get_rel_pose_change(self.gs_target_xyo, self.init_global_pose.cpu().numpy())
            gs_origin_pose_change = torch.tensor([dx, dy, do], device=self.device)
            self.gs_target_correct_xyo = self.get_new_pose(self.init_local_pose, gs_origin_pose_change)
            
            # Suppose when processed by gaussian, the goal is found
            self.found_goal = 1

        # Collect data params
        if self.collect_data == 1:
            self.scene_gs_rgb_save_folder = os.path.join(self.scene_gs_folder, "rgb")
            self.scene_gs_depth_save_folder = os.path.join(self.scene_gs_folder, "depth")
            self.scene_gs_c2w_save_folder = os.path.join(self.scene_gs_folder, "c2w")
            self.navigable_positions_path = os.path.join(self.scene_gs_folder, "navigable_positions.npy")
            os.makedirs(self.scene_gs_rgb_save_folder, exist_ok=True)
            os.makedirs(self.scene_gs_depth_save_folder, exist_ok=True)
            os.makedirs(self.scene_gs_c2w_save_folder, exist_ok=True)
            K = np.eye(3)
            K[0, 2] = (self._task_config.env_frame_width - 1) / 2.0
            K[1, 2] = (self._task_config.env_frame_height - 1) / 2.0
            K[0, 0] = K[1, 1] = self._task_config.env_frame_width / (2 * np.tan(self._task_config.hfov / 2 * np.pi / 180))
            K_save_path = os.path.join(self.scene_gs_folder, "K.npy")
            np.save(K_save_path, K)
        # Collect data params

        if self._task_config.visualize or self._task_config.print_images:
            self.vis_image = vu.init_vis_image(self.goal_name, self.legend)
        
        self.start_time = time.time()

        # Compute target-image attention saliency once per episode
        try:
            if self.att_seg_model is not None and self.instance_imagegoal is not None:
                img_np = np.array(self.instance_imagegoal)
                if img_np.ndim == 3 and img_np.shape[-1] >= 3:
                    img_np = img_np[..., :3]
                out = att_saliency_binarize(image=img_np, model=self.att_seg_model, thresholding="otsu")
                self.target_attn_map = out["attn_map"]  # [1,1,h,w]
                self.target_mask = out["mask"]         # [1,1,h,w]
                self.target_fg_feat = out["fg_feat"]    # [C]
                self.target_bg_feat = out["bg_feat"]    # [C]
                # Orthogonalized features for object/context
                self.target_q_obj = out.get("q_obj", None)
                self.target_q_ctx = out.get("q_ctx", None)
            else:
                self.target_attn_map = None
                self.target_mask = None
                self.target_fg_feat = None
                self.target_bg_feat = None
        except Exception:
            # Keep navigation robust even if saliency fails
            self.target_attn_map = None
            self.target_mask = None
            self.target_fg_feat = None
            self.target_bg_feat = None

    def load_model(self, splat_filepath, device, sh_degrees=0):
        # Load 3DGS gaussian model
        model = GaussianModel(sh_degrees)
        model.load_ply(splat_filepath)
        model = model.to(device)

        for param in model.parameters():
            param.requires_grad = False
        return model

    def explore_model(self, model, bbox_max, bbox_min, dino_features=None):
        point, dirs, rgb, dinos = generate_all_possible_rays(
            model,
            sample_quadricell_targets=50,
            bbox_max=bbox_max,
            bbox_min=bbox_min,
            dino_features=dino_features,
        )
        return point, dirs, rgb, dinos

    def estimate_pose(self, id_module, rays_ori, rays_dirs, rays_rgb, dinos=None):
        tensor_image = torch.from_numpy(np.array(self.instance_imagegoal))
        obs_img = tensor_image.to(device=rays_ori.device, dtype=torch.float32, non_blocking=True)
        obs_img = obs_img / 255.0

        if obs_img.shape[-1] == 4:
            mask_img = obs_img[..., -1] > 0.3
            obs_img = torch.multiply(obs_img[..., :3], obs_img[..., -1:]) + (1 - obs_img[..., -1:])
        else:
            mask_img = torch.ones_like(obs_img[..., -1], dtype=torch.bool, device=rays_ori.device)

        idx, weights, pred_scores, attention_map, _, _, _, _ = id_module.test_image(
            obs_img,
            mask_img,
            rays_ori,
            rays_dirs,
            rays_rgb,
            dinos,
            q_obj=(self.target_q_obj.to(rays_ori.device) if getattr(self, "target_q_obj", None) is not None else None),
            q_ctx=(self.target_q_ctx.to(rays_ori.device) if getattr(self, "target_q_ctx", None) is not None else None),
            eta=getattr(self._task_config, "eta_ctx", 0.3),
            rays_to_output=100,
        )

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
        camera_watch_dir = torch.divide(
            camera_watch_dir, torch.linalg.norm(camera_watch_dir, dim=-1, keepdim=True)
        )
        camera_up_dir = torch.tensor([0., 1., 0.], device=rays_ori.device)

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

        return c2w_matrix, idx, weights

    def compose_camera_input(self, c2w_matrix):
        w2c = np.linalg.inv(c2w_matrix)
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]

        FovY = focal2fov(self.focal_length_y, self._task_config.env_frame_height)
        FovX = focal2fov(self.focal_length_x, self._task_config.env_frame_width)

        image = torch.from_numpy(self.instance_imagegoal).float().permute(2, 0, 1).to(self.device) / 255.0
        
        camera = Camera(R, T, FovX, FovY, image)
        return camera

    def find_target_recursive(self, gs_model, id_module, dino_features=None, bbox=None):
        number_of_match_points = 0

        parser = argparse.ArgumentParser()
        pipeline = PipelineParams(parser)
        bg_color = torch.tensor([1.0, 1.0, 1.0], device=self.device).float()
        
        imagegoal = torch.from_numpy(self.instance_imagegoal.astype(np.float32) / 255.0).permute(2, 0, 1)
        
        topk = 100
        topk_ray_oris = torch.zeros((topk, 3), device=self.device)

        if bbox is None:
            bbox_max = torch.tensor([100, 100, 100], device=self.device)
            bbox_min = torch.tensor([-100, -100, -100], device=self.device)
        else:
            bbox_max = bbox[1]
            bbox_min = bbox[0]

        P = np.array([
                [1,  0,  0, 0],
                [0, -1,  0, 0],
                [0,  0, -1, 0],
                [0,  0,  0, 1]
            ])

        number_of_tries = 0
        max_tries = 1
        while number_of_match_points < 100 and number_of_tries < max_tries:
            rays_ori, rays_dirs, rays_rgb, dinos = self.explore_model(gs_model, bbox_max, bbox_min, dino_features)
            pred_c2w_matrix_colmap, idx, weights = self.estimate_pose(id_module, rays_ori, rays_dirs, rays_rgb, dinos)
            
            topk_idx = idx[:topk]
            topk_ray_oris = rays_ori[topk_idx]
            
            bbox_max = torch.max(topk_ray_oris, dim=0)[0]  # Shape: (3,) - max x, y, z
            bbox_min = torch.min(topk_ray_oris, dim=0)[0]  # Shape: (3,) - min x, y, z
            
            # Add some padding to the bounding box to ensure we don't miss nearby points
            padding = 0.1  # 10% padding
            bbox_size = bbox_max - bbox_min
            bbox_max = bbox_max + padding * bbox_size
            bbox_min = bbox_min - padding * bbox_size

            pred_c2w_matrix_colmap = pred_c2w_matrix_colmap.cpu().numpy()
            pred_c2w_matrix_habitat = P.T @ pred_c2w_matrix_colmap @ P
            
            pred_position = pred_c2w_matrix_habitat[:3, -1]
            c2w_rotation = pred_c2w_matrix_habitat[:3, :3]
            pred_rotation = quaternion.from_rotation_matrix(c2w_rotation)

            pred_target_camera = self.compose_camera_input(pred_c2w_matrix_colmap)

            target_image = render(pred_target_camera, gs_model, pipeline, bg_color)["render"]
            target_image_np = target_image.detach().cpu().numpy().transpose(1, 2, 0)
            target_image_np = (target_image_np * 255).astype(np.uint8)

            number_of_match_points = self.get_number_of_match_points(target_image, imagegoal)
            print(f"number_of_match_points: {number_of_match_points}")
            number_of_tries += 1

        return target_image_np, pred_position, pred_rotation

    def load_gs_and_set_goal(self):        
        gs_scene_folder = os.path.join(self.gs_folder, self.scene_name)
        if self._task_config.use_dino:
            splat_file = os.path.join(gs_scene_folder, "dinov2", "gaussians.ply")
            dino_features_file = os.path.join(gs_scene_folder, "dinov2", "features.npy")
            dino_features = np.load(dino_features_file)
            dino_features = torch.from_numpy(dino_features).to(self.device)
        else:
            splat_file = os.path.join(gs_scene_folder, "merged_coarse.ply")
            dino_features_file = None
            dino_features = None
        
        # extract_fn = CLIPDiffusionExtract(
        #     colmap_dir=gs_scene_folder,
        #     instance_goal=self.goal_name
        # )        
        bbox = None
        # bbox = extract_fn()
        
        gs_model = self.load_model(splat_file, self.device)

        id_module_folder = os.path.join(self.gs_folder, self.scene_name, "id_module")
        if self._task_config.use_dino:
            id_module_name = [filename for filename in os.listdir(id_module_folder) if "dino" in filename][0]
            id_module_ckpt_path = os.path.join(id_module_folder, id_module_name)
        else:
            id_module_name = [filename for filename in os.listdir(id_module_folder) if "id_module" in filename][0]
            id_module_ckpt_path = os.path.join(id_module_folder, id_module_name)
        id_module = IdentificationModuleNoUp(backbone_type="dino", train_with_orientation=True, use_dino=self._task_config.use_dino)
        id_module = id_module.to(self.device, non_blocking=True).eval()

        ckpt_dict = torch.load(id_module_ckpt_path, map_location=self.device)
        id_module.load_state_dict(ckpt_dict["model_state_dict"])

        target_image_np, pred_position, pred_rotation = self.find_target_recursive(gs_model, id_module, dino_features, bbox)
        self.gs_pred_target_image = target_image_np

        return pred_position, pred_rotation

    def init_map_and_pose(self):

        def get_local_map_boundaries(agent_loc, local_sizes, full_sizes):
            loc_r, loc_c = agent_loc
            local_w, local_h = local_sizes
            full_w, full_h = full_sizes

            if self._task_config.global_downscaling > 1:
                gx1, gy1 = loc_r - local_w // 2, loc_c - local_h // 2
                gx2, gy2 = gx1 + local_w, gy1 + local_h

                if gx1 < 0:
                    gx1, gx2 = 0, local_w
                if gx2 > full_w:
                    gx1, gx2 = full_w - local_w, full_w
                if gy1 < 0:
                    gy1, gy2 = 0, local_h
                if gy2 > full_h:
                    gy1, gy2 = full_h - local_h, full_h
            else:
                gx1, gy1 = 0, 0
                gx2, gy2 = full_w, full_h

            return [gx1, gx2, gy1, gy2]

        self.full_map.fill_(0)
        self.full_pose.fill_(0)
        self.full_pose[:2] = self._task_config.map_size_cm / 100.0 / 2.0

        locs = self.full_pose.cpu().numpy()
        self.planner_pose_inputs[:3] = locs

        r, c = locs[1], locs[0]
        loc_r, loc_c = [int(r * 100.0 / self._task_config.map_resolution), 
                        int(c * 100.0 / self._task_config.map_resolution)]
        
        self.full_map[2:4, loc_r - 1:loc_r + 2, loc_c - 1:loc_c + 2] = 1.0
        self.lmb = get_local_map_boundaries((loc_r, loc_c), (self.local_w, self.local_h), (self.full_w, self.full_h))

        self.planner_pose_inputs[3:] = self.lmb
        self.origin = np.array([self.lmb[2] * self._task_config.map_resolution / 100.0,
                                self.lmb[0] * self._task_config.map_resolution / 100.0, 0.])
        
        self.local_map = self.full_map[:, self.lmb[0]:self.lmb[1], self.lmb[2]:self.lmb[3]]
        self.local_pose = self.full_pose - torch.from_numpy(self.origin).to(self.device).float()
        self.init_local_pose = self.local_pose.clone()
        
    def seed_everything(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def compose_planner_inputs(self):
        poses = torch.from_numpy(np.asarray(self.sensor_pose)).float().to(self.device)
        _, local_map, _, local_pose = self.sem_map_module(self.obs_tensor[None], poses[None], self.local_map[None], self.local_pose[None], self.agent_height)
        self.local_map = local_map[0]
        self.local_pose = local_pose[0]

        locs = self.local_pose.cpu().numpy()
        r, c = locs[1], locs[0]
        loc_r, loc_c = [int(r * 100.0 / self._task_config.map_resolution), 
                        int(c * 100.0 / self._task_config.map_resolution)]
        self.local_map[2:4, loc_r - 1:loc_r + 2, loc_c - 1:loc_c + 2] = 1.0
        
        if self.action_cnt > 0:
            self.planner_pose_inputs[:3] = locs + self.origin
            self.local_map[2].fill_(0.)

        self.goal_map = np.zeros((self.local_h, self.local_w))
        prev_goal = self.goal_map.copy()
        
        r, c = self.gs_target_correct_xyo[1], self.gs_target_correct_xyo[0]
        local_r, local_c = int(r * 100 / self._task_config.map_resolution), int(c * 100 / self._task_config.map_resolution)
        local_r = min(max(local_r, 0), self.local_h - 1)
        local_c = min(max(local_c, 0), self.local_w - 1)
        
        # Suppose after processed by gaussian, the global goal map is set
        if self.found_gs_target == False:    
            self.goal_map[local_r, local_c] = 1
            prev_goal[local_r, local_c] = 1
            
            gx1, gx2, gy1, gy2 = self.lmb
            self.global_goal[gy1:gy2, gx1:gx2] = self.goal_map
        else:        
            prev_goal[local_r, local_c] = 1
        
        planner_inputs = [{}]
        planner_inputs[0]['map_pred'] = self.local_map[0].cpu().numpy()
        planner_inputs[0]['exp_pred'] = self.local_map[1].cpu().numpy()
        planner_inputs[0]['pose_pred'] = self.planner_pose_inputs
        planner_inputs[0]['goal'] = self.goal_map
        planner_inputs[0]['prev_goal'] = prev_goal
        planner_inputs[0]['found_goal'] = self.found_goal
        planner_inputs[0]['sem_map'] = self.local_map[4:11].cpu().numpy()

        if self._task_config.print_images or self._task_config.visualize:
            self.local_map[10] = 1e-5
            planner_inputs[0]['sem_map_pred'] = self.local_map[4:11].argmax(0).cpu().numpy()

        return planner_inputs[0]

    def print_metrics(self, metrics):
        self.end_time = time.time()
        self.time_cost = self.end_time - self.start_time
        
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        
        if self.action_cnt % self.log_every_n_actions == 0:
            fps = self.action_cnt / self.time_cost
            print(current_time)
            print(f"\tScene: {self.scene_name}, Episode: {self.episode_id}, Action Cnt: {self.action_cnt}, Distance_to_goal: {metrics['distance_to_goal']}, success: {metrics['success']}, spl: {metrics['spl']}, fps: {fps}")

            with open(self.log_file, "a") as f:
                f.write(current_time + "\n")
                f.write(f"Scene: {self.scene_name}, Episode: {self.episode_id}, Action Cnt: {self.action_cnt}, Distance_to_goal: {metrics['distance_to_goal']}, success: {metrics['success']}, spl: {metrics['spl']}, fps: {fps}\n")

    def act(self, observations, metrics):
        self.print_metrics(metrics)

        self.get_pose_change(observations)
        self.raw_obs = observations["rgb"]
        self.obs = self._preprocess_obs(observations["rgb"], observations["depth"])
        self.obs_tensor = torch.from_numpy(self.obs).float().to(self.device)
        planner_inputs = self.compose_planner_inputs()
            
        id_lo_whwh = self.pred_box
        id_lo_whwh_speci = [id_lo_whwh[i] for i in range(len(id_lo_whwh)) if id_lo_whwh[i][0] == self.gt_goal_idx]
        if self.found_gs_target:
            planner_inputs["found_goal"] = (id_lo_whwh_speci != [])
        planner_inputs = self.instance_discriminator(planner_inputs, id_lo_whwh_speci)

        action = self._plan(planner_inputs)
        self.last_action = (action['action_args']['linear_velocity'] > 0)

        if self._task_config.visualize or self._task_config.print_images:
            self._visualize(planner_inputs)
            
        self.action_cnt += 1

        return action

    def add_navigable_position(self, position):
        self.navigable_positions.append(position)

    def add_scene_name(self):
        self.collected_scenes.append(self.scene_name)

    def save_navigable_positions(self):
        np.save(self.navigable_positions_path, self.navigable_positions)
    
    def save_a_frame(self, cnt, rgb, depth, agent_pos, agent_rot):
        if self.only_collect_navigable_positions == 0:
            rgb_save_path = os.path.join(self.scene_gs_rgb_save_folder, f'{cnt:06d}.png')
            cv2.imwrite(rgb_save_path, rgb[..., ::-1])

            depth_save_path = os.path.join(self.scene_gs_depth_save_folder, f'{cnt:06d}.npy')
            np.save(depth_save_path, depth)

            c2w_save_path = os.path.join(self.scene_gs_c2w_save_folder, f'{cnt:06d}.npy')
            c2w = np.eye(4)
            c2w[:3, 3] = agent_pos
            c2w[:3, :3] = quaternion.as_rotation_matrix(agent_rot)
            np.save(c2w_save_path, c2w)
        else:
            pass
    
    def _plan(self, planner_inputs):
        self.last_loc = self.curr_loc

        # Get Map prediction
        map_pred = np.rint(planner_inputs['map_pred'])
        goal = planner_inputs['goal']

        # Get pose prediction and global policy planning window
        start_x, start_y, start_o, gx1, gx2, gy1, gy2 = planner_inputs['pose_pred']
        gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)
        planning_window = [gx1, gx2, gy1, gy2]

        # Get curr loc
        self.curr_loc = [start_x, start_y, start_o]
        r, c = start_y, start_x
        start = [int(r * 100.0 / self._task_config.map_resolution - gx1),
                 int(c * 100.0 / self._task_config.map_resolution - gy1)]
        start = pu.threshold_poses(start, map_pred.shape)
        
        # Get last loc
        last_start_x, last_start_y = self.last_loc[0], self.last_loc[1]
        r, c = last_start_y, last_start_x
        last_start = [int(r * 100.0 / self._task_config.map_resolution - gx1),
                      int(c * 100.0 / self._task_config.map_resolution - gy1)]
        last_start = pu.threshold_poses(last_start, map_pred.shape)
        rr, cc, _ = line_aa(last_start[0], last_start[1], start[0], start[1])
        self.visited[gx1:gx2, gy1:gy2][rr, cc] += 1

        if self._task_config.visualize or self._task_config.print_images:            
            self.visited_vis[gx1:gx2, gy1:gy2] = vu.draw_line(last_start, start, self.visited_vis[gx1:gx2, gy1:gy2])

        # relieve the stuck goal
        x1, y1, t1 = self.last_loc
        x2, y2, _ = self.curr_loc
        if abs(x1 - x2) >= 0.05 or abs(y1 - y2) >= 0.05:
            self.been_stuck = False
            self.stuck_goal = None

        # Collision check
        if self.last_action == 1:
            x1, y1, t1 = self.last_loc
            x2, y2, _ = self.curr_loc
            buf = 4
            length = 2

            if abs(x1 - x2) < 0.05 and abs(y1 - y2) < 0.05:
                self.col_width += 2
                if self.col_width == 7:
                    length = 4
                    buf = 3
                    self.been_stuck = True
                self.col_width = min(self.col_width, 5)
            else:
                self.col_width = 1                

            dist = pu.get_l2_distance(x1, x2, y1, y2)
            if dist < self._task_config.collision_threshold:  # Collision
                width = self.col_width
                for i in range(length):
                    for j in range(width):
                        wx = x1 + 0.05 * ((i + buf) * np.cos(np.deg2rad(t1))
                                + (j - width // 2) * np.sin(np.deg2rad(t1)))
                        wy = y1 + 0.05 * ((i + buf) * np.sin(np.deg2rad(t1))
                                - (j - width // 2) * np.cos(np.deg2rad(t1)))
                        r, c = wy, wx
                        r, c = int(r * 100 / self._task_config.map_resolution), \
                               int(c * 100 / self._task_config.map_resolution)
                        [r, c] = pu.threshold_poses([r, c], self.collision_map.shape)
                        self.collision_map[r, c] = 1

        stg, stop = self._get_stg(map_pred, start, np.copy(goal), planning_window)
        
        # modify the code with velocity control
        # Deterministic Local Policy
        if stop and planner_inputs['found_goal'] == 1:
            gs_target_o = self.gs_target_correct_xyo[2].item()
            gs_target_angle = (gs_target_o) % 360.0
            if gs_target_angle > 180:
                gs_target_angle -= 360

            agent_angle = (start_o) % 360.0
            if agent_angle > 180:
                agent_angle -= 360
            
            relative_angle = (agent_angle - gs_target_angle) % 360.0
            if relative_angle > 180:
                relative_angle -= 360

            if relative_angle > 15.:
                ang_vel = np.array([abs(relative_angle) / 60.])
                ang_vel = np.clip(ang_vel, 0., 1.)
                action = {
                    "action": ("velocity_control", "velocity_stop"),
                    "action_args": {
                        "angular_velocity": -ang_vel,
                        "linear_velocity": np.array([-1]),
                        "camera_pitch_velocity": np.array([0]),
                        "velocity_stop": np.array([0]),
                    },
                }
                stop = False
            elif relative_angle < -15.:
                ang_vel = np.array([abs(relative_angle) / 60.])
                ang_vel = np.clip(ang_vel, 0., 1.)
                action = {
                    "action": ("velocity_control", "velocity_stop"),
                    "action_args": {
                        "angular_velocity": ang_vel,
                        "linear_velocity": np.array([-1]),
                        "camera_pitch_velocity": np.array([0]),
                        "velocity_stop": np.array([0]),
                    },
                }
                stop = False
            else:
                action = {
                    "action": ("velocity_control", "velocity_stop"),
                    "action_args": {
                        "angular_velocity": np.array([0]),
                        "linear_velocity": np.array([0]),
                        "camera_pitch_velocity": np.array([0]),
                        "velocity_stop": np.array([1]),
                    },
                }

                # First stop, meaning the gs goal is found
                # TODO: 到达目标之后就停止了
                if self.found_gs_target == False:
                    stop = False
                    self.found_gs_target = True
                    self.global_goal = None
        else:
            (stg_x, stg_y) = stg
            angle_st_goal = math.degrees(math.atan2(stg_x - start[0], stg_y - start[1]))
            angle_agent = (start_o) % 360.0
            if angle_agent > 180:
                angle_agent -= 360
            
            relative_angle = (angle_agent - angle_st_goal) % 360.0
            if relative_angle > 180:
                relative_angle -= 360

            if relative_angle > 15.:
                ang_vel = np.array([abs(relative_angle) / 60.])
                ang_vel = np.clip(ang_vel, 0., 1.)
                action = {
                    "action": ("velocity_control", "velocity_stop"),
                    "action_args": {
                        "angular_velocity": -ang_vel,
                        "linear_velocity": np.array([-1]),
                        "camera_pitch_velocity": np.array([0]),
                        "velocity_stop": np.array([0]),
                    },
                }
            elif relative_angle < -15.:
                ang_vel = np.array([abs(relative_angle) / 60.])
                ang_vel = np.clip(ang_vel, 0., 1.)
                action = {
                    "action": ("velocity_control", "velocity_stop"),
                    "action_args": {
                        "angular_velocity": ang_vel,
                        "linear_velocity": np.array([-1]),
                        "camera_pitch_velocity": np.array([0]),
                        "velocity_stop": np.array([0]),
                    },
                }
            else:
                lin_vel = np.array([pu.get_l2_distance(stg_x, start[0], stg_y, start[1]) * 5 / 35.])
                lin_vel = np.clip(lin_vel, 0., 1.)
                action = {
                    "action": ("velocity_control", "velocity_stop"),
                    "action_args": {
                        "angular_velocity": np.array([0]),
                        "linear_velocity": lin_vel,
                        "camera_pitch_velocity": np.array([0]),
                        "velocity_stop": np.array([0]),
                    },
                }

        return action

    def _get_stg(self, grid, start, goal, planning_window):
        """Get short-term goal"""

        [gx1, gx2, gy1, gy2] = planning_window

        x1, y1, = 0, 0
        x2, y2 = grid.shape

        def add_boundary(mat, value=1):
            h, w = mat.shape
            new_mat = np.zeros((h + 2, w + 2)) + value
            new_mat[1:h + 1, 1:w + 1] = mat
            return new_mat

        traversible = skimage.morphology.binary_dilation(grid[x1:x2, y1:y2], self.selem) != True
        traversible[self.visited[gx1:gx2, gy1:gy2][x1:x2, y1:y2] > 0] = 1
        traversible[self.collision_map[gx1:gx2, gy1:gy2][x1:x2, y1:y2] == 1] = 0
        
        traversible[int(start[0] - x1) - 1:int(start[0] - x1) + 2,
                    int(start[1] - y1) - 1:int(start[1] - y1) + 2] = 1

        traversible = add_boundary(traversible)
        goal = add_boundary(goal, value=0)
        visited = add_boundary(self.visited[gx1:gx2, gy1:gy2][x1:x2, y1:y2], value=0)

        planner = FMMPlanner(traversible)
        if self.global_goal is not None:
            selem = skimage.morphology.disk(10)
            goal = skimage.morphology.binary_dilation(goal, selem) != True
        elif self.stuck_goal is not None:
            selem = skimage.morphology.disk(1)
            goal = skimage.morphology.binary_dilation(goal, selem) != True
        else:
            selem = skimage.morphology.disk(3)
            goal = skimage.morphology.binary_dilation(goal, selem) != True
        goal = 1 - goal * 1.
        planner.set_multi_goal(goal)

        state = [start[0] - x1 + 1, start[1] - y1 + 1]

        if self.global_goal is not None:
            st_dis = pu.get_l2_dis_point_map(state, goal) * self._task_config.map_resolution
            fmm_dist = planner.fmm_dist * self._task_config.map_resolution 
            dis = fmm_dist[start[0]+1, start[1]+1]
            
            # Very close to the goal, or the goal is blocked
            if st_dis < 100 and dis/(st_dis + 1e-6) > 2:
                return (0, 0), True

        stg_x, stg_y, replan, stop = planner.get_short_term_goal(state)
        if replan:
            stg_x, stg_y, _, stop = planner.get_short_term_goal(state, 2)

        stg_x, stg_y = stg_x + x1 - 1, stg_y + y1 - 1

        return (stg_x, stg_y), stop

    def get_number_of_match_points(self, image1, image2):
        # image1/image2: (H, W, 3) tensor
        with torch.set_grad_enabled(False):
            image1 = image1.to(self.device)
            image2 = image2.to(self.device)

            feats0, feats1, matches01  = match_pair(self.extractor, self.matcher, image1, image2)
            matches = matches01['matches']
            b = torch.nonzero(matches[..., 0] < 2048, as_tuple=False)
            c = torch.index_select(matches[..., 0], dim=0, index=b.squeeze())
            points0 = feats0['keypoints'][c]
            return points0.shape[0]

    def local_feature_match_lightglue(self, re_key2=False):
        with torch.set_grad_enabled(False):
            ob = numpy_image_to_torch(self.raw_obs[:, :, :3]).to(self.device)
            gi = numpy_image_to_torch(self.instance_imagegoal).to(self.device)
            
            try:
                feats0, feats1, matches01  = match_pair(self.extractor, self.matcher, ob, gi)
                # indices with shape (K, 2)
                matches = matches01['matches']
                # in case that the matches collapse make a check
                b = torch.nonzero(matches[..., 0] < 2048, as_tuple=False)
                c = torch.index_select(matches[..., 0], dim=0, index=b.squeeze())
                points0 = feats0['keypoints'][c]
                if re_key2:
                    return (points0.numpy(), feats1['keypoints'][c].numpy())
                else:
                    return points0.numpy()  
            except:
                if re_key2:
                    return (np.zeros((1, 2)), np.zeros((1, 2)))
                else:
                    return np.zeros((1, 2))

    def compute_ins_goal_map(self, whwh, start, start_o):
        goal_mask = np.zeros_like(self.obs[3, :, :])
        goal_mask[whwh[1]:whwh[3], whwh[0]:whwh[2]] = 1
        semantic_mask = (self.obs[4+self.gt_goal_idx, :, :] > 0) & (goal_mask > 0)

        depth_h, depth_w = np.where(semantic_mask > 0)
        goal_dis = self.obs[3, :, :][depth_h, depth_w] / self._task_config.map_resolution

        goal_angle = -self._task_config.hfov / 2 * (depth_w - self.obs.shape[2]/2) / (self.obs.shape[2]/2)
        goal = [start[0]+goal_dis*np.sin(np.deg2rad(start_o+goal_angle)), \
                start[1]+goal_dis*np.cos(np.deg2rad(start_o+goal_angle))]
        goal_map = np.zeros((self.local_w, self.local_h))
        goal[0] = np.clip(goal[0], 0, 240-1).astype(int)
        goal[1] = np.clip(goal[1], 0, 240-1).astype(int)
        goal_map[goal[0], goal[1]] = 1
        return goal_map

    def compute_ins_dis_v1(self, depth, whwh, k=3):
        '''
        analyze the maxium depth points's pos
        make sure the object is within the range of 10m
        '''
        hist, bins = np.histogram(depth[whwh[1]:whwh[3], whwh[0]:whwh[2]].flatten(), bins=200,range=(0,2000))
        peak_indices = np.argsort(hist)[-k:]  # Get the indices of the top k peaks
        peak_values = hist[peak_indices] + hist[np.clip(peak_indices-1, 0, len(hist)-1)] + hist[np.clip(peak_indices+1, 0, len(hist)-1)]
        max_area_index = np.argmax(peak_values)  # Find the index of the peak with the largest area
        max_index = peak_indices[max_area_index]
        return bins[max_index]

    def compute_temp_goal_distance(self, grid, goal_map, start, planning_window):

        def add_boundary(mat, value=1):
            h, w = mat.shape
            new_mat = np.zeros((h + 2, w + 2)) + value
            new_mat[1:h + 1, 1:w + 1] = mat
            return new_mat

        [gx1, gx2, gy1, gy2] = planning_window
        x1, y1, = (0, 0)
        x2, y2 = grid.shape
        goal = goal_map * 1
        traversible = 1.0 - cv2.dilate(grid[x1:x2, y1:y2], self.selem)
        traversible[self.visited[gx1:gx2, gy1:gy2][x1:x2, y1:y2] > 0] = 1
        traversible[self.collision_map[gx1:gx2, gy1:gy2][x1:x2, y1:y2] == 1] = 0
        
        traversible[int(start[0] - x1) - 1:int(start[0] - x1) + 2,
                    int(start[1] - y1) - 1:int(start[1] - y1) + 2] = 1

        st_dis = pu.get_l2_dis_point_map(start, goal) * self._task_config.map_resolution  # cm

        traversible = add_boundary(traversible)
        planner = FMMPlanner(traversible)
        selem = skimage.morphology.disk(10)
        
        goal = cv2.dilate(goal, selem)
        
        goal = add_boundary(goal, value=0)
        planner.set_multi_goal(goal)
        fmm_dist = planner.fmm_dist * self._task_config.map_resolution 
        dis = fmm_dist[start[0]+1, start[1]+1]

        if dis < fmm_dist.max() and dis/st_dis < 2:
            return dis
        else:
            return None

    def instance_discriminator(self, planner_inputs, id_lo_whwh_speci):
        # Get pose prediction and global policy planning window
        start_x, start_y, start_o, gx1, gx2, gy1, gy2 = planner_inputs['pose_pred']
        map_pred = np.rint(planner_inputs['map_pred'])
        gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)
        planning_window = [gx1, gx2, gy1, gy2]

        r, c = start_y, start_x
        start = [int(r * 100.0 / self._task_config.map_resolution - gx1),
                 int(c * 100.0 / self._task_config.map_resolution - gy1)]
        start = pu.threshold_poses(start, map_pred.shape)

        goal_mask = self.obs[4+self.gt_goal_idx, :, :]

        # try:
        # now the logic here should be termed as get closer enough to check
        if self.global_goal is not None:
            planner_inputs['found_goal'] = 1
            goal_map = pu.threshold_pose_map(self.global_goal, gx1, gx2, gy1, gy2)
            planner_inputs['goal'] = goal_map
            return planner_inputs
        elif self.been_stuck:
            planner_inputs['found_goal'] = 0
            if self.stuck_goal is None:
                navigable_indices = np.argwhere(self.visited[gx1:gx2, gy1:gy2] > 0)
                goal = np.array([0, 0])
                for _ in range(100):
                    random_index = np.random.choice(len(navigable_indices))
                    goal = navigable_indices[random_index]
                    if pu.get_l2_distance(goal[0], start[0], goal[1], start[1]) > 16:
                        break

                goal = pu.threshold_poses(goal, map_pred.shape)                
                self.stuck_goal = [int(goal[0])+gx1, int(goal[1])+gy1]
            else:
                goal = np.array([self.stuck_goal[0]-gx1, self.stuck_goal[1]-gy1])
                goal = pu.threshold_poses(goal, map_pred.shape)
            planner_inputs['goal'] = np.zeros((self.local_w, self.local_h))
            planner_inputs['goal'][int(goal[0]), int(goal[1])] = 1
        elif planner_inputs['found_goal'] == 1:
            id_lo_whwh_speci = sorted(id_lo_whwh_speci, key=lambda s: (s[2][2]-s[2][0])**2+(s[2][3]-s[2][1])**2, reverse=True)
            whwh = (id_lo_whwh_speci[0][2] / 4).astype(int)
            w, h = whwh[2]-whwh[0], whwh[3]-whwh[1]
            goal_mask = np.zeros_like(goal_mask)
            goal_mask[whwh[1]:whwh[3], whwh[0]:whwh[2]] = 1.

            index = self.local_feature_match_lightglue()
            match_points = index.shape[0]
            planner_inputs['found_goal'] = 0

            goal_map = self.compute_ins_goal_map(whwh, start, start_o)
            if not np.any(goal_map>0):
                tgoal_dis = self.compute_ins_dis_v1(self.obs[3, :, :], whwh) / self._task_config.map_resolution
                rgb_center = np.array([whwh[3]+whwh[1], whwh[2]+whwh[0]])//2
                goal_angle = -self._task_config.hfov / 2 * (rgb_center[1] - self.obs.shape[2]/2) / (self.obs.shape[2]/2)
                goal = [start[0]+tgoal_dis*np.sin(np.deg2rad(start_o+goal_angle)), \
                        start[1]+tgoal_dis*np.cos(np.deg2rad(start_o+goal_angle))]
                goal = pu.threshold_poses(goal, map_pred.shape)
                rr,cc = skimage.draw.ellipse(goal[0], goal[1], 10, 10, shape=goal_map.shape)
                goal_map[rr, cc] = 1

            goal_dis = self.compute_temp_goal_distance(map_pred, goal_map, start, planning_window)

            if goal_dis is None:
                planner_inputs['goal'] = planner_inputs['prev_goal']
                selem = skimage.morphology.disk(3)
                goal_map = skimage.morphology.dilation(goal_map, selem)
                self.goal_map_mask[gx1:gx2, gy1:gy2][goal_map > 0] = 0
                print(f"Rank: {self.rank}, timestep: {self.timestep},  temp goal unavigable !")
            else:
                if match_points > 100:
                    planner_inputs['found_goal'] = 1
                    global_goal = np.zeros((self.full_w, self.full_h))
                    global_goal[gx1:gx2, gy1:gy2] = goal_map
                    self.global_goal = global_goal
                    planner_inputs['goal'] = goal_map
                else:
                    if goal_dis < 150 :
                        if match_points > 60:
                            planner_inputs['found_goal'] = 1
                            global_goal = np.zeros((self.full_w, self.full_h))
                            global_goal[gx1:gx2, gy1:gy2] = goal_map
                            self.global_goal = global_goal
                            planner_inputs['goal'] = goal_map
                        else:
                            planner_inputs['goal'] = planner_inputs['prev_goal']
                            selem = skimage.morphology.disk(1)
                            goal_map = skimage.morphology.dilation(goal_map, selem)
                            self.goal_map_mask[gx1:gx2, gy1:gy2][goal_map > 0] = 0
                    else:
                        new_goal_map = goal_map * self.goal_map_mask[gx1:gx2, gy1:gy2]
                        if np.any(new_goal_map > 0):
                            planner_inputs['goal'] = new_goal_map
                        else:
                            planner_inputs['goal'] = planner_inputs['prev_goal']
            return planner_inputs

        return planner_inputs

    def _preprocess_obs(self, rgb, depth, use_seg=True):
        # rgb: (h, w, 3) uint8
        # depth: (h, w, 1) float32

        sem_seg_pred = self._get_sem_pred(rgb, use_seg)
        depth = self._process_depth(depth, self._task_config.min_depth, self._task_config.max_depth)

        ds = self._task_config.env_frame_height // self._task_config.frame_height
        
        if ds != 1:
            rgb = np.asarray(self.res(rgb.astype(np.uint8)))
            depth = depth[ds // 2::ds, ds // 2::ds]
            sem_seg_pred = sem_seg_pred[ds // 2::ds, ds // 2::ds]

        depth = np.expand_dims(depth, axis=2)
        state = np.concatenate([rgb, depth, sem_seg_pred], axis=2).transpose(2, 0, 1)

        return state
     
    def _process_depth(self, depth, min_depth, max_depth):
        # depth: (h, w, 1) float32
        # min_depth: float
        # max_depth: float
        depth = depth[..., 0] * 1.

        depth = (depth - min_depth) / (max_depth - min_depth)

        for i in range(depth.shape[0]):
            depth[i, :][depth[i, :] == 0.] = depth[i, :].max() + 0.01

        mask2 = depth > 0.99
        depth[mask2] = 0.

        mask1 = depth == 0
        depth[mask1] = 100.0
        depth = min_depth * 100.0 + depth * max_depth * 100.0
        return depth

    def _get_sem_pred(self, rgb, use_seg=True):
        if use_seg:
            semantic_pred, self.rgb_vis, self.pred_box = self.sem_pred.get_prediction(rgb)
            semantic_pred = semantic_pred.astype(np.float32)
        else:
            # TODO: 16 is hardcoded?
            semantic_pred = np.zeros((rgb.shape[0], rgb.shape[1], 16))
            self.rgb_vis = rgb[..., ::-1]
            self.pred_box = None

        return semantic_pred

    def get_sim_location(self, position, rotation):
        x = -position[2]
        y = -position[0]
        axis = quaternion.as_euler_angles(rotation)[0]
        if (axis % (2 * np.pi)) < 0.1 or (axis % (2 * np.pi)) > 2 * np.pi - 0.1:
            o = quaternion.as_euler_angles(rotation)[1]
        else:
            o = 2 * np.pi - quaternion.as_euler_angles(rotation)[1]
        if o > np.pi:
            o -= 2 * np.pi
        return x, y, o

    def get_new_pose(self, pose, rel_pose_change):
        pose[1] += rel_pose_change[0] * torch.sin(pose[2] / 57.29577951308232) \
                 + rel_pose_change[1] * torch.cos(pose[2] / 57.29577951308232)
        pose[0] += rel_pose_change[0] * torch.cos(pose[2] / 57.29577951308232) \
                 - rel_pose_change[1] * torch.sin(pose[2] / 57.29577951308232)
        pose[2] += rel_pose_change[2] * 57.29577951308232
        pose[2] = torch.fmod(pose[2] - 180.0, 360.0) + 180.0
        pose[2] = torch.fmod(pose[2] + 180.0, 360.0) - 180.0
        return pose

    def get_pose_change(self, observations):
        """Returns dx, dy, do pose change of the agent relative to the last
        timestep."""
        curr_sim_pose = self.get_sim_location(observations['position'], observations['rotation'])
        dx, dy, do = pu.get_rel_pose_change(curr_sim_pose, self.last_sim_location)
        self.last_sim_location = curr_sim_pose
        self.sensor_pose = [dx, dy, do]

    def get_frontier_map(self, planner_inputs):
        """Function responsible for computing frontiers in the input map

        Args:
            planner_inputs (dict):
                dict with following keys:
                    'obs_map' (ndarray): (M, M) map of obstacle locations
                    'exp_map' (ndarray): (M, M) map of explored locations

        Returns:
            frontier_map (ndarray): (M, M) binary map of frontier locations
        """
        args = self.args

        obs_map = np.rint(planner_inputs["obs_map"])
        exp_map = np.rint(planner_inputs["exp_map"])

        free_map = (1 - obs_map) * exp_map
        unk_map = 1 - exp_map
        # Clean maps
        kernel = np.ones((5, 5), dtype=np.uint8)
        free_map = cv2.morphologyEx(free_map, cv2.MORPH_CLOSE, kernel)
        unk_map[free_map == 1] = 0
        unk_map_shiftup = np.pad(
            unk_map, ((0, 1), (0, 0)), mode="constant", constant_values=0
        )[1:, :]
        unk_map_shiftdown = np.pad(
            unk_map, ((1, 0), (0, 0)), mode="constant", constant_values=0
        )[:-1, :]
        unk_map_shiftleft = np.pad(
            unk_map, ((0, 0), (0, 1)), mode="constant", constant_values=0
        )[:, 1:]
        unk_map_shiftright = np.pad(
            unk_map, ((0, 0), (1, 0)), mode="constant", constant_values=0
        )[:, :-1]
        frontiers = (
            (free_map == unk_map_shiftup)
            | (free_map == unk_map_shiftdown)
            | (free_map == unk_map_shiftleft)
            | (free_map == unk_map_shiftright)
        ) & (
            free_map == 1
        )  # (H, W)
        frontiers = frontiers.astype(np.uint8)
        # Select only large-enough frontiers
        contours, _ = cv2.findContours(
            frontiers, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )

        if len(contours) > 0:
            contours = [c[:, 0].tolist() for c in contours]  # Clean format
            new_frontiers = np.zeros_like(frontiers)  
            # Only pick largest 1 frontiers
            contours = sorted(contours, key=lambda x: len(x), reverse=True)
            for contour in contours[:5]:
                contour = np.array(contour)
                # Select only the central point of the contour
                lc = len(contour)
                if lc > 0:
                    new_frontiers[contour[lc // 2, 1], contour[lc // 2, 0]] = 1
            frontiers = new_frontiers
        frontiers = frontiers > 0
        # Mask out frontiers very close to the agent
        start_x, start_y, start_o, gx1, gx2, gy1, gy2 = planner_inputs["pose_pred"]
        ## Convert current location to map coordinates
        r, c = start_y, start_x
        start = [
            int(r * 100.0 / self._task_config.map_resolution - gx1),
            int(c * 100.0 / self._task_config.map_resolution - gy1),
        ]
        start = pu.threshold_poses(start, frontiers.shape)
        ## Mask out a 100.0 x 100.0 cm region center on the agent
        ncells = int(100.0 / self._task_config.map_resolution)
        frontiers[
            (start[0] - ncells) : (start[0] + ncells + 1),
            (start[1] - ncells) : (start[1] + ncells + 1),
        ] = False
        # Handle edge case where frontier becomes zero
        if not np.any(frontiers):
            # Set a random location to True
            for _ in range(5):
                rand_y = np.random.randint(start[0] - ncells, start[0] + ncells + 1)
                rand_x = np.random.randint(start[1] - ncells, start[1] + ncells + 1)
                frontiers[rand_y, rand_x] = True

        return frontiers

    def _visualize(self, inputs):
        dump_dir = os.path.join(self.video_dir, self.scene_name, self.episode_id)
        if not os.path.exists(dump_dir):
            os.makedirs(dump_dir)

        map_pred = inputs['map_pred']
        exp_pred = inputs['exp_pred']
        start_x, start_y, start_o, gx1, gx2, gy1, gy2 = inputs['pose_pred']

        goal = inputs['goal']
        sem_map = inputs['sem_map_pred']

        gx1, gx2, gy1, gy2 = int(gx1), int(gx2), int(gy1), int(gy2)

        # add a check with collision map
        map_pred[self.collision_map[gx1:gx2, gy1:gy2] == 1] = 1

        sem_map += 5

        no_cat_mask = sem_map == 11
        map_mask = np.rint(map_pred) == 1
        exp_mask = np.rint(exp_pred) == 1
        vis_mask = self.visited_vis[gx1:gx2, gy1:gy2] == 1

        sem_map[no_cat_mask] = 0
        m1 = np.logical_and(no_cat_mask, exp_mask)
        sem_map[m1] = 2

        m2 = np.logical_and(no_cat_mask, map_mask)
        sem_map[m2] = 1

        sem_map[vis_mask] = 3

        selem = skimage.morphology.disk(4)
        goal_mat = 1 - skimage.morphology.binary_dilation(goal, selem) != True

        goal_mask = goal_mat == 1
        sem_map[goal_mask] = 4

        if self.frontier_vis is not None:
            tt_vis = cv2.cvtColor(self.frontier_vis, cv2.COLOR_RGB2GRAY)
            sem_map[tt_vis > 0] = 4

        color_pal = [int(x * 255.) for x in color_palette]
        sem_map_vis = Image.new("P", (sem_map.shape[1], sem_map.shape[0]))
        sem_map_vis.putpalette(color_pal)
        sem_map_vis.putdata(sem_map.flatten().astype(np.uint8))
        sem_map_vis = sem_map_vis.convert("RGB")
        sem_map_vis = np.flipud(sem_map_vis)

        sem_map_vis = sem_map_vis[:, :, [2, 1, 0]]
        sem_map_vis = cv2.resize(sem_map_vis, (480, 480), interpolation=cv2.INTER_NEAREST)
        tmp = cv2.resize(self.rgb_vis, (480, 480), interpolation=cv2.INTER_NEAREST)
        gs_pred = cv2.resize(self.gs_pred_target_image[..., ::-1], (480, 480), interpolation=cv2.INTER_NEAREST)

        tmp_goal = cv2.resize(self.instance_imagegoal, (480, 480), interpolation=cv2.INTER_NEAREST)
        tmp_goal = cv2.cvtColor(tmp_goal, cv2.COLOR_RGB2BGR)
        self.vis_image[50:530, 15:495] = tmp_goal
        self.vis_image[50:530, 510:990] = gs_pred
        self.vis_image[50:530, 1005:1485] = tmp
        self.vis_image[50:530, 1500:1980] = sem_map_vis
        self.vis_image[50:530, 495:510] = [255,255,255]

        pos = (
            (start_x * 100. / self._task_config.map_resolution - gy1) * 480 / map_pred.shape[0],
            (map_pred.shape[1] - start_y * 100. / self._task_config.map_resolution + gx1) * 480 / map_pred.shape[1],
            np.deg2rad(-start_o)
        )

        agent_arrow = vu.get_contour_points(pos, origin=(1500, 50))
        color = (int(color_palette[11] * 255), int(color_palette[10] * 255), int(color_palette[9] * 255))
        cv2.drawContours(self.vis_image, [agent_arrow], 0, color, -1)
        
        if self._task_config.print_images:
            fn = os.path.join(dump_dir, f"{self.action_cnt:05d}.png")
            cv2.imwrite(fn, self.vis_image)
            
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--exp_name", type=str, default="imagenav")
    parser.add_argument("--num_sem_categories", type=int, default=16, help="Number of semantic categories, 16 for HM3D")

    parser.add_argument("--map_size_cm", type=int, default=3600)
    parser.add_argument("--map_resolution", type=int, default=5)
    parser.add_argument('--global_downscaling', type=int, default=3)
    parser.add_argument('--collision_threshold', type=int, default=0.2)

    parser.add_argument("--env_frame_height", type=int, default=512)
    parser.add_argument("--env_frame_width", type=int, default=512)
    parser.add_argument("--frame_height", type=int, default=128)
    parser.add_argument("--frame_width", type=int, default=128)
    parser.add_argument("--hfov", type=int, default=90)
    parser.add_argument("--du_scale", type=int, default=1)
    parser.add_argument("--cat_pred_threshold", type=float, default=5.0)
    parser.add_argument("--exp_pred_threshold", type=float, default=1.0)
    parser.add_argument("--map_pred_threshold", type=float, default=1.0)
    parser.add_argument("--vision_range", type=int, default=100)
    parser.add_argument('--camera_height', type=float, default=0.88)

    parser.add_argument('--min_depth', type=float, default=0.00,
                        help="Minimum depth for depth sensor in meters")
    parser.add_argument('--max_depth', type=float, default=10.0,
                        help="Maximum depth for depth sensor in meters")

    parser.add_argument('-v', '--visualize', type=int, default=0,
                        help="""1: Render the observation and
                                   the predicted semantic map,
                                2: Render the observation with semantic
                                   predictions and the predicted semantic map
                                (default: 0)""")
    parser.add_argument('--print_images', type=int, default=0,
                        help='1: save visualization as images')
    parser.add_argument('--sem_pred_prob_thr', type=float, default=0.50,
                        help="Semantic prediction confidence threshold")
    parser.add_argument('--collect_data', type=int, default=0,
                        help='1: collect data')
    parser.add_argument('--only_collect_navigable_positions', type=int, default=0,
                        help='1: only collect navigable positions')
    parser.add_argument('--use_dino', type=int, default=0,
                        help='1: use DINO features')
    parser.add_argument('--eta_ctx', type=float, default=0.3,
                        help='Weight for context term in local scoring (0..1)')

    parser.add_argument(
        "overrides",
        default=None,
        nargs=argparse.REMAINDER,
        help="Modify config options from command line",
    )
    args = parser.parse_args()

    os.environ["CHALLENGE_CONFIG_FILE"] = "./configs/benchmark/nav/imagenav/imagenav_hm3d_v3_challenge.yaml"
    benchmark_config_path = os.environ["CHALLENGE_CONFIG_FILE"]

    register_hydra_plugin(HabitatChallengeConfigPlugin)

    overrides = args.overrides + [
        "habitat/task/actions=velocity_controller",
        "+seed=" + str(args.seed),
        "+log_dir=" + args.log_dir,
        "+exp_name=" + args.exp_name,
        "+num_sem_categories=" + str(args.num_sem_categories),
        "+map_size_cm=" + str(args.map_size_cm),
        "+map_resolution=" + str(args.map_resolution),
        "+global_downscaling=" + str(args.global_downscaling),
        "+env_frame_height=" + str(args.env_frame_height),
        "+env_frame_width=" + str(args.env_frame_width),
        "+frame_height=" + str(args.frame_height),
        "+frame_width=" + str(args.frame_width),
        "+hfov=" + str(args.hfov),
        "+du_scale=" + str(args.du_scale),
        "+cat_pred_threshold=" + str(args.cat_pred_threshold),
        "+exp_pred_threshold=" + str(args.exp_pred_threshold),
        "+map_pred_threshold=" + str(args.map_pred_threshold),
        "+vision_range=" + str(args.vision_range),
        "+camera_height=" + str(args.camera_height),
        "+visualize=" + str(args.visualize),
        "+print_images=" + str(args.print_images),
        "+sem_pred_prob_thr=" + str(args.sem_pred_prob_thr),
        "+min_depth=" + str(args.min_depth),
        "+max_depth=" + str(args.max_depth),
        "+collision_threshold=" + str(args.collision_threshold),
        "+collect_data=" + str(args.collect_data),
        "+only_collect_navigable_positions=" + str(args.only_collect_navigable_positions),
        "+use_dino=" + str(args.use_dino),
        "+eta_ctx=" + str(args.eta_ctx),
    ]

    config = get_config(
        benchmark_config_path,
        overrides,
    )

    agent = GSAgent(task_config=config)
    challenge = habitat.Challenge(eval_remote=False, action_space="velocity_controller")
    
    if args.collect_data:
        challenge.collect(agent)
    else:
        challenge.submit(agent)


if __name__ == "__main__":
    main()
