import os
import torch
import numpy as np
from argparse import ArgumentParser
from scene import PipelineParams
from utils.image import save_img
from diffusion.clip import GraphDiffusionCLIP
from utils.openclip_encoder import OpenCLIPNetwork
from gaussiansplatting.scene import GaussianModel
from scene import render
from gaussiansplatting.scene.camera_scene import CamScene

class CLIPDiffusionExtract:
    def __init__(self,
                 colmap_dir,
                 instance_goal,
                 threshold=0.05):

        self.h = 512
        self.w = 512

        self.colmap_dir = colmap_dir
        self.logdir = os.path.join(colmap_dir, "CLIP_Log")
        os.makedirs(self.logdir, exist_ok=True)
        self.init_gaussians()
        self.threshold = threshold
        self.clip_model = OpenCLIPNetwork("cuda")

        print(f"Find goal: {instance_goal}")
        self.clip_model.set_positives([instance_goal])
        self.features /= torch.norm(self.features, dim=-1, keepdim=True) + 1e-6
        relev = self.clip_model.get_max_across(self.features)
        
        self.graph = GraphDiffusionCLIP(
            gaussian = self.gaussian,
            render_fn = self.render,
            cameras = self.colmap_cameras,
            logdir = self.logdir,
            relev = relev,
            load_dino = os.path.join(self.colmap_dir, "dinov2", "features.npy"),
            eps = 1e-6,
            num_neighbors = 160,
            num_iterations = 200,
            feature_bandwidth = 5,
            reg_bandwidth = 1
        )
        self.features = self.graph().squeeze()[:, None].repeat(1,3)

    def init_gaussians(self):
        gaussian_path = os.path.join(self.colmap_dir, "dinov2", "gaussians.ply")
        self.gaussian = GaussianModel(sh_degree=0)
        self.gaussian.load_ply(gaussian_path)
        self.gaussian.max_radii2D = torch.zeros(
            (self.gaussian.get_xyz.shape[0]), device="cuda"
        )
        self.colmap_cameras = None
        self.render_cameras = None

        scene = CamScene(self.colmap_dir, h=self.h, w=self.w)
        self.cameras_extent = scene.cameras_extent
        self.colmap_cameras = scene.cameras

        self.background_tensor = torch.tensor(
            [0, 0, 0], dtype=torch.float32, device="cuda"
        )
        self.parser = ArgumentParser(description="Training script parameters")
        self.pipe = PipelineParams(self.parser)

        feature_path = os.path.join(self.colmap_dir, "clip", "features.npy")
        self.features = torch.from_numpy(np.load(feature_path)).cuda()
        
    @torch.no_grad()
    def render(self, features, cam):
        """Render 2D feature map (D, H, W) based on 3D feature (N, D) and camera."""
        n_feat = features.shape[-1]
        counts = torch.zeros(n_feat, dtype=torch.float32, device="cuda")
        sem = None
        for j in np.arange(0, n_feat, 3):
            _j = min(j, n_feat - 3)
            _j = max(_j, 0)
            _semantic_map = render(
                cam,
                self.gaussian,
                self.pipe,
                self.background_tensor,
                override_color=features[:, _j : _j + 3],
            )["render"]
            if sem is None:
                sem = torch.zeros(
                    (n_feat, *_semantic_map.shape[1:]),
                    dtype=torch.float32,
                    device="cuda",
                )
            dj = min(3, len(sem) - _j)
            sem[_j : _j + dj] += _semantic_map[:dj]
            counts[_j : _j + dj] += 1
        sem /= counts[:, None, None]
        return sem

    def __call__(self):
        features = self.features[:, 0] / self.features.max()
        bbox = self.gaussian.prune_points_noopt(torch.where(features > self.threshold)[0], backup=True)
        self.gaussian.save_ply(os.path.join(self.logdir, "removal_reverse.ply"))
        self.gaussian.recover_points()
        return bbox
        