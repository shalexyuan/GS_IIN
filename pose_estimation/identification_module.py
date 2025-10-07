from typing import Optional
from pose_estimation.backbone import BackboneWrapper
from pose_estimation.camera_direction_network import CameraDirectionPredictor
from pose_estimation.ray_preprocessor import RayPreprocessor
from pose_estimation.our_multihead_attention import MultiHeadAttention
import torch
from pose_estimation.cam_augmentations import OutputAugmentationTypes, NormalizationReverser, ReversePosEncAugmentation


class IdentificationModuleDep(torch.nn.Module):
    def __init__(self, 
                 backbone_type: str = "dino", 
                 camera_up_output_augmentation: OutputAugmentationTypes = OutputAugmentationTypes.NONE, 
                 target_rays_dirs: Optional[torch.Tensor] = None, 
                 augmentation_channels: int = 10,
                 train_with_orientation: bool = False):
        super().__init__()

        self.train_with_orientation = train_with_orientation
        self.backbone_wrapper = BackboneWrapper(backbone_type=backbone_type)

        self.ray_preprocessor = RayPreprocessor(
            featureC=512, fea_output=self.backbone_wrapper.img_num_features
        )
        ray_fea_size = self.backbone_wrapper.img_num_features
        img_fea_size = self.backbone_wrapper.img_num_features + 14

        cam_up_mlp_output_size = 3
        if camera_up_output_augmentation == OutputAugmentationTypes.NORMAL:
            self.camera_up_out_augmentation = NormalizationReverser(target_rays_dirs)
        elif camera_up_output_augmentation == OutputAugmentationTypes.REVERSE_POS_ENC:
            self.camera_up_out_augmentation = ReversePosEncAugmentation(
                augmentation_channels=augmentation_channels
            )
            cam_up_mlp_output_size = (
                cam_up_mlp_output_size + augmentation_channels * cam_up_mlp_output_size
            )
        else:
            self.camera_up_out_augmentation = None
        
        self.camera_direction_prediction_network = CameraDirectionPredictor(
            self.backbone_wrapper.img_num_features,
            self.backbone_wrapper.backbone_wh,
            fea_output=cam_up_mlp_output_size,
        )

        self.attention = MultiHeadAttention(
            ray_fea_size, img_fea_size, self.backbone_wrapper.img_num_features, 1
        )

        if self.train_with_orientation:
            self.attention_orientation = MultiHeadAttention(
                ray_fea_size, img_fea_size, self.backbone_wrapper.img_num_features, 1
            )

    def compute_features(
        self,
        img: torch.Tensor,
        rays_ori: torch.Tensor,
        rays_dir: torch.Tensor,
        rays_rgb: torch.Tensor,
        rays_to_test: int = -1,
    ):
        features_img_w_pe_flat, _, _ = self.backbone_wrapper(img)

        # features_img_w_pe_flat.register_hook(
        #     lambda grad: print("features_img:", grad.max(), grad.min())
        # )

        #

        # ray random selection
        used_ray_ids = torch.randperm(
            rays_ori.shape[0], device=img.device, dtype=torch.long
        )
        if rays_to_test != -1:
            used_ray_ids = used_ray_ids[:rays_to_test]
        # ray processing
        features_rays = self.ray_preprocessor(
            rays_ori[used_ray_ids], rays_dir[used_ray_ids], rays_rgb[used_ray_ids]
        )

        return features_img_w_pe_flat, features_rays, used_ray_ids

    def run_attention(self, img, mask, rays_ori, rays_dir, rays_rgb):
        features_img_w_pe_flat, features_img_flat, features_img = self.backbone_wrapper(img, mask)
        features_rays = self.ray_preprocessor(rays_ori, rays_dir, rays_rgb)
        attention_map = self.attention(features_img_w_pe_flat, features_rays, mask=None)
        score = torch.sum(attention_map, dim=0)
        

        if self.train_with_orientation:
            attention_orientation_map = self.attention_orientation(features_img_w_pe_flat, features_rays, mask=None)
            score_orientation = torch.sum(attention_orientation_map, dim=0)

        new_cam_up_dir = self.camera_direction_prediction_network(
            features_img
        )
        if self.camera_up_out_augmentation is not None:
            camera_up_dir = torch.nn.functional.normalize(self.camera_up_out_augmentation(new_cam_up_dir), dim=-1)
        else:
            camera_up_dir = torch.nn.functional.normalize(new_cam_up_dir, dim=-1)

        if self.train_with_orientation:
            return score, attention_map, features_img_flat, camera_up_dir, score_orientation, attention_orientation_map
        else:
            return score, attention_map, features_img_flat, camera_up_dir

    def forward(
        self,
        img: torch.Tensor,
        mask: torch.Tensor,
        rays_ori: torch.Tensor,
        rays_dir: torch.Tensor,
        rays_rgb: torch.Tensor,
        rays_to_test: int = -1,
    ):
        used_ray_ids = torch.randperm(
            rays_ori.shape[0], device=img.device, dtype=torch.long
        )
        if rays_to_test != -1:
            used_ray_ids = used_ray_ids[:rays_to_test]

        if self.train_with_orientation:
            scores, attention_map, features_img_w_pe_flat, camera_up_dir, score_orientation, attention_orientation_map = self.run_attention(
                img,
                mask,
                rays_ori[used_ray_ids],
                rays_dir[used_ray_ids],
                rays_rgb[used_ray_ids]
            )
            return scores, attention_map, features_img_w_pe_flat, camera_up_dir, used_ray_ids, score_orientation, attention_orientation_map
        else:
            scores, attention_map, features_img_w_pe_flat, camera_up_dir = self.run_attention(
                img,
                mask,
                rays_ori[used_ray_ids],
                rays_dir[used_ray_ids],
                rays_rgb[used_ray_ids]
            )
            return scores, attention_map, features_img_w_pe_flat, camera_up_dir, used_ray_ids

    @torch.no_grad()
    def test_image(
        self,
        img: torch.Tensor,
        mask: torch.Tensor,
        rays_ori: torch.Tensor,
        rays_dir: torch.Tensor,
        rays_rgb: torch.Tensor,
        rays_to_output: int = 100,
    ):
        if self.train_with_orientation:
            scores, attention_map, _, camera_up_dir, scores_orientation, attention_orientation_map = self.run_attention(
                img, mask, rays_ori, rays_dir, rays_rgb
            )
            chunk_topk = torch.topk(scores, k=rays_to_output)
            chunk_topk_orientation = torch.topk(scores_orientation, k=rays_to_output)

            return chunk_topk.indices, chunk_topk.values, scores, camera_up_dir, attention_map, chunk_topk_orientation.indices, chunk_topk_orientation.values, scores_orientation, attention_orientation_map
        else:
            scores, attention_map, _, camera_up_dir = self.run_attention(
                img, mask, rays_ori, rays_dir, rays_rgb
            )

            chunk_topk = torch.topk(scores, k=rays_to_output)

            return chunk_topk.indices, chunk_topk.values, scores, camera_up_dir, attention_map


class IdentificationModuleNoUp(torch.nn.Module):
    def __init__(self, 
                 backbone_type: str = "dino", 
                 camera_up_output_augmentation: OutputAugmentationTypes = OutputAugmentationTypes.NONE, 
                 target_rays_dirs: Optional[torch.Tensor] = None, 
                 augmentation_channels: int = 10,
                 train_with_orientation: bool = False,
                 use_dino: bool = False):
        super().__init__()

        self.train_with_orientation = train_with_orientation
        self.backbone_wrapper = BackboneWrapper(backbone_type=backbone_type)

        self.ray_preprocessor = RayPreprocessor(
            featureC=512, fea_output=self.backbone_wrapper.img_num_features, use_dino=use_dino
        )
        ray_fea_size = self.backbone_wrapper.img_num_features
        img_fea_size = self.backbone_wrapper.img_num_features + 14

        self.attention = MultiHeadAttention(
            ray_fea_size, img_fea_size, self.backbone_wrapper.img_num_features, 1
        )

        if self.train_with_orientation:
            self.attention_orientation = MultiHeadAttention(
                ray_fea_size, img_fea_size, self.backbone_wrapper.img_num_features, 1
            )

    def run_attention(self, img, mask, rays_ori, rays_dir, rays_rgb, dinos=None, q_obj: torch.Tensor = None, q_ctx: torch.Tensor = None, eta: float = 0.0):
        features_img_w_pe_flat, features_img_flat, features_img = self.backbone_wrapper(img, mask)
        features_rays = self.ray_preprocessor(rays_ori, rays_dir, rays_rgb, dinos)
        attention_map = self.attention(features_img_w_pe_flat, features_rays, mask=None)
        score = torch.sum(attention_map, dim=0)
        # Blend with object/context similarity if provided
        try:
            if q_obj is not None and q_ctx is not None and eta is not None and eta > 0:
                z = torch.nn.functional.normalize(features_rays, dim=-1)
                q_obj_n = torch.nn.functional.normalize(q_obj.to(z.device), dim=-1)
                q_ctx_n = torch.nn.functional.normalize(q_ctx.to(z.device), dim=-1)
                s_obj = torch.matmul(z, q_obj_n)
                s_ctx = torch.matmul(z, q_ctx_n)
                s_ctx01 = (s_ctx - s_ctx.min()) / (s_ctx.max() - s_ctx.min() + 1e-6)
                score = (1.0 - eta) * s_obj + eta * s_ctx01
        except Exception:
            pass
        
        
        if self.train_with_orientation:
            attention_orientation_map = self.attention_orientation(features_img_w_pe_flat, features_rays, mask=None)
            score_orientation = torch.sum(attention_orientation_map, dim=0)

        if self.train_with_orientation:
            return score, attention_map, features_img_flat, score_orientation, attention_orientation_map
        else:
            return score, attention_map, features_img_flat

    def forward(
        self,
        img: torch.Tensor,
        mask: torch.Tensor,
        rays_ori: torch.Tensor,
        rays_dir: torch.Tensor,
        rays_rgb: torch.Tensor,
        dinos: torch.Tensor,
        q_obj: torch.Tensor = None,
        q_ctx: torch.Tensor = None,
        eta: float = 0.0,
        rays_to_test: int = -1,
    ):
        used_ray_ids = torch.randperm(
            rays_ori.shape[0], device=img.device, dtype=torch.long
        )
        if rays_to_test != -1:
            used_ray_ids = used_ray_ids[:rays_to_test]

        if self.train_with_orientation:
            scores, attention_map, features_img_w_pe_flat, score_orientation, attention_orientation_map = self.run_attention(
                img,
                mask,
                rays_ori[used_ray_ids],
                rays_dir[used_ray_ids],
                rays_rgb[used_ray_ids]
            )
            return scores, attention_map, features_img_w_pe_flat, used_ray_ids, score_orientation, attention_orientation_map
        else:
            scores, attention_map, features_img_w_pe_flat = self.run_attention(
                img,
                mask,
                rays_ori[used_ray_ids],
                rays_dir[used_ray_ids],
                rays_rgb[used_ray_ids]
            )
            return scores, attention_map, features_img_w_pe_flat, used_ray_ids

    @torch.no_grad()
    def test_image(
        self,
        img: torch.Tensor,
        mask: torch.Tensor,
        rays_ori: torch.Tensor,
        rays_dir: torch.Tensor,
        rays_rgb: torch.Tensor,
        dinos: torch.Tensor,
        q_obj: torch.Tensor = None,
        q_ctx: torch.Tensor = None,
        eta: float = 0.0,
        rays_to_output: int = 100,
    ):
        if self.train_with_orientation:
            scores, attention_map, _, scores_orientation, attention_orientation_map = self.run_attention(
                img, mask, rays_ori, rays_dir, rays_rgb, dinos,
                q_obj=q_obj, q_ctx=q_ctx, eta=eta
            )
            chunk_topk = torch.topk(scores, k=rays_to_output)
            chunk_topk_orientation = torch.topk(scores_orientation, k=rays_to_output)

            return chunk_topk.indices, chunk_topk.values, scores, attention_map, chunk_topk_orientation.indices, chunk_topk_orientation.values, scores_orientation, attention_orientation_map
        else:
            scores, attention_map, _ = self.run_attention(
                img, mask, rays_ori, rays_dir, rays_rgb, dinos,
                q_obj=q_obj, q_ctx=q_ctx, eta=eta
            )

            chunk_topk = torch.topk(scores, k=rays_to_output)

            return chunk_topk.indices, chunk_topk.values, scores, attention_map