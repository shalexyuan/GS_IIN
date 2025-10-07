import os
from diffusion.clip_diffusion import CLIPDiffusionExtract

gs_scene_folder = "/home/mmvc/robot2/yijie/datasets/lab/room"
splat_file = os.path.join(gs_scene_folder, "merged_coarse.ply")

extract_fn = CLIPDiffusionExtract(
    colmap_dir=gs_scene_folder,
    instance_goal="chair"
)
bbox = extract_fn()

