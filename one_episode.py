import gzip
import json
import os
import numpy as np
import habitat
from tqdm import tqdm


json_folder = "/home/mmvc/robot2/yijie/datasets/hm3d/instance_imagenav_hm3d_v3/val/content"
scene_json_files = os.listdir(json_folder)
scene_json_files = [f for f in scene_json_files if f.endswith(".json.gz")]

for scene_json_file in tqdm(scene_json_files):
    with gzip.open(os.path.join(json_folder, scene_json_file), "rt") as f:
        data = json.load(f)
    data['episodes'] = data['episodes'][:1]
    with gzip.open(os.path.join(json_folder, scene_json_file), "wt") as f:
        json.dump(data, f)
