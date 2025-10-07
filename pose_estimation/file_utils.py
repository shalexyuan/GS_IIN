import os
import json
from cfg_grammar import parse_config


class dotdict(dict):
    """dot.notation access to dictionary attributes"""

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def get_checkpoint_arguments(root_dir):
    with open(os.path.join(root_dir, "cfg_args")) as filehandle:
        config_dict = parse_config(filehandle.read())
    return dotdict(config_dict)

def get_scenes_global_args(exp_dir):
    with open(os.path.join(exp_dir, "args.json"), 'r') as f:
        args = json.load(f)
    return args

def parse_exp_dir(exp_dir):
    scenes_args = {}
    scene_names = os.listdir(exp_dir)
    scene_names = [x for x in scene_names if os.path.isdir(os.path.join(exp_dir, x))]
    scene_names = sorted(scene_names)
    for scene_name in scene_names:
        scene_filepath = os.path.join(exp_dir, scene_name)
        splat_filepath = os.path.join(scene_filepath, "merged_refined.ply")

        scenes_args[scene_name] = {
            "scene_filepath": scene_filepath,
            "splat_filepath": splat_filepath,
        }
    return scenes_args
