import os
from scene.dataset_readers import sceneLoadTypeCallbacks


def load_data(scene_path, args):
    scene_info = sceneLoadTypeCallbacks["TanksTemple"](scene_path, args["white_background"], args["load_train"])
    return scene_info
