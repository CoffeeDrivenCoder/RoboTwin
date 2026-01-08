import argparse
import json
import os
from copy import deepcopy

import cv2
import numpy as np
import sapien.core as sapien
import yaml

from envs._base_task import Base_Task
from envs.utils.create_actor import create_actor, create_box
from envs._GLOBAL_CONFIGS import CONFIGS_PATH

DEFAULT_CONFIG_PATH = "task_config/_config_template.yml"
DEFAULT_SCENE = {
    "task_name": "json_scene",
    "objects": [
        {
            "name": "hammer",
            "type": "create_actor",
            "modelname": "020_hammer",
            "pose": [0.0, -0.1, 0.82],
            "is_static": False,
        },
        {
            "name": "red_box",
            "type": "create_box",
            "half_size": [0.05, 0.05, 0.05],
            "pose": [0.0, 0.2, 0.85],
            "color": [0.8, 0.1, 0.1],
            "is_static": True,
        },
    ],
}


def _load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}. Run from repo root or pass --config.")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _get_embodiment_config(robot_file: str) -> dict:
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _populate_embodiment_args(cfg: dict) -> dict:
    cfg = deepcopy(cfg)
    embodiment_type = cfg.get("embodiment", ["aloha-agilex"])
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        embodiment_types = yaml.safe_load(f)

    def get_embodiment_file(embodiment):
        robot_file = embodiment_types[embodiment]["file_path"]
        if robot_file is None:
            raise RuntimeError("Missing embodiment files.")
        return robot_file

    if len(embodiment_type) == 1:
        cfg["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        cfg["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        cfg["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        cfg["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        cfg["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        cfg["embodiment_dis"] = embodiment_type[2]
        cfg["dual_arm_embodied"] = False
    else:
        raise RuntimeError("embodiment must have 1 or 3 entries.")

    cfg["left_embodiment_config"] = _get_embodiment_config(cfg["left_robot_file"])
    cfg["right_embodiment_config"] = _get_embodiment_config(cfg["right_robot_file"])
    if len(embodiment_type) == 1:
        cfg["embodiment_name"] = str(embodiment_type[0])
    else:
        cfg["embodiment_name"] = f"{embodiment_type[0]}+{embodiment_type[1]}"
    return cfg


def _pick_camera(env: Base_Task):
    cameras = getattr(env, "cameras", None)
    if cameras is None:
        raise RuntimeError("No cameras found on env.")

    if hasattr(cameras, "static_camera_list"):
        for cam, name in zip(cameras.static_camera_list, cameras.static_camera_name):
            if name == "head_camera":
                return cam
        if cameras.static_camera_list:
            return cameras.static_camera_list[0]

    if hasattr(cameras, "get"):
        cam = cameras.get("head_camera")
        if cam is None and len(cameras) > 0:
            cam = list(cameras.values())[0]
        if cam is not None:
            return cam

    raise RuntimeError("No usable camera found.")


class JSONDrivenTask(Base_Task):
    def __init__(self, scene_config: dict, base_config: dict):
        super().__init__()
        self.scene_config = scene_config
        self.base_config = base_config

    def setup_demo(self, **kwargs):
        cfg = deepcopy(self.base_config)
        cfg.update(kwargs)
        cfg.setdefault("task_name", self.scene_config.get("task_name", "json_scene"))
        super()._init_task_env_(**cfg)

    def load_actors(self):
        objects = self.scene_config.get("objects", [])
        for obj in objects:
            pos = obj["pose"]
            pose = sapien.Pose([pos[0], pos[1], pos[2]])

            if obj["type"] == "create_actor":
                actor = create_actor(
                    scene=self,
                    pose=pose,
                    modelname=obj["modelname"],
                    is_static=obj.get("is_static", False),
                    model_id=obj.get("model_id"),
                )
                if actor is not None:
                    setattr(self, obj["name"], actor)

            elif obj["type"] == "create_box":
                actor = create_box(
                    scene=self,
                    pose=pose,
                    half_size=obj["half_size"],
                    color=obj.get("color", [1, 1, 1]),
                    is_static=obj.get("is_static", True),
                    name=obj["name"],
                )
                setattr(self, obj["name"], actor)

    def play_once(self):
        pass

    def check_success(self):
        return False


def render_scene_to_video(
    scene_data: dict,
    output_file: str,
    seconds: float = 5.0,
    fps: int = 20,
    config_path: str = DEFAULT_CONFIG_PATH,
    warmup_steps: int = 30,
):
    if seconds <= 0 or fps <= 0:
        raise ValueError("seconds and fps must be > 0")

    cfg = _load_config(config_path)
    cfg.setdefault("render_freq", 0)
    cfg.setdefault("collect_data", False)
    cfg.setdefault("data_type", {})
    cfg["data_type"].setdefault("rgb", True)
    cfg.setdefault("camera", {})
    cfg["camera"].setdefault("collect_head_camera", True)
    cfg["camera"].setdefault("collect_wrist_camera", False)
    cfg = _populate_embodiment_args(cfg)

    env = JSONDrivenTask(scene_config=scene_data, base_config=cfg)
    env.setup_demo(**cfg)

    cam = _pick_camera(env)
    total_frames = int(round(seconds * fps))
    frames = []

    for _ in range(warmup_steps):
        env.scene.step()
    for _ in range(total_frames):
        env.scene.step()
        env.scene.update_render()
        cam.take_picture()
        rgba = cam.get_picture("Color")
        rgba = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        frames.append(bgr)

    if not frames:
        raise RuntimeError("No frames captured.")

    height, width, _ = frames[0].shape
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_file, fourcc, float(fps), (width, height))
    for frame in frames:
        out.write(frame)
    out.release()


def _load_scene_from_file(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Render a JSON-driven scene to video.")
    parser.add_argument("--json", dest="json_path", default=None, help="Path to scene JSON.")
    parser.add_argument("--output", default="scene_demo.mp4", help="Output mp4 path.")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    if args.json_path:
        scene_data = _load_scene_from_file(args.json_path)
    else:
        scene_data = DEFAULT_SCENE

    render_scene_to_video(
        scene_data=scene_data,
        output_file=args.output,
        seconds=args.seconds,
        fps=args.fps,
        config_path=args.config,
    )
    print(f"Video saved: {args.output}")


if __name__ == "__main__":
    main()
