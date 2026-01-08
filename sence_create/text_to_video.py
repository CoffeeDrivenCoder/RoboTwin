import argparse
import json
import os
import sys
from typing import List

from sence_create.run_sence import render_scene_to_video

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from code_gen.gpt_agent import generate

ASSETS_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "objects")


def list_model_names(asset_root: str) -> List[str]:
    if not os.path.isdir(asset_root):
        return []
    names = []
    for entry in os.listdir(asset_root):
        if entry.startswith("."):
            continue
        full_path = os.path.join(asset_root, entry)
        if os.path.isdir(full_path):
            names.append(entry)
    return sorted(names)


def build_prompt(instruction: str, model_names: List[str]) -> str:
    model_list = ", ".join(model_names)
    return (
        "You convert a natural language instruction into a scene JSON.\n"
        "Return only valid JSON, no markdown.\n"
        "Schema:\n"
        "{\n"
        '  "task_name": "string",\n'
        '  "objects": [\n'
        "    {\n"
        '      "name": "string",\n'
        '      "type": "create_actor|create_box",\n'
        '      "modelname": "string (required for create_actor)",\n'
        '      "pose": [x, y, z],\n'
        '      "half_size": [x, y, z] (required for create_box),\n'
        '      "color": [r, g, b] (optional, 0-1),\n'
        '      "is_static": true|false\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Coordinates: x is left-right, y is front-back, z is up in meters.\n"
        "Table height is around z=0.74. Place objects on table with z around 0.80-0.90.\n"
        "Use only modelname values from this list:\n"
        f"{model_list}\n"
        "If positions are not specified, spread objects on the table.\n"
        f"Instruction: {instruction}\n"
    )


def extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


def default_pose(index: int) -> List[float]:
    x = -0.1 + 0.1 * (index % 3)
    y = -0.1 + 0.1 * (index // 3)
    z = 0.82
    return [x, y, z]


def normalize_scene(scene: dict, default_modelname: str, model_names: List[str]) -> dict:
    if not isinstance(scene, dict):
        raise ValueError("Scene must be a JSON object.")
    scene.setdefault("task_name", "text_scene")
    objects = scene.get("objects", [])
    if not isinstance(objects, list):
        raise ValueError("objects must be a list.")

    normalized = []
    for idx, obj in enumerate(objects):
        if not isinstance(obj, dict):
            continue
        item = dict(obj)
        item.setdefault("name", f"obj_{idx}")
        item.setdefault("type", "create_actor")
        if item["type"] not in ("create_actor", "create_box"):
            item["type"] = "create_actor"
        if "pose" not in item or not isinstance(item["pose"], list) or len(item["pose"]) != 3:
            item["pose"] = default_pose(idx)
        if item["type"] == "create_box":
            item.setdefault("half_size", [0.05, 0.05, 0.05])
            item.setdefault("color", [0.8, 0.2, 0.2])
            item.setdefault("is_static", True)
        else:
            item.setdefault("is_static", False)
            item.setdefault("modelname", default_modelname)
            if model_names and item["modelname"] not in model_names:
                item["modelname"] = default_modelname
        normalized.append(item)

    scene["objects"] = normalized
    return scene


def generate_scene_from_instruction(instruction: str, provider: str, temperature: float) -> dict:
    model_names = list_model_names(ASSETS_ROOT)
    default_modelname = model_names[0] if model_names else "001_bottle"
    prompt = build_prompt(instruction, model_names)
    message = [
        {"role": "system", "content": "You output JSON only."},
        {"role": "user", "content": prompt},
    ]
    response = generate(message, gpt=provider, temperature=temperature)
    scene = extract_json(response)
    return normalize_scene(scene, default_modelname, model_names)


def main():
    parser = argparse.ArgumentParser(description="Text -> JSON -> scene video pipeline.")
    parser.add_argument("--instruction", required=True, help="Text instruction.")
    parser.add_argument("--provider", default="deepseek", help="LLM provider (deepseek|openai).")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--json-out", default="sence_create/generated_scene.json")
    parser.add_argument("--video-out", default="scene_from_text.mp4")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--config", default="task_config/_config_template.yml")
    args = parser.parse_args()

    scene = generate_scene_from_instruction(args.instruction, args.provider, args.temperature)

    os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
    with open(args.json_out, "w") as f:
        json.dump(scene, f, indent=2)
    print(f"Scene JSON saved: {args.json_out}")

    render_scene_to_video(
        scene_data=scene,
        output_file=args.video_out,
        seconds=args.seconds,
        fps=args.fps,
        config_path=args.config,
    )
    print(f"Video saved: {args.video_out}")


if __name__ == "__main__":
    main()
