import json
import os
import platform
from dataclasses import asdict
from datetime import datetime


def save_run_metadata(run_dir, project, segmentation, flame, cli_args=None, image_count=None):
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "image_count": image_count,
        "cli_args": cli_args or {},
        "project": asdict(project),
        "segmentation": asdict(segmentation),
        "flame": asdict(flame) if flame is not None else None,
    }

    config_path = os.path.join(run_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    info_path = os.path.join(run_dir, "run_info.txt")
    with open(info_path, "w", encoding="utf-8") as handle:
        handle.write(f"created_at: {metadata['created_at']}\n")
        handle.write(f"image_count: {image_count}\n")
        handle.write(f"sam_checkpoint: {project.sam_checkpoint}\n")
        handle.write(f"sam_model_type: {project.sam_model_type}\n")
        handle.write(f"device: {project.device}\n")
        handle.write("\n[segmentation]\n")
        for key, value in asdict(segmentation).items():
            handle.write(f"{key}: {value}\n")
        if flame is not None:
            handle.write("\n[flame]\n")
            for key, value in asdict(flame).items():
                handle.write(f"{key}: {value}\n")

    return config_path, info_path
