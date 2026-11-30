"""Import supplied assets without mixing predicted masks into raw image inputs."""
import hashlib
import importlib.util
import io
import json
import shutil
import zipfile
from pathlib import Path

import workspace_api

BASE = Path(__file__).resolve().parent
LABELS_TO_GT = BASE.parent / "code" / "02_火焰分割与对应" / "yolo_seg" / "labels_to_gt.py"


def attach_evidence(archive_dir, dataset_dir):
    """Put human labels and supplied masks beside, never among, the raw frames.

    gt/<stem>_mask.png feeds the IoU/Dice card; reference/flames holds the supplier's
    predictions for the same frames so a platform run can be checked for reproduction.
    """
    spec = importlib.util.spec_from_file_location("labels_to_gt", LABELS_TO_GT)
    labels_to_gt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(labels_to_gt)
    gt = labels_to_gt.convert(archive_dir / "标注数据", dataset_dir / "gt")

    raw_stems = {p.stem for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in workspace_api.IMAGE_EXTS}
    reference_dir = dataset_dir / "reference" / "flames"
    reference_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for mask in sorted((archive_dir / "分析结果" / "火焰掩码").glob("*.png")):
        if mask.stem in raw_stems:
            shutil.copy2(mask, reference_dir / mask.name)
            copied += 1
    return {
        "gt_masks": len(gt["splits"]),
        "gt_train": sum(v == "train" for v in gt["splits"].values()),
        "gt_val": sum(v == "val" for v in gt["splits"].values()),
        "gt_skipped_empty": gt["skipped_empty"],
        "reference_masks": copied,
    }


def import_bundle(source):
    source = Path(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    archive_dir = BASE / "imports" / ("flame_" + digest[:12])
    record_path = archive_dir / "import.json"
    if record_path.exists():
        note = json.loads(record_path.read_text(encoding="utf-8"))
        workspace = workspace_api.get_workspace(BASE / "workspaces", note["workspace_id"])
        return finish(note, archive_dir, Path(workspace["dataset_dir"]), record_path)
    archive_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as bundle:
        raw = io.BytesIO()
        image_names = []
        with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as inputs:
            for entry in bundle.infolist():
                name = entry.filename.replace("\\", "/")
                target = (archive_dir / name).resolve()
                if not target.is_relative_to(archive_dir.resolve()):
                    raise ValueError("Unsafe archive path")
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                content = bundle.read(entry)
                target.write_bytes(content)
                if name.startswith("标注数据/") and target.suffix.lower() in workspace_api.IMAGE_EXTS:
                    inputs.writestr(target.name, content)
                    image_names.append(target.name)
        workspace = workspace_api.create_workspace(BASE / "workspaces", BASE.parent / "data", raw.getvalue(),
                                                  "新数据·火焰标注抽样（非连续验证）")["workspace"]
    weight = archive_dir / "训练模型" / "flame_seg_new_best.pt"
    destination = BASE / "models" / weight.name
    if destination.exists() and hashlib.sha256(destination.read_bytes()).digest() != hashlib.sha256(weight.read_bytes()).digest():
        raise ValueError("A different model with the same filename already exists")
    shutil.copy2(weight, destination)
    note = {
        "source": source.name, "sha256": digest, "workspace_id": workspace["id"],
        "weights_flame": str(destination), "raw_frames": len(image_names),
        "provided_masks": len(list((archive_dir / "分析结果" / "火焰掩码").glob("*.png"))),
        "sequence_kind": "annotated_sparse_subset", "training_overlap": True,
        "full_sequence_available": False, "capture_fps_reported": 25000,
        "capture_fps_confirmed": False,
        "warning": "仅31张标注原图；298张是已有预测掩码，不能替代完整原始序列。标注图参与过训练，不是独立精度测试集。",
    }
    return finish(note, archive_dir, Path(workspace["dataset_dir"]), record_path)


def finish(note, archive_dir, dataset_dir, record_path):
    note["evidence"] = attach_evidence(archive_dir, dataset_dir)
    text = json.dumps(note, ensure_ascii=False, indent=2)
    (dataset_dir / "sequence_metadata.json").write_text(text, encoding="utf-8")
    record_path.write_text(text, encoding="utf-8")
    return note


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle")
    print(json.dumps(import_bundle(parser.parse_args().bundle), ensure_ascii=False, indent=2))
