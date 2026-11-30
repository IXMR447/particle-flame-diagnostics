"""Initialize portable demo workspaces, then start the local platform."""
import json
from pathlib import Path

import server


def prepare_examples():
    for workspace_id, title, dataset in (
        ("demo_particle", "颗粒微爆示例（42帧）", "颗粒微爆示例"),
        ("demo_flame", "火焰标注抽样（31帧，非连续验证）", "火焰抽样示例"),
    ):
        source = server.DATA_ROOT / dataset
        if not source.is_dir():
            continue
        folder = server.WORKSPACES / workspace_id
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder / "workspace.json"
        record = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {
            "id": workspace_id, "name": title, "created": 0, "dataset": dataset,
        }
        record.update(dataset_dir=str(source.resolve()), frames=len(server.list_images_sorted(source)))
        for stage in ("stage1", "stage2", "stage3"):
            (folder / stage).mkdir(exist_ok=True)
        manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare_examples()
    server.main()
