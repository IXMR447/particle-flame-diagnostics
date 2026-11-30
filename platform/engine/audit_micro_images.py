"""Decode the supplied sequence and build a labelled contact sheet for review."""
import json
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    base = Path(__file__).resolve().parents[2]
    workspace_root = base / "platform" / "workspaces"
    workspaces = [json.loads(p.read_text(encoding="utf-8")) for p in workspace_root.glob("*/workspace.json")]
    workspace = next(w for w in sorted(workspaces, key=lambda w: w["created"], reverse=True)
                     if w["name"] == "颗粒微爆图像")
    directory = Path(workspace["dataset_dir"])
    paths = sorted(directory.glob("*.bmp"), key=lambda p: int(p.stem))
    sheet = Image.new("RGB", (7 * 200, 6 * 190), "#222222")
    draw = ImageDraw.Draw(sheet)
    sizes = set()
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            image.load()
            sizes.add(image.size)
            thumb = image.convert("RGB")
            thumb.thumbnail((195, 165))
            x, y = (i % 7) * 200, (i // 7) * 190
            sheet.paste(thumb, (x, y + 23))
            draw.text((x + 4, y + 3), path.name, fill="white")
    out = base / "output" / "microexplosion"
    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / "contact_sheet.jpg")
    print(json.dumps({"frames_decoded": len(paths), "sizes": list(sizes),
                      "first": paths[0].name, "last": paths[-1].name,
                      "continuous_numbers": [int(p.stem) for p in paths] == list(range(int(paths[0].stem), int(paths[-1].stem) + 1)),
                      "contact_sheet": str(out / "contact_sheet.jpg")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
