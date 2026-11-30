# -*- coding: utf-8 -*-
"""颗粒-火焰耦合诊断平台 · 服务端骨架。

只用 Python 标准库，不依赖 FastAPI/Flask，任何 3.8+ 解释器都能直接启动：

    python server.py

职责：
  * 托管 web/ 下的前端（无构建步骤）
  * 暴露参数契约 schema.py
  * 管理诊断任务：创建 run 目录、拉起 engine/run_job.py 子进程、流式收集日志
  * 提供产物浏览与文件下载（支持视频 Range 拖动）
"""

import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

import schema
import workspace_api

BASE = Path(__file__).resolve().parent
WEB = BASE / "web"
RUNS = BASE / "runs"
MODELS = BASE / "models"
PRESETS_DIR = BASE / "presets"
WORKSPACES = BASE / "workspaces"
CONFIG_PATH = BASE / "config.json"
IMAGE_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def load_config():
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {}


CONFIG = load_config()
def resolve_path(value, base=BASE):
    """配置里的相对路径一律按平台目录解析，这样整套文件夹挪到别人电脑上也能用。"""
    if not value:
        return None
    raw = Path(value).expanduser()
    return raw if raw.is_absolute() else (base / raw).resolve()


CODE_ROOT = resolve_path(CONFIG.get("code_root")) or Path("")
DATA_ROOT = resolve_path(CONFIG.get("data_root")) or Path("")
PYTHON_EXE = str(resolve_path(CONFIG.get("python_exe"))) if CONFIG.get("python_exe") else sys.executable
if not Path(PYTHON_EXE).is_file():
    PYTHON_EXE = sys.executable
HOST = CONFIG.get("host", "127.0.0.1")
PORT = int(CONFIG.get("port", 8765))

for directory in (RUNS, MODELS, PRESETS_DIR, WORKSPACES):
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- 工具


def has_images(path: Path) -> bool:
    try:
        return any(p.suffix.lower() in IMAGE_EXTS for p in path.iterdir() if p.is_file())
    except OSError:
        return False


def list_images_sorted(path: Path):
    return sorted((p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=lambda p: p.name)


def list_datasets():
    datasets = []
    if DATA_ROOT.is_dir():
        for child in sorted(DATA_ROOT.iterdir()):
            if child.is_dir() and has_images(child):
                images = list_images_sorted(child)
                datasets.append({
                    "name": child.name,
                    "path": str(child),
                    "frames": len(images),
                    "has_thumb": bool(images),
                })
    return datasets


def list_models():
    found = {"yolo": [], "sam": [], "flame": []}
    search = [MODELS]
    if CODE_ROOT.is_dir():
        search += [CODE_ROOT / "01_颗粒检测与追踪" / "weights", CODE_ROOT / "02_火焰分割与对应" / "weights"]
    seen = set()
    for folder in search:
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in (".pt", ".pth", ".onnx"):
                continue
            key = path.name
            if key in seen:
                continue
            seen.add(key)
            kind = "sam" if "sam" in path.name.lower() else "flame" if "flame" in path.name.lower() else "yolo"
            found[kind].append({
                "name": path.name,
                "path": str(path),
                "size_mb": round(path.stat().st_size / 1048576, 1),
                "source": str(folder),
            })
    return found


def safe_child(root: Path, rel: str) -> Path:
    """把 URL 里的相对路径限制在 root 之内，防止 ../ 穿越。"""
    target = (root / rel).resolve()
    root_resolved = root.resolve()
    if root_resolved != target and root_resolved not in target.parents:
        raise PermissionError("path escapes root")
    return target


ENV_CACHE = {"at": 0.0, "data": None}
ENV_PROBE = r"""
import json, sys
info = {"python": sys.version.split()[0], "executable": sys.executable, "packages": {}}
for name in ("torch", "ultralytics", "cv2", "numpy", "pandas", "matplotlib", "openpyxl", "yaml"):
    try:
        module = __import__(name)
        info["packages"][name] = getattr(module, "__version__", "ok")
    except Exception:
        info["packages"][name] = None
print("@@ENV" + json.dumps(info))
"""


def probe_env(force=False):
    if not force and ENV_CACHE["data"] and time.time() - ENV_CACHE["at"] < 60:
        return ENV_CACHE["data"]
    data = {"python": None, "executable": PYTHON_EXE, "packages": {}, "error": None, "code_root_ok": CODE_ROOT.is_dir()}
    try:
        proc = subprocess.run(
            [PYTHON_EXE, "-c", ENV_PROBE],
            cwd=str(BASE), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        )
        payload = None
        for line in (proc.stdout or "").splitlines():
            if line.startswith("@@ENV"):
                payload = json.loads(line[5:])
        if payload:
            data = {**data, **payload}
        else:
            data["error"] = (proc.stderr or proc.stdout or "环境探测无输出").strip()[-800:]
    except Exception as exc:  # noqa: BLE001
        data["error"] = f"{type(exc).__name__}: {exc}"
    ENV_CACHE.update(at=time.time(), data=data)
    return data


# --------------------------------------------------------------------------- 任务


class Job:
    def __init__(self, dataset, stages, params, name="", workspace_id=""):
        self.id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        self.dataset = dataset
        self.stages = stages
        self.params = params
        self.name = name or f"{dataset}"
        self.workspace_id = workspace_id
        self.dir = RUNS / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.status = "queued"
        self.stage_current = None
        self.stage_index = 0
        self.stage_total = len(stages)
        self.stage_line = ""
        self.log = []
        self.offset = 0
        self.created = time.time()
        self.started = None
        self.ended = None
        self.error = ""
        self.proc = None
        self.summary = {}
        self.eval_cache = None
        self.lock = threading.Lock()

    def append(self, text):
        with self.lock:
            self.log.append(text)
            self.offset += len(text)
        with open(self.dir / "log.txt", "a", encoding="utf-8", errors="replace") as handle:
            handle.write(text)

    def snapshot(self):
        return {
            "id": self.id,
            "name": self.name,
            "dataset": self.dataset,
            "workspace_id": self.workspace_id,
            "stages": self.stages,
            "status": self.status,
            "stage_current": self.stage_current,
            "stage_index": self.stage_index,
            "stage_total": self.stage_total,
            "stage_line": self.stage_line,
            "created": self.created,
            "started": self.started,
            "ended": self.ended,
            "error": self.error,
            "params": self.params,
            "summary": self.summary,
        }


JOBS = {}
JOBS_LOCK = threading.Lock()


def write_workspace_stage_records(job):
    if not job.workspace_id:
        return
    workspace_dir = safe_child(WORKSPACES, job.workspace_id)
    for stage in job.stages:
        stage_dir = workspace_dir / f"stage{stage}"
        stage_dir.mkdir(exist_ok=True)
        record = {
            "workspace_id": job.workspace_id,
            "job_id": job.id,
            "stage": stage,
            "status": job.status,
            "input_dataset": job.dataset,
            "output_dir": str(job.dir / f"stage{stage}"),
            "created": job.created,
            "started": job.started,
            "ended": job.ended,
        }
        (stage_dir / f"{job.id}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def load_existing_jobs():
    """启动时从 runs/<id>/job.json 恢复历史任务，避免重启后任务列表清空。"""
    if not RUNS.is_dir():
        return
    for job_dir in sorted(RUNS.iterdir()):
        manifest = job_dir / "job.json"
        if not job_dir.is_dir() or not manifest.is_file():
            continue
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        job = Job(data.get("dataset") or job_dir.name, data.get("stages") or [], data.get("params") or {},
                  workspace_id=data.get("workspace_id") or "")
        # Job.__init__ 会顺手建一个以新 id 命名的空目录，恢复历史时把它清掉
        if job.dir != job_dir and job.dir.is_dir() and not any(job.dir.iterdir()):
            job.dir.rmdir()
        job.id = data.get("id") or job_dir.name
        job.dir = job_dir
        job.name = data.get("name") or job.dataset
        job.status = data.get("status") or "done"
        if job.status == "running":
            job.status = "failed"          # 上次进程已随服务退出，不能假装还在跑
            job.error = "服务重启时任务仍在运行，已标记为中断"
        job.stage_current = None
        job.created = float(data.get("created") or time.time())
        job.started = data.get("started")
        job.ended = data.get("ended")
        job.error = data.get("error") or job.error
        job.summary = data.get("summary") or {}
        log_file = job_dir / "log.txt"
        if log_file.is_file():
            try:
                text = log_file.read_text(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                text = ""
            job.log = [text]
            job.offset = len(text)
        JOBS[job.id] = job


def stream_process(job, cmd):
    env = dict(os.environ)
    env.update({
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "KMP_DUPLICATE_LIB_OK": "TRUE",
    })
    job.status = "running"
    job.started = time.time()
    job.append(f"$ {' '.join(cmd)}\n\n")
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(BASE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        )
        job.proc = proc
        for line in proc.stdout:
            if job.status == "cancelled":
                break
            if line.startswith("@@STAGE"):
                parts = line.split()
                job.stage_current = parts[1] if len(parts) > 1 else None
                job.stage_line = ""
                if job.stage_current in job.stages:
                    job.stage_index = job.stages.index(job.stage_current)
                stage_title = schema.STAGES.get(job.stage_current, {}).get("title", "未知执行阶段")
                job.append(f"\n===== {stage_title} =====\n")
                continue
            if line.startswith("@@PROGRESS"):
                parts = line.split()
                if len(parts) >= 3:
                    job.stage_line = f"{parts[1]}/{parts[2]}"
                continue
            if line.startswith("@@SUMMARY"):
                try:
                    rest = line[len("@@SUMMARY"):].strip()
                    stage_id, _, payload_text = rest.partition(" ")
                    job.summary[stage_id] = json.loads(payload_text)
                except Exception:  # noqa: BLE001
                    pass
                continue
            if line.startswith("@@DONE"):
                continue
            # 模块二自带 "[12/40] 帧名" 逐帧输出，顺手转成进度
            match = re.match(r"\s*\[\s*(\d+)\s*/\s*(\d+)\s*\]", line)
            if match:
                job.stage_line = f"{match.group(1)}/{match.group(2)}"
            job.append(line)
        proc.wait()
        if job.status == "cancelled":
            job.append("\n[已取消]\n")
        elif proc.returncode == 0:
            job.status = "done"
        else:
            job.status = "failed"
            job.error = f"退出码 {proc.returncode}"
    except Exception as exc:  # noqa: BLE001
        job.status = "failed"
        job.error = f"{type(exc).__name__}: {exc}"
        job.append(f"\n[启动失败] {job.error}\n")
    finally:
        job.ended = time.time()
        job.proc = None
        (job.dir / "job.json").write_text(
            json.dumps(job.snapshot(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_workspace_stage_records(job)


def run_evaluate(job, force=False):
    """跑一次只读评估（审计+轨迹质量+火焰稳定性+可选 IoU/Dice），结果按 job 短缓存。"""
    if not force and job.eval_cache and time.time() - job.eval_cache["at"] < 10:
        return job.eval_cache["data"]

    cfg_path = job.dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    dataset_dir = cfg.get("dataset_dir", "")
    use_gt_as_input = bool((cfg.get("params") or {}).get("use_gt_as_input"))

    cmd = [PYTHON_EXE, str(BASE / "engine" / "evaluate.py"),
           "--job", str(job.dir), "--dataset", dataset_dir]
    if use_gt_as_input:
        cmd.append("--use-gt-as-input")

    data = {"ok": False, "error": "评估脚本无输出"}
    try:
        proc = subprocess.run(
            cmd, cwd=str(BASE), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120,
        )
        for line in (proc.stdout or "").splitlines():
            if line.startswith("@@EVAL"):
                data = json.loads(line[len("@@EVAL"):].strip())
        if not data.get("ok"):
            stderr = (proc.stderr or "").strip()
            if stderr:
                data.setdefault("error", stderr[-500:])
    except Exception as exc:  # noqa: BLE001
        data = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    job.eval_cache = {"at": time.time(), "data": data}
    return data


def normalize_stages(values):
    selected = {str(value) for value in values}
    if not selected or selected - {"1", "2"}:
        raise ValueError("请选择颗粒追踪或颗粒追踪后火焰分割；粒火耦合尚未验证")
    return ["1", "2"] if "2" in selected else ["1"]


def start_job(payload):
    workspace_id = str(payload.get("workspace_id") or "")
    dataset = str(payload.get("dataset") or "")
    stages = normalize_stages(payload.get("stages") or ["1"])
    params = schema.coerce(payload.get("params") or {})

    if workspace_id:
        workspace = workspace_api.get_workspace(WORKSPACES, workspace_id)
        dataset_path = Path(workspace["dataset_dir"])
        dataset = workspace["dataset"]
    else:
        raise ValueError("请先选择实验工作空间")
    if not dataset_path.is_dir():
        raise ValueError(f"工作空间输入不存在：{dataset}")
    sequence_file = dataset_path / "sequence_metadata.json"
    sequence_info = json.loads(sequence_file.read_text(encoding="utf-8")) if sequence_file.is_file() else {}
    if sequence_info.get("sequence_kind") == "annotated_sparse_subset":
        params["micro_enabled"] = False

    if "1" in stages and not params.get("weights_yolo"):
        raise ValueError("01 · 颗粒追踪需要颗粒 YOLO-seg 权重，请在上方选择或上传")
    if "2" in stages and not params.get("weights_flame"):
        raise ValueError("火焰分析需要火焰专用 YOLO 分割权重，请在上方选择或上传")
    if "3" in stages:
        raise ValueError("新火焰模型尚未验证颗粒对应与耦合，当前请分别运行颗粒和火焰分析")

    job = Job(dataset_path.name, stages, params, name=workspace["name"], workspace_id=workspace_id)
    cfg = {
        "dataset_dir": str(dataset_path),
        "data_root": str(DATA_ROOT),
        "code_root": str(CODE_ROOT),
        "job_dir": str(job.dir),
        "weights_yolo": params.get("weights_yolo", ""),
        "weights_sam": params.get("weights_sam", ""),
        "weights_flame": params.get("weights_flame", ""),
        "params": params,
        "stages": stages,
    }
    (job.dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (job.dir / "job.json").write_text(json.dumps(job.snapshot(), ensure_ascii=False, indent=2), encoding="utf-8")
    (job.dir / "log.txt").write_text("", encoding="utf-8")
    write_workspace_stage_records(job)

    with JOBS_LOCK:
        JOBS[job.id] = job

    cmd = [PYTHON_EXE, str(BASE / "engine" / "run_job.py"),
           "--job", str(job.dir), "--stages", ",".join(stages), "--config", str(job.dir / "config.json")]
    threading.Thread(target=stream_process, args=(job, cmd), daemon=True).start()
    return job.snapshot()


# --------------------------------------------------------------------------- HTTP


class Handler(BaseHTTPRequestHandler):
    server_version = "CombustionDiag/0.1"

    def log_message(self, fmt, *args):  # 静音默认访问日志
        return

    # -- 响应辅助 ----------------------------------------------------------
    def send_json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text, code=200, ctype="text/plain; charset=utf-8"):
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def fail(self, message, code=400):
        self.send_json({"ok": False, "error": message}, code)

    def read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        raw = self.rfile.read(length)
        for encoding in ("utf-8", "gbk"):
            try:
                return json.loads(raw.decode(encoding))
            except UnicodeDecodeError:
                continue
        return json.loads(raw.decode("utf-8", errors="replace"))

    # -- 路由 --------------------------------------------------------------
    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        try:
            if path.startswith("/api/"):
                return self.handle_api_get(path[5:], query)
            if path.startswith("/files/"):
                return self.serve_run_file(path[7:])
            if path.startswith("/dataset-thumb/"):
                return self.serve_dataset_thumb(path[len("/dataset-thumb/"):])
            if path.startswith("/workspace-thumb/"):
                return self.serve_workspace_thumb(path[len("/workspace-thumb/"):])
            return self.serve_static(path)
        except PermissionError as exc:
            self.fail(str(exc), 403)
        except FileNotFoundError as exc:
            self.fail(f"未找到：{exc}", 404)
        except Exception as exc:  # noqa: BLE001
            self.fail(f"{type(exc).__name__}: {exc}", 500)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/datasets/import":
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= 256 * 1024 * 1024:
                    return self.fail("ZIP 文件大小须为 1 B–256 MB")
                query = parse_qs(urlparse(self.path).query)
                created = workspace_api.create_workspace(
                    WORKSPACES, DATA_ROOT, self.rfile.read(length),
                    (query.get("workspace") or query.get("name") or ["实验工作空间"])[0]
                )
                workspace = created["workspace"]
                return self.send_json({"ok": True, "workspace": workspace,
                                       "dataset": workspace["dataset"], "frames": workspace["frames"]})
            if path.startswith("/api/jobs/") and path.endswith(("/reviews", "/merge", "/llm")):
                job = JOBS.get(path.split("/")[3])
                if not job:
                    return self.fail("任务不存在", 404)
                if job.status in ("running", "queued"):
                    return self.fail("请等待分析任务完成后再合并或提交核验")
                payload = self.read_json()
                if path.endswith("/llm"):
                    import deepseek_client
                    return self.send_json(deepseek_client.analyze(job, payload.get("question", "")))
                if path.endswith("/reviews"):
                    return self.send_json(workspace_api.save_review(job, payload))
                return self.send_json(workspace_api.start_merge(job, payload, PYTHON_EXE, BASE))
            if path == "/api/jobs":
                return self.send_json({"ok": True, "job": start_job(self.read_json())})
            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job_id = path.split("/")[3]
                job = JOBS.get(job_id)
                if not job:
                    return self.fail("任务不存在", 404)
                job.status = "cancelled"
                if job.proc:
                    job.proc.terminate()
                return self.send_json({"ok": True})
            if path.startswith("/api/presets/"):
                name = unquote(path.split("/")[3])
                body = self.read_json()
                (PRESETS_DIR / f"{name}.json").write_text(
                    json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
                return self.send_json({"ok": True, "presets": self.list_presets()})
            return self.fail("未知接口", 404)
        except ValueError as exc:
            self.fail(str(exc), 400)
        except Exception as exc:  # noqa: BLE001
            self.fail(f"{type(exc).__name__}: {exc}", 500)

    def do_PUT(self):
        path = urlparse(self.path).path
        try:
            if path.startswith("/api/models/"):
                name = Path(unquote(path[len("/api/models/"):])).name
                if not name or Path(name).suffix.lower() not in (".pt", ".pth", ".onnx"):
                    return self.fail("只接受 .pt / .pth / .onnx 权重文件")
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    return self.fail("空文件")
                target = MODELS / name
                remaining = length
                with open(target, "wb") as handle:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1048576, remaining))
                        if not chunk:
                            break
                        handle.write(chunk)
                        remaining -= len(chunk)
                return self.send_json({"ok": True, "models": list_models()})
            return self.fail("未知接口", 404)
        except Exception as exc:  # noqa: BLE001
            self.fail(f"{type(exc).__name__}: {exc}", 500)

    def do_DELETE(self):
        path = urlparse(self.path).path
        try:
            if path.startswith("/api/workspaces/"):
                workspace_id = Path(unquote(path.split("/")[3])).name
                owned_jobs = [job for job in JOBS.values() if job.workspace_id == workspace_id]
                if owned_jobs:
                    return self.fail("此工作空间已有运行记录，请先保留或清理关联任务", 409)
                return self.send_json(workspace_api.delete_workspace(WORKSPACES, DATA_ROOT, workspace_id))
            if path.startswith("/api/jobs/"):
                job_id = path.split("/")[3]
                job = JOBS.pop(job_id, None)
                if job and job.proc:
                    job.proc.terminate()
                target = RUNS / job_id
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                return self.send_json({"ok": True})
            if path.startswith("/api/models/"):
                name = Path(unquote(path[len("/api/models/"):])).name
                target = MODELS / name
                if target.is_file():
                    target.unlink()
                return self.send_json({"ok": True, "models": list_models()})
            return self.fail("未知接口", 404)
        except Exception as exc:  # noqa: BLE001
            self.fail(f"{type(exc).__name__}: {exc}", 500)

    # -- 具体实现 ----------------------------------------------------------
    @staticmethod
    def list_presets():
        presets = [{"name": k, "values": v, "builtin": True} for k, v in schema.PRESETS.items()]
        for path in sorted(PRESETS_DIR.glob("*.json")):
            try:
                presets.append({"name": path.stem, "values": json.loads(path.read_text(encoding="utf-8")), "builtin": False})
            except Exception:  # noqa: BLE001
                continue
        return presets

    def handle_api_get(self, route, query):
        if route == "llm/status":
            import deepseek_client
            return self.send_json(deepseek_client.status())
        if route == "state":
            workspaces = workspace_api.list_workspaces(WORKSPACES)
            return self.send_json({
                "ok": True,
                "schema": schema.dump(),
                "workspaces": workspaces,
                "datasets": [{
                    "name": item["dataset"], "display_name": item["name"],
                    "path": item["dataset_dir"], "frames": item["frames"],
                    "has_thumb": bool(item["frames"]), "workspace_id": item["id"],
                    "sequence_kind": item.get("sequence_kind"),
                } for item in workspaces],
                "models": list_models(),
                "presets": self.list_presets(),
                "paths": {"code_root": str(CODE_ROOT), "data_root": str(DATA_ROOT), "python": PYTHON_EXE},
            })
        if route == "env":
            return self.send_json({"ok": True, "env": probe_env(force="force" in query)})
        if route == "jobs":
            with JOBS_LOCK:
                jobs = sorted(JOBS.values(), key=lambda j: j.created, reverse=True)
            return self.send_json({"ok": True, "jobs": [j.snapshot() for j in jobs]})
        if route.startswith("jobs/"):
            parts = route.strip("/").split("/")
            job = JOBS.get(parts[1])
            if not job:
                return self.fail("任务不存在", 404)
            if len(parts) == 3 and parts[2] == "insights":
                return self.send_json(workspace_api.insights(job))
            if len(parts) == 3 and parts[2] == "llm":
                saved = job.dir / "llm_analysis.json"
                return self.send_json({"ok": True, "report": json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else None})
            if len(parts) == 3 and parts[2] == "reviews":
                return self.send_json({"ok": True, "reviews": workspace_api.read_reviews(job)})
            if len(parts) == 3 and parts[2] == "media":
                return self.send_json(workspace_api.list_media(job))
            if len(parts) == 3 and parts[2] == "merge":
                return self.send_json(workspace_api.merge_status(job, (query.get("merge_id") or [""])[0]))
            if len(parts) == 3 and parts[2] == "log":
                offset = int((query.get("offset") or ["0"])[0])
                with job.lock:
                    text = "".join(job.log)[offset:]
                    total = job.offset
                return self.send_json({"ok": True, "text": text, "offset": total, "job": job.snapshot()})
            if len(parts) == 3 and parts[2] == "artifacts":
                rel = (query.get("path") or [""])[0]
                return self.send_json({"ok": True, "entries": self.list_artifacts(job, rel)})
            if len(parts) == 3 and parts[2] == "evaluate":
                return self.send_json(run_evaluate(job, force="force" in query))
            return self.send_json({"ok": True, "job": job.snapshot()})
        return self.fail("未知接口", 404)

    def list_artifacts(self, job, rel):
        root = safe_child(job.dir, rel or ".")
        if not root.exists():
            raise FileNotFoundError(rel)
        entries = []
        for path in sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name)):
            if path.name in ("job.json", "config.json", "log.txt"):
                continue
            entries.append({
                "name": path.name,
                "path": str(path.relative_to(job.dir)).replace("\\", "/"),
                "is_dir": path.is_dir(),
                "size": path.stat().st_size if path.is_file() else 0,
                "ext": path.suffix.lower(),
            })
        return entries

    def serve_static(self, path):
        if path in ("/", ""):
            path = "/index.html"
        target = safe_child(WEB, path.lstrip("/"))
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            return self.send_text("Not found", 404)
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def serve_run_file(self, rest):
        job_id, _, rel = rest.partition("/")
        job_dir = RUNS / job_id
        if not job_dir.is_dir():
            return self.send_text("Not found", 404)
        target = safe_child(job_dir, rel or ".")
        if not target.is_file():
            return self.send_text("Not found", 404)

        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        size = target.stat().st_size
        range_header = self.headers.get("Range")
        if range_header and re.match(r"bytes=\d*-\d*", range_header):
            start_s, _, end_s = range_header.split("=", 1)[1].partition("-")
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else size - 1
            end = min(end, size - 1)
            length = max(0, end - start + 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(target, "rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with open(target, "rb") as handle:
            shutil.copyfileobj(handle, self.wfile)

    def serve_dataset_thumb(self, name):
        try:
            dataset_dir = safe_child(DATA_ROOT, unquote(name))
        except PermissionError:
            return self.send_text("Forbidden", 403)
        if not dataset_dir.is_dir():
            return self.send_text("Not found", 404)
        images = list_images_sorted(dataset_dir)
        if not images:
            return self.send_text("Not found", 404)
        target = images[len(images) // 2]  # 取中间帧，比第一帧更可能已经点火/有颗粒

        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(body)

    def serve_workspace_thumb(self, workspace_id):
        workspace = workspace_api.get_workspace(WORKSPACES, workspace_id)
        dataset_dir = Path(workspace["dataset_dir"])
        images = list_images_sorted(dataset_dir)
        if not images:
            return self.send_text("Not found", 404)
        target = images[len(images) // 2]
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(body)


def main():
    missing = []
    if not CODE_ROOT.is_dir():
        missing.append(f"code_root 不存在: {CODE_ROOT}")
    if not DATA_ROOT.is_dir():
        missing.append(f"data_root 不存在: {DATA_ROOT}")
    for message in missing:
        print(f"[警告] {message}", file=sys.stderr)
    load_existing_jobs()
    print(f"平台已启动: http://{HOST}:{PORT}")
    print(f"  代码目录: {CODE_ROOT}")
    print(f"  数据目录: {DATA_ROOT}")
    print(f"  运行解释器: {PYTHON_EXE}")
    print(f"  历史任务: {len(JOBS)} 个")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
