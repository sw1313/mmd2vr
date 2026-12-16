"""Integrity-checked, job-scoped checkpoints for completed expansion windows."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def job_directory(state, key):
    if not re.fullmatch(r"[0-9a-f]{16}", key):
        raise ValueError("Invalid window checkpoint job ID")
    root = (state / "outpaint-windows").resolve()
    job = root / key
    if job.resolve() != job:
        raise ValueError("Window checkpoint directory cannot be redirected")
    return job


def discard(state, key):
    job = job_directory(state, key)
    if job.is_dir():
        shutil.rmtree(job)


def video_digest(path):
    """FFV1 packet data has no muxer-generated segment identifier."""
    import av

    h = hashlib.sha256()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context
        h.update(json_bytes([codec.name, codec.width, codec.height, str(stream.time_base)]))
        h.update(codec.extradata or b"")
        for packet in container.demux(stream):
            if packet.size:
                h.update(json_bytes([packet.pts, packet.dts, packet.duration, packet.size]))
                h.update(bytes(packet))
    return h.hexdigest()


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


class WindowCache:
    def __init__(self, root, runtime):
        self.root = root
        self.runtime = runtime

    def signature(self, graph, tmp, input_files=()):
        inputs = [(Path(path).name, digest(tmp / path)) for path in input_files]
        for key, node in sorted(graph.items()):
            cls, props = node["class_type"], node["inputs"]
            if cls == "LoadVideo":
                inputs.append((key, video_digest(tmp / props["file"])))
            elif cls == "LoadImage":
                inputs.append((key, digest(tmp / props["image"])))
            elif cls in ("VR360DepthMask", "VR360CameraLock"):
                inputs.append((key, digest(tmp / props["name"])))
                for field in ("background", "handoff"):
                    if props.get(field):
                        inputs.append((key, digest(tmp / props[field])))
        return hashlib.sha256(json_bytes([self.runtime, graph, inputs])).hexdigest()

    def restore(self, uid, signature, frames, tmp):
        folder = self.root / uid
        try:
            record = json.loads((folder / "window.json").read_bytes())
            checksums = record["frames"]
            if record["signature"] != signature or len(checksums) != frames:
                return None
            files = [folder / f"{index:04d}.png" for index in range(frames)]
            if any(digest(path) != checksum for path, checksum in zip(files, checksums, strict=True)):
                return None
            # The compositor consumes its input paths. Keep the committed checkpoint intact.
            output = Path(tempfile.mkdtemp(prefix="replayed-", dir=tmp))
            for path in files:
                link_or_copy(path, output / path.name)
            return [output / path.name for path in files]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def save(self, uid, signature, files, size):
        from PIL import Image

        self.root.mkdir(parents=True, exist_ok=True)
        # Leave disk space for the running render and avoid failing a job for an optional checkpoint.
        if shutil.disk_usage(self.root).free < (1 << 30) + sum(path.stat().st_size for path in files):
            return False
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=self.root) as pending:
            staged = Path(pending) / "window"
            staged.mkdir()
            hashes = []
            for index, path in enumerate(files):
                with Image.open(path) as image:
                    if image.format != "PNG" or image.size != size:
                        raise ValueError("Unexpected checkpoint frame format or dimensions")
                    image.verify()
                name = staged / f"{index:04d}.png"
                link_or_copy(path, name)
                hashes.append(digest(name))
            with (staged / "window.json").open("wb") as stream:
                stream.write(json_bytes({"signature": signature, "frames": hashes}))
                stream.flush()
                os.fsync(stream.fileno())
            target = self.root / uid
            if target.is_dir():
                shutil.rmtree(target)
            staged.rename(target)
        return True


def restore_window(cache, graph, uid, frames, tmp, *, input_files=()):
    if cache is None:
        return None, None
    try:
        signature = cache.signature(graph, tmp, input_files)
        saved = cache.restore(uid, signature, frames, tmp)
        if saved is not None:
            print(f"VR360 窗口检查点复用 {uid} · {frames} 帧", flush=True)
        return signature, saved
    except (OSError, ValueError, RuntimeError, IndexError) as error:
        print(f"VR360 窗口检查点校验失败 {uid}：{error}", flush=True)
        return None, None


def store_window(cache, uid, signature, files, size):
    if signature is None:
        return
    try:
        if cache.save(uid, signature, files, size):
            print(f"VR360 窗口检查点已保存 {uid} · {len(files)} 帧", flush=True)
    except (OSError, ValueError, SyntaxError) as error:
        print(f"VR360 窗口检查点保存失败 {uid}：{error}", flush=True)


def runtime_signature(root, comfy, python, directories, models, *, h3=False, gguf_nodes=None):
    """Bind a checkpoint to the actual sampler implementation and resolved weight files."""
    selected = []
    for kind, name in models:
        choices = (Path(directory) / name for directory in directories[kind].splitlines())
        path = next((choice.resolve() for choice in choices if choice.is_file()), None)
        if path is None:
            raise FileNotFoundError(name)
        stat = path.stat()
        selected.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
    files = [root / name for name in ("vr360_graph.json", "stage_vr360.py", "stage_model.py", "vr360_resume.py")]
    files.extend(root / name for name in ("vr360_decode.py", "vr360_guides.py"))
    if h3:
        files.extend(root / name for name in ("h3_graph.json", "vr360_h3.py"))
        files.extend(sorted((root / "comfy_nodes" / "h3_nodes").rglob("*.py")))
        files.extend(sorted((comfy / "comfy/ldm/minimax").rglob("*.py")))
    else:
        files.extend(root / name for name in ("vr360_multi.py", "vr360_people.py", "vr360_zoom.py", "vr360_framing.py",
                                               "vr360_portrait.py", "vr360_body.py", "vr360_sheet.py"))
        files.extend(sorted((root / "comfy_nodes" / "vr360_nodes").rglob("*.py")))
    if gguf_nodes is not None:
        files.extend(sorted(gguf_nodes.glob("*.py")))
    files.extend(comfy / name for name in ("main.py", "nodes.py", "execution.py", "comfy/samplers.py",
                                           "comfy/model_management.py", "comfy/ldm/lightricks/model.py"))
    installed = Path(shutil.which(python) or python).resolve().stat()
    identity = {"weights": selected, "implementation": [digest(path) for path in files if path.is_file()],
                "python": [installed.st_size, installed.st_mtime_ns], "platform": os.name,
                "split_guide_attention": os.getenv("MMD_W4A8_GUIDE_SDPA_SPLIT") == "1"}
    if os.getenv("MMD_W4A8_PRUNE_ZERO_DEPTH") == "1":
        identity["prune_zero_depth"] = True
    return identity
