"""Project real stereo observations and add bounded detail outside their support."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import os
import struct
from threading import Event
import time
import zlib

import cv2 as cv
import numpy as np

import engine
from stage_model import UPSCALER
from vr360_observed import align_one, W, H, pad


class MonoFrames:
    """Keep the source frames between the output cursor and the next detail keyframe."""

    def __init__(self, cap, capacity, *, read_frame=None):
        from stage_vr360 import read

        self.read_frame = read_frame if read_frame is not None else lambda: read(cap)
        self.frames = deque(maxlen=capacity)
        self.next_index = 0

    def at(self, index):
        while self.next_index <= index:
            self.frames.append(self.read_frame())
            self.next_index += 1
        offset = index - (self.next_index - len(self.frames))
        if offset < 0:
            raise ValueError("单目帧请求超出细节插帧的读取范围")
        return self.frames[offset]


def detail_frames(cap, first, stop, rate, net, gate, grid, detail_fps=10, *, frame_at=None):
    from vr360_detail import detail
    from stage_vr360 import read

    stride = max(1, round(rate / detail_fps))
    prev = last_gray = None
    last = first
    for index in range(first, stop):
        if (index - first) % stride and index != stop - 1:
            if frame_at is None and not cap.grab():
                raise OSError("细节视频提前结束")
            continue
        frame = read(cap) if frame_at is None else frame_at(index)
        now = detail(frame, net, gate)
        gray = cv.resize(
            cv.cvtColor(frame, cv.COLOR_BGR2GRAY),
            (320, 320),
            interpolation=cv.INTER_AREA,
        )
        if prev is not None and index - last > 1:
            flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
            fw = cv.resize(flow.calc(last_gray, gray, None), (1280, 1280)) * 4
            bw = cv.resize(flow.calc(gray, last_gray, None), (1280, 1280)) * 4
            for offset in range(1, index - last):
                amt = offset / (index - last)
                left = cv.remap(
                    prev,
                    grid - amt * fw,
                    None,
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                )
                right = cv.remap(
                    now,
                    grid - (1 - amt) * bw,
                    None,
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                )
                yield cv.addWeighted(left, 1 - amt, right, amt, 0)
        yield now
        prev, last_gray, last = now, gray, index


def observations(pool, cap, first, stop, radius, count, source_size, *, verify=True):
    from stage_vr360 import read

    donors = {}
    sources = {}
    loaded = first
    pending = deque()
    for index in range(first, stop):
        last = min(stop - 1, index + radius)
        while loaded <= last:
            original = read(cap)
            if source_size is not None:
                sources[loaded] = [cv.resize(eye, source_size, interpolation=cv.INTER_AREA)
                                   for eye in np.hsplit(original, 2)]
            small = cv.resize(original, (2 * W, H), interpolation=cv.INTER_AREA)
            eyes = np.hsplit(small, 2)
            gray = np.hsplit(cv.cvtColor(small, cv.COLOR_BGR2GRAY), 2)
            donors[loaded] = (eyes, gray)
            loaded += 1
        donors.pop(index - radius - 1, None)
        ids = np.unique(np.rint(np.linspace(max(first, index - radius), last, count)).astype(int))
        target, gray_target = donors[index]
        # Each future owns references to its donors until both eyes are matched.
        pending.append((sources.pop(index, None), [
            pool.submit(align_one, target[eye], [donors[k][0][eye] for k in ids],
                        index, ids, gray_target[eye], [donors[k][1][eye] for k in ids],
                        verify=verify)
            for eye in range(2)
        ]))
        if len(pending) >= 2:
            source, pair = pending.popleft()
            yield source, [job.result() for job in pair]
    for source, pair in pending:
        yield source, [job.result() for job in pair]


_OBSERVATION_SHAPE = (H + 2 * pad, W + 2 * pad)
_OBSERVATION_BYTES = int(np.prod(_OBSERVATION_SHAPE)) * 4
_OBSERVATION_SIZE = struct.Struct("<I")


def precompute_observations(path, stream, edges, rate, opts, stopped=None):
    from stage_vr360 import capture

    radius = max(1, round(opts.get("donor_radius", 65) * rate / 60))
    count = opts.get("donor_count", 12)
    nonempty = 0
    packed = np.empty((*_OBSERVATION_SHAPE, 4), dtype=np.uint8)
    with capture(path) as cap, ThreadPoolExecutor(max_workers=2) as pool:
        for first, stop in zip(edges, edges[1:]):
            for _, pair in observations(pool, cap, first, stop, radius, count, None,
                                        verify=opts.get("observed_verify", True)):
                if stopped is not None and stopped.is_set():
                    return None
                for patch, mask in pair:
                    if cv.countNonZero(mask):
                        packed[:, :, :3] = patch
                        packed[:, :, 3] = mask
                        data = zlib.compress(memoryview(packed).cast("B"), level=1)
                        nonempty += 1
                    else:
                        data = b""
                    stream.write(_OBSERVATION_SIZE.pack(len(data)))
                    stream.write(data)
    size = stream.tell()
    stream.seek(0)
    return {"frames": edges[-1], "nonempty_eyes": nonempty, "bytes": size}


@contextmanager
def prepare_observations_while_sampling(work, edges, rate, opts):
    import json

    stopped = Event()
    cache_path = work / "stereo-observations.dat"

    def compute():
        start = time.perf_counter()
        with cache_path.open("xb+") as file:
            result = precompute_observations(work / "stereo.mp4", file, edges, rate, opts, stopped)
        return result, time.perf_counter() - start

    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(compute)

        def resolve():
            start = time.perf_counter()
            try:
                result, seconds = pending.result()
            except (OSError, ValueError, RuntimeError, cv.error) as error:
                print(f"双眼补边预计算不可用，改用现有流程：{error}", flush=True)
                return None
            if result is None:
                return None
            result.update(precompute_seconds=round(seconds, 3),
                          wait_seconds=round(time.perf_counter() - start, 3))
            print("MMD_STEREO_OBSERVATIONS " + json.dumps(result), flush=True)
            return cache_path

        try:
            yield resolve
        finally:
            stopped.set()


def read_observations(stream, frames):
    empty = np.zeros((*_OBSERVATION_SHAPE, 4), dtype=np.uint8)
    for _ in range(frames):
        pair = []
        for _ in range(2):
            length = stream.read(_OBSERVATION_SIZE.size)
            if len(length) != _OBSERVATION_SIZE.size:
                raise ValueError("双眼补边缓存帧数不足")
            size, = _OBSERVATION_SIZE.unpack(length)
            if size > _OBSERVATION_BYTES + 1024:
                raise ValueError("双眼补边缓存帧长度无效")
            if size:
                decoder = zlib.decompressobj()
                raw = decoder.decompress(stream.read(size), _OBSERVATION_BYTES + 1)
                if not decoder.eof or len(raw) != _OBSERVATION_BYTES:
                    raise ValueError("双眼补边缓存解码失败")
                packed = np.frombuffer(raw, dtype=np.uint8).reshape(*_OBSERVATION_SHAPE, 4)
            else:
                packed = empty
            pair.append((packed[:, :, :3], packed[:, :, 3]))
        yield pair
    if stream.read(1):
        raise ValueError("双眼补边缓存包含多余帧")


def detail_support(seen):
    distance = cv.distanceTransform((~seen).astype("uint8"), cv.DIST_L2, 3)
    return cv.resize(np.clip((distance - 2) / 5, 0, 1), (1280, 1280))


def stream_layers(writer, work, mono, geom, edges, rate, opts, *, prepared=None, read_mono=None):
    image = np.zeros((1280, 1280, 3), np.uint8)
    payload = memoryview(image).cast("B")

    def emit(stereo, luma):
        if stereo.shape != (640, 1280, 3) or luma is None or luma.shape != (1280, 1280):
            raise ValueError("流式双眼合成的输入尺寸无效")
        image[:640] = stereo
        image[640:, :, 0] = luma[:640]
        image[640:, :, 1] = luma[640:]
        writer.write(payload)

    finish(work, mono, geom, edges, rate, opts, prepared=prepared, emit=emit, read_mono=read_mono)


def finish(work, mono, geom, edges, rate, opts, *, reuse_frames=False, prepared=None, emit=None, progress=None,
           read_mono=None):
    from stage_vr360 import capture, read, writer
    import subprocess

    inside = ~geom.outer
    ax = ((geom.mx + 0.5) * W / geom.size[0] - 0.5 + pad).astype("f")
    ay = ((geom.my + 0.5) * H / geom.size[1] - 0.5 + pad).astype("f")
    radius = max(1, round(opts.get("donor_radius",65) * rate / 60))
    color = engine.video(engine.probe(work / "stereo.mp4")).get("color_space")
    color = color if color in ("bt709", "bt470bg", "smpte170m", "bt2020nc") else "bt709"
    matrix = {"bt470bg": "bt601", "smpte170m": "bt601", "bt2020nc": "bt2020"}.get(
        color, "bt709"
    )
    options = [
        "-filter_threads",
        "2",
        "-vf",
        f"scale=iw:ih:out_color_matrix={matrix},format=yuv420p",
        "-colorspace",
        color,
        "-color_range",
        "tv",
        "-c:v",
        "libx264",
        "-qp",
        "0",
        "-threads",
        "3",
        "-preset",
        "ultrafast",
    ]
    packed = np.empty((inside.shape[0], 2 * inside.shape[1], 3), dtype=np.uint8) if reuse_frames else None
    outputs = np.hsplit(packed, 2) if packed is not None else None
    base_detail_support = detail_support(inside) if reuse_frames and opts["anime_detail"] else None
    with ExitStack() as stack:
        cap = stack.enter_context(capture(work / "stereo.mp4"))
        extension = None
        if opts.get("stereo_extension"):
            from vr360_disparity import ExteriorDisparity
            flow = stack.enter_context((work / "eye-flow.bin").open("rb"))
            extension = ExteriorDisparity(flow, geom, opts["stereo_extent"])
        pool = (stack.enter_context(ThreadPoolExecutor(max_workers=2))
                if opts["observed_edges"] and prepared is None else None)
        precomputed = read_observations(prepared, edges[-1]) if prepared is not None else None
        bgcap = stack.enter_context(capture(mono)) if read_mono is None else None
        detail_fps = opts.get("detail_fps", 10)
        shared = None
        if read_mono is not None or (reuse_frames and opts["anime_detail"]):
            shared = MonoFrames(bgcap, max(1, round(rate / detail_fps)) + 1, read_frame=read_mono)
        out = stack.enter_context(writer(work / "stage.mkv", 1280, 640, rate, options)) if emit is None else None
        if opts["anime_detail"]:
            import torch
            from spandrel import ModelLoader

            torch.set_num_threads(2)
            net = ModelLoader().load_from_file(str(UPSCALER))
            tile = opts.get("_tile_anime_detail", False)
            if tile or os.getenv("MMD_DETAIL_CHANNELS_LAST", "1") == "1":
                net.model.to(memory_format=torch.channels_last)
            net = net.cuda().half().eval()
            if tile:
                from vr360_detail import tiled_tail

                net = tiled_tail(net, 128, 160)
            gate = cv.resize(
                np.clip(
                    (
                        cv.distanceTransform(geom.outer.astype("uint8"), cv.DIST_L2, 5)
                        - 10
                    )
                    / 12,
                    0,
                    1,
                ),
                (1280, 1280),
            )
            grid = np.dstack(
                np.meshgrid(np.arange(1280, dtype="f"), np.arange(1280, dtype="f"))
            )
            highcap = stack.enter_context(capture(mono)) if shared is None else None
            detail_out = stack.enter_context(
                subprocess.Popen(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "yuv420p",
                        "-s",
                        "1280x1280",
                        "-r",
                        str(rate),
                        "-i",
                        "pipe:0",
                        "-c:v",
                        "ffv1",
                        "-threads",
                        "3",
                        "-color_range",
                        "tv",
                        str(work / "vr360-detail.mkv"),
                    ],
                    stdin=subprocess.PIPE,
                )
            ) if emit is None else None
            uv = bytes([128]) * (1280 * 640)
        for first, stop in zip(edges, edges[1:]):
            if opts["anime_detail"]:
                detail = detail_frames(highcap, first, stop, rate, net, gate, grid, detail_fps,
                                       frame_at=shared.at if shared is not None else None)
            if pool is not None:
                matches = observations(pool, cap, first, stop, radius, opts.get("donor_count", 12), geom.size,
                                       verify=opts.get("observed_verify", True))
            for i in range(first, stop):
                if pool is not None:
                    sources, matched = next(matches)
                else:
                    sources = [cv.resize(eye, geom.size, interpolation=cv.INTER_AREA)
                               for eye in np.hsplit(read(cap), 2)]
                    matched = next(precomputed) if precomputed is not None else None
                bg = read(bgcap) if shared is None else shared.at(i)
                if extension is not None:
                    extension.prepare(i == first)
                seen = inside if reuse_frames else inside.copy()
                eyes = []
                for eye in range(2):
                    if outputs is None:
                        frame = bg.copy()
                    else:
                        frame = outputs[eye]
                        np.copyto(frame, bg)
                    if extension is not None:
                        extension.apply(eye, frame, bg)
                    if matched is not None and (not reuse_frames or cv.countNonZero(matched[eye][1])):
                        patch, mask = matched[eye]
                        alpha = mask.astype("f") * (opts.get("observed_strength",1.0) / 255)
                        weight = cv.remap(alpha, ax, ay, cv.INTER_LINEAR)
                        real = cv.remap(
                            patch.astype("f") * alpha[:, :, None],
                            ax,
                            ay,
                            cv.INTER_LINEAR,
                        )
                        region = geom.outer & (weight > 0)
                        frame[region] = np.uint8(
                            np.rint(
                                np.clip(
                                    bg[region] * (1 - weight[region, None])
                                    + real[region],
                                    0,
                                    255,
                                )
                            )
                        )
                        if reuse_frames:
                            seen = seen | region
                        else:
                            seen |= region
                    frame[inside] = geom.project(sources[eye])[inside]
                    eyes.append(frame)
                finished = np.hstack(eyes) if packed is None else packed
                if out is not None:
                    out.write(memoryview(finished).cast("B"))
                luma = None
                if opts["anime_detail"]:
                    field = next(detail)
                    mask = base_detail_support if seen is inside else detail_support(seen)
                    luma = np.uint8(
                        np.rint(128 + (field.astype("f") - 128) * mask * opts.get("detail_strength",1.0))
                    )
                    if detail_out is not None:
                        detail_out.stdin.write(luma.tobytes())
                        detail_out.stdin.write(uv)
                if emit is not None:
                    emit(finished, luma)
                if progress is not None and ((i + 1) % 120 == 0 or i + 1 == edges[-1]):
                    progress(i + 1)
        if precomputed is not None:
            next(precomputed, None)
        if opts["anime_detail"] and detail_out is not None:
            detail_out.stdin.close()
            if detail_out.wait():
                raise RuntimeError("外围细节编码失败")
