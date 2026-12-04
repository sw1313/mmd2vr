"""Overlap mono outpainting with VR180 delivery on one GPU."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial
import json
from queue import Empty, Full, Queue
import shutil
import subprocess
from subprocess import CalledProcessError
from tempfile import TemporaryFile
from threading import Event
from time import perf_counter

import numpy as np

from vr360_segment_encoder import SegmentedEncoder, WindowBarriers


def parallel_window_limit(geom, edges, rate, opts, windows, *, resident):
    if resident and opts.get("front_only"):
        return 105
    fisheye = getattr(geom, "fisheye", None)
    if fisheye is not None:
        if fisheye.size > 512:
            return None
        limit = 18
    elif opts.get("front_only"):
        limit = 25
    else:
        return None

    fps = opts["generation_fps"]
    if all(len(ids) <= limit
           for first, stop in zip(edges, edges[1:])
           for _, _, ids in windows(first, stop, rate, fps, opts)):
        return limit
    return None


class MonoPipe:
    def __init__(self, capacity):
        self.queue = Queue(maxsize=capacity)
        self.halted = Event()
        self.finished = Event()
        self.produced = 0
        self.consumed = 0
        self.peak_frames = 0
        self.wait_for_space_s = 0.0

    def send(self, frame):
        started = perf_counter()
        while not self.halted.is_set():
            try:
                self.queue.put(frame, timeout=0.1)
            except Full:
                continue
            self.produced += 1
            self.peak_frames = max(self.peak_frames, self.queue.qsize())
            self.wait_for_space_s += perf_counter() - started
            return True
        return False

    def read(self, upstream=None, *, check=None):
        while True:
            if check is not None:
                check()
            try:
                frame = self.queue.get(timeout=0.1)
            except Empty:
                if self.finished.is_set() or (upstream is not None and upstream.done()):
                    if upstream is not None:
                        upstream.result()
                    raise OSError("Mono producer ended before the requested frame")
                continue
            self.consumed += 1
            return frame


@contextmanager
def live_delivery(archive, work, mono, geom, edges, rate, opts, plan, *, project, stream,
                  defer_encode=False, barriers=None):
    """Deliver a mono frame as soon as its generating window has emitted it."""
    pipe = MonoPipe(24)

    class Output:
        completed = False
        window_barriers = barriers

        def write(self, data):
            nonlocal future, projection_started
            archive.write(data)
            if future is None:
                projection_started = perf_counter()
                future = executor.submit(deliver)
            if not pipe.halted.is_set():
                frame = np.frombuffer(data, dtype=np.uint8).reshape(640, 640, 3)
                pipe.send(frame)

    out = Output()

    def deliver():
        get_frame = pipe.read if barriers is None else partial(pipe.read, check=barriers.check)

        def produce(writer):
            stream(writer, work, mono, geom, edges, rate, opts, read_mono=get_frame)

        try:
            if packed is None:
                project(plan, produce=produce)
            else:
                produce(packed)
            if pipe.consumed != edges[-1]:
                raise ValueError(f"Mono timeline differs: consumed {pipe.consumed} of {edges[-1]} frames")
        except BaseException:
            if barriers is not None:
                barriers.fail()
            raise
        finally:
            pipe.halted.set()

    started = perf_counter()
    packed_bytes = 0
    layers_done = None
    spool = TemporaryFile(dir=work) if defer_encode else nullcontext()
    with spool as packed, ThreadPoolExecutor(max_workers=1) as executor:
        future = None
        projection_started = None
        producer_ok = False
        try:
            yield out
            producer_ok = True
        finally:
            pipe.finished.set()
            producer_ended = perf_counter()
            try:
                if future is not None:
                    future.result()
                    layers_done = perf_counter()
                    if packed is not None and producer_ok:
                        packed_bytes = packed.tell()
                        if packed_bytes != edges[-1] * 1280 * 1280 * 3:
                            raise ValueError("The spool has an incomplete packed frame stream")
                        packed.seek(0)
                        project(plan, produce=lambda writer: shutil.copyfileobj(packed, writer, 2**20))
                    out.completed = producer_ok
            except (OSError, RuntimeError, ValueError, CalledProcessError) as error:
                print(f"Live projection will fall back to the archived mono file: {error}", flush=True)
    print("MMD_SHOT_PIPE " + json.dumps({
        "completed": out.completed, "frames": pipe.consumed, "buffered_frames": pipe.peak_frames,
        "producer_wait_s": round(pipe.wait_for_space_s, 3), "producer_s": round(producer_ended-started, 3),
        "projection_started_after_s": None if projection_started is None else round(projection_started-started, 3),
        "deferred_encoder": defer_encode, "packed_spool_bytes": packed_bytes,
        "layers_done_s": None if layers_done is None else round(layers_done-started, 3),
        "pipeline_s": round(perf_counter()-started, 3),
    }), flush=True)


@contextmanager
def guarded_projection(archive, work, mono, geom, edges, rate, opts, plan, windows, limit=105):
    from vr360_contour import render
    from vr360_stereo import stream_layers

    # Only the tested NVENC path can release its resources at exact shot boundaries.
    plan = json.loads(plan.read_bytes())
    command = plan["encode"]
    if ("hevc_nvenc" not in command or "pipe:0" not in plan["project"]
            or "pipe:0" not in command or "1:a:0?" not in command or "-bf" in command):
        yield None
        return
    try:
        barriers = WindowBarriers(edges, rate, opts, limit, windows)
    except ValueError as error:
        print(f"按镜头并行不可用，改用单目中间片封装：{error}", flush=True)
        yield None
        return
    codec = command.index("hevc_nvenc") + 1
    command[codec:codec] = ["-bf", "1"]

    def project(plan, *, produce):
        def encoder(command):
            return SegmentedEncoder(command, subprocess.Popen, barriers)

        render(plan, produce=produce, encoder=encoder if len(barriers.stops) > 1 else None)

    tiled_options = {**opts, "_tile_anime_detail": True}
    with live_delivery(archive, work, mono, geom, edges, rate, tiled_options, plan,
                       project=project, stream=stream_layers, barriers=barriers) as output:
        yield output
