"""Close the live NVENC session before a diffusion window needs its memory."""

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from fractions import Fraction
import json
from pathlib import Path
from subprocess import PIPE, check_output
from tempfile import TemporaryDirectory
from threading import Condition
from time import perf_counter


def handoff_frame(first, start, rate, opts):
    # render_shot emits up to this window's start before it needs its result.
    available = first + round(start * rate / opts["generation_fps"])
    # Within a shot, projection needs the next detail keyframe and a small pipe lead.
    stride = round(rate / opts.get("detail_fps", 10)) if start and opts.get("anime_detail") else 0
    return max(0, available - max(8, stride + 4))


class WindowBarriers:
    def __init__(self, edges, rate, opts, limit, windows):
        self.frames = edges[-1]
        self.wait_for = {}
        fps = opts["generation_fps"]
        for shot, (first, stop) in enumerate(zip(edges, edges[1:])):
            for start, _, ids in windows(first, stop, rate, fps, opts):
                if len(ids) <= limit:
                    continue
                self.wait_for[shot, start] = handoff_frame(first, start, rate, opts)
        self.stops = sorted((set(self.wait_for.values()) - {0}) | {self.frames})
        self.pending = set(self.wait_for.values())
        self.condition = Condition()
        self.encoded_at = 0
        self.closed_at = 0
        self.failed = False
        self.abort_requested = False
        self.waits = []
        self.releases = []

    @contextmanager
    def handoff(self, shot, start, work):
        """Overlap the next guide's VAE with NVENC, never the long denoise."""
        if work is None or not self.wait_for.get((shot, start)):
            self.before_generate(shot, start)
            yield
            return

        # Only one prompt can be in flight in this private ComfyUI workspace.
        gate = work / "mmd-encoder.pending"
        gate.touch()

        def release():
            try:
                self.before_generate(shot, start)
            except BaseException:
                self.fail()
                raise
            finally:
                gate.unlink(missing_ok=True)

        with ThreadPoolExecutor(1) as wait:
            ready = wait.submit(release)
            try:
                yield
            except BaseException:
                self.fail()
                raise
            ready.result()

    def before_generate(self, shot, start):
        boundary = self.wait_for.get((shot, start))
        if not boundary:
            return
        tick = perf_counter()
        with self.condition:
            while not self.failed and self.closed_at < boundary:
                seen = self.encoded_at
                if self.condition.wait_for(lambda: self.failed or self.closed_at >= boundary or self.encoded_at > seen,
                                           timeout=45):
                    continue
                self.abort_requested = True
                self.condition.notify_all()
                if not self.condition.wait_for(lambda: self.failed, timeout=45):
                    raise RuntimeError("The video encoder did not release its GPU resources")
        import torch

        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        record = {"shot": shot, "start": start, "frame": boundary, "wait_s": round(perf_counter() - tick, 3),
                  "cuda_used_mib": round((total - free) / 2**20), "encoder_failed": self.failed}
        self.waits.append(record)
        print("MMD_NVENC_BARRIER " + json.dumps(record), flush=True)

    def closed(self, offset):
        with self.condition:
            self.closed_at = offset
            self.releases.append(offset)
            self.condition.notify_all()

    def advance(self, offset):
        with self.condition:
            self.encoded_at = offset
            self.condition.notify_all()

    def after_generate(self, shot, start):
        boundary = self.wait_for.get((shot, start))
        if boundary is not None:
            with self.condition:
                self.pending.discard(boundary)
                self.condition.notify_all()

    def before_encode(self, frame):
        with self.condition:
            self.condition.wait_for(lambda: self.abort_requested or self.failed or frame not in self.pending)
            self.check()

    def check(self):
        if self.failed or self.abort_requested:
            raise OSError("The segment handoff was abandoned")

    def fail(self):
        with self.condition:
            self.failed = True
            self.condition.notify_all()


class SegmentedEncoder:
    def __init__(self, command, popen, barriers, audit_writer=None):
        raw = command.index("pipe:0") + 1
        codec = command.index("-c:v")
        audio_map = command.index("1:a:0?")
        if command[raw] != "-i" or command[codec+1] != "hevc_nvenc" or command[audio_map-1] != "-map":
            raise ValueError("Segmented NVENC requires raw video input and a separate source audio input")
        self.args = command
        self.raw = command[:raw]
        self.audio_input = command[raw+1]
        self.video = command[codec:audio_map-1]
        self.audio = command[audio_map-1:-1]
        self.final = Path(command[-1])
        self.rate = Fraction(command[command.index("-framerate") + 1])
        self.popen = popen
        self.barriers = barriers
        self.stdin = self if audit_writer is None else audit_writer(self)
        self.output = TemporaryDirectory(prefix="nvenc-parts-", dir=self.final.parent)
        self.process = None
        self.frame = 0
        self.items = []
        self.done = False
        self.returncode = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        try:
            self.kill()
        finally:
            self.output.cleanup()

    def write(self, payload):
        if self.done:
            raise ValueError("Encoder input already closed")
        self.barriers.check()
        index = bisect_right(self.barriers.stops, self.frame)
        stop = self.barriers.stops[index]
        if self.process is None:
            self.barriers.before_encode(self.frame)
            name = f"shot-{index:05d}.mp4"
            path = Path(self.output.name) / name
            self.process = self.popen([*self.raw, "-map", "0:v:0", "-an", *self.video, "-tag:v", "hvc1", path],
                                      stdin=PIPE)
            duration = round(stop * 1_000_000 / self.rate) - round(self.frame * 1_000_000 / self.rate)
            self.items.extend((f"file '{name}'", f"duration {duration / 1_000_000:.6f}"))
        sent = self.process.stdin.write(payload)
        if sent != len(payload):
            raise OSError("Incomplete NVENC input frame")
        self.frame += 1
        self.barriers.advance(self.frame)
        if self.frame == stop:
            self.process.stdin.close()
            if self.process.wait():
                raise OSError("A segmented NVENC process failed")
            self.process = None
            self.barriers.closed(self.frame)
        return sent

    def close(self):
        if self.frame != self.barriers.frames or self.process is not None:
            raise OSError("The segmented encoder did not receive every frame")
        self.done = True

    def wait(self):
        if not self.done:
            raise OSError("The segmented encoder has no final frame count")
        manifest = Path(self.output.name) / "segments.ffconcat"
        manifest.write_text("ffconcat version 1.0\n" + "\n".join(self.items) + "\n", encoding="ascii")
        with self.popen(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "1", "-i", manifest,
                         "-i", self.audio_input, "-map", "0:v:0", "-c:v", "copy", *self.audio, self.final]) as merge:
            self.returncode = merge.wait()
        if self.returncode == 0:
            data = json.loads(check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets", "-show_streams",
                "-show_entries", "packet=pts:stream=time_base", "-of", "json", self.final,
            ]))
            base = Fraction(data["streams"][0]["time_base"])
            timeline = sorted(int(packet["pts"]) * base for packet in data["packets"])
            if timeline != [index / self.rate for index in range(self.frame)]:
                raise ValueError("NVENC segment timestamps do not match the original frame clock")
        print("MMD_NVENC_SEGMENTS " + json.dumps({"frames": self.frame, "stops": self.barriers.releases}), flush=True)
        return self.returncode

    def kill(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            with suppress(BrokenPipeError):
                self.process.stdin.close()
            self.process.wait()
            self.process = None
        if not self.done:
            self.barriers.fail()
