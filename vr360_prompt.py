"""ComfyUI requests and optional per-node timings for LTX windows."""

import asyncio
import json
import time
from uuid import uuid4

from requests.exceptions import ConnectionError as HttpConnectionError, Timeout as HttpTimeout


class PromptError(RuntimeError):
    def __init__(self, message, nodes=()):
        super().__init__(message)
        self.nodes = set(nodes)


def prompt_id(response):
    if response.ok:
        return response.json()["prompt_id"]
    try:
        nodes = response.json().get("node_errors", {})
    except ValueError:
        nodes = {}
    raise PromptError(response.text[:3000], nodes)


async def observe_prompt(aiohttp, url, process, graph):
    client = uuid4().hex
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
        try:
            async with asyncio.timeout(3):
                socket = await session.ws_connect(url.replace("http://", "ws://", 1) + "/ws",
                                                  params={"clientId": client})
        except (aiohttp.ClientError, TimeoutError):
            return None, None
        async with socket:
            async with session.post(url + "/prompt", json={"prompt": graph, "client_id": client}) as response:
                payload = await response.json(content_type=None)
                if not response.ok:
                    raise PromptError(json.dumps(payload, ensure_ascii=False)[:3000], payload.get("node_errors", {}))
                job = payload["prompt_id"]
            timings = {}
            node = None
            start = None
            deadline = time.monotonic() + 3600
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    message = await socket.receive(timeout=1)
                except TimeoutError:
                    continue
                except aiohttp.ClientError:
                    break
                if message.type == aiohttp.WSMsgType.BINARY:
                    continue
                if message.type != aiohttp.WSMsgType.TEXT:
                    break
                data = json.loads(message.data)
                event = data["type"]
                info = data.get("data", {})
                if info.get("prompt_id") != job:
                    continue
                if event in {"executing", "execution_success", "execution_error", "execution_interrupted"}:
                    now = time.perf_counter()
                    if node is not None:
                        timings[node] = timings.get(node, 0.) + now - start
                    node = info.get("node")
                    start = now
                    if event != "executing" or node is None:
                        return job, timings
            return job, None


def execute_prompt(instance, graph, http, *, profile=False):
    """Submit one graph and retrieve its result. A failed timing socket never resubmits a prompt."""
    url, process = instance
    start = time.monotonic()
    job, timings = None, None
    if profile:
        try:
            import aiohttp
        except ImportError:
            pass
        else:
            job, timings = asyncio.run(observe_prompt(aiohttp, url, process, graph))
    if job is None:
        job = prompt_id(http.post(url + "/prompt", json={"prompt": graph}, timeout=30))

    delayed = False
    while process.poll() is None and time.monotonic() - start < 3600:
        try:
            item = http.get(url + "/history/" + job, timeout=25).json().get(job)
        except (HttpConnectionError, HttpTimeout):
            # A long GPU kernel can stall ComfyUI's status endpoint while the prompt remains in flight.
            if not delayed and process.poll() is None:
                print("VR360 推理状态查询暂未响应，继续等待当前窗口", flush=True)
                delayed = True
            time.sleep(1)
            continue
        if item:
            status = item["status"]
            events = dict(status["messages"])
            if status["status_str"] != "success":
                error = events.get("execution_error", {})
                nodes = [error["node_id"]] if "node_id" in error else []
                raise PromptError(str(status["messages"])[-2500:], nodes)
            return item, timings
        time.sleep(1)
    raise RuntimeError("VR360 推理服务退出或超时")


def durations(nodes, *, cached=False):
    if nodes is None:
        return {}
    groups = {
        "text_encoder_load": ("clip",),
        ("conditioning_load" if cached else "text_encode"): ("7",),
        "sampling": ("20",),
        "guide_vae": ("13", "depth_guide"),
        "vae_decode": ("23",),
        "write_frames": ("24",),
    }
    return {name: round(sum(nodes.get(key, 0.) for key in keys), 3) for name, keys in groups.items()}
