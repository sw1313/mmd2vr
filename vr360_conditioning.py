"""One atomic cache entry for the last successful text encode."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


class PromptCache:
    def __init__(self, root, graph, directories, comfy):
        self.path = root / "last.bin"
        inputs = graph["clip"]["inputs"]
        encoder = Path(directories["text_encoders"]) / inputs["clip_name"]
        stat = encoder.stat()
        # External textual inversions have their own dependencies. Encode them per job.
        self.enabled = "embedding:" not in graph["7"]["inputs"]["text"].lower()
        signature = [graph, str(encoder.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        for name in ("nodes.py", "comfy/sd.py", "comfy/text_encoders/lt.py",
                     "comfy/text_encoders/gemma4.py", "comfy/text_encoders/spiece_tokenizer.py"):
            path = comfy / name
            if path.is_file():
                signature.append(sha256(path.read_bytes()).hexdigest())
        self.key = sha256(json.dumps(signature, sort_keys=True).encode()).digest()

    def restore(self, destination):
        if not self.enabled:
            return False
        try:
            with self.path.open("rb") as stream:
                if stream.read(32) != self.key:
                    return False
                checksum = stream.read(32)
                data = stream.read()
        except FileNotFoundError:
            return False
        if not data or sha256(data).digest() != checksum:
            return False
        self._publish(destination, data)
        return True

    def store(self, source):
        if self.enabled:
            data = source.read_bytes()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._publish(self.path, self.key + sha256(data).digest() + data)

    @staticmethod
    def _publish(destination, data):
        path = None
        try:
            with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
                path = Path(temp.name)
                temp.write(data)
            path.replace(destination)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
