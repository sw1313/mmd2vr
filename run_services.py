"""Run the WebUI and the conversion worker in one container."""

import signal
import subprocess
import sys
import time
from pathlib import Path


def main():
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    children = []
    try:
        for entrypoint in ("engine.py", "app.py"):
            if stopping:
                return 0
            process = subprocess.Popen(
                [sys.executable, "-u", entrypoint], cwd=Path(__file__).resolve().parent
            )
            children.append((entrypoint, process))

        while not stopping:
            for entrypoint, process in children:
                status = process.poll()
                if status is not None:
                    print(f"{entrypoint} exited unexpectedly with status {status}", file=sys.stderr)
                    return 1
            time.sleep(0.25)
        return 0
    finally:
        for _, process in children:
            process.terminate()
        deadline = time.monotonic() + 8
        for _, process in children:
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    sys.exit(main())
