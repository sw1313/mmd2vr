"""Choose the conditioning direction for a shot's first LTX window."""

from math import ceil
from statistics import median
import subprocess


def opening_order(opts, start):
    if start or opts.get("outpaint_model") == "h3" or not opts.get("split_shots", True):
        return "正序"
    return opts.get("generation_order", "正序")


def has_late_reference(frames, ids, people, observe):
    """Only reverse when clipped opening actors gain a reliable head and shoulders."""
    distinct = list(dict.fromkeys(ids))
    if len(distinct) < 17:
        return False
    first_indices = {frame_id: i for i, frame_id in reversed(list(enumerate(ids)))}
    last = len(distinct) - 1

    def sample(fraction):
        return first_indices[distinct[round(last * fraction)]]

    early = [sample(fraction) for fraction in (0, 0.08, 0.16)]
    counts = []
    for i in early:
        boxes = people(i)
        if not boxes or any(box[1] > max(4, 0.03 * frames[i].shape[0]) for box in boxes):
            return False
        counts.append(len(boxes))
    needed = ceil(median(counts) / 2)

    def ready(i):
        image = frames[i]
        height, width = image.shape[:2]
        visible = 0
        for box in people(i):
            pose = observe(ids[i], image, box)
            points = pose.points[[0, 5, 6]]
            x, y = points.T
            if (pose.confidence[[0, 5, 6]].min() >= 0.35
                    and (x >= 0).all() and (x < width).all()
                    and (y > 0.02 * height).all() and (y < height).all()):
                visible += 1
                if visible >= needed:
                    return True
        return False

    return ready(sample(1.0)) and any(ready(sample(fraction)) for fraction in (0.96, 0.92, 0.88))


def reverse_guide(path, lossless):
    reversed_path = path.with_name(path.stem + "-reverse.mkv")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "2", "-i", str(path),
         "-an", "-vf", "reverse", *lossless, str(reversed_path)],
        check=True,
    )
    reversed_path.replace(path)
