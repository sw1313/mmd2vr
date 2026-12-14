"""Track trusted background across overlapping LTX windows within one shot."""

import time

import cv2 as cv
import numpy as np


def session(path, cuda):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        import torch  # noqa: F401  Load CUDA libraries before ORT

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {
                    "use_tf32": 0,
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
        )
    model = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    print("VR360 空景", path.name, model.get_providers()[0], flush=True)
    return model


class Detector:
    def __init__(self, root, cuda):
        self.net = session(root / "person.onnx", cuda)

    def find(self, im, threshold=0.16, tiles=True):
        h, w = im.shape[:2]
        patches = [(0, 0, w, h)]
        if tiles:
            patches += [
                (x, y, w // 2, h // 2) for y in [0, h // 2] for x in [0, w // 4, w // 2]
            ]
        boxes = []
        scores = []
        for x, y, a, b in patches:
            inp = cv.resize(im[y : y + b, x : x + a], (640, 544))
            out = self.net.run(
                None, {"images": cv.dnn.blobFromImage(inp, 1 / 255.0, swapRB=True)}
            )[0][0]
            for cx, cy, bw, bh, sc in out.T[out[4] >= threshold]:
                q = np.array(
                    [
                        (cx - bw / 2) * a / 640,
                        (cy - bh / 2) * b / 544,
                        bw * a / 640,
                        bh * b / 544,
                    ]
                )
                if min(q[2:]) < 8:
                    continue
                if a < w and (
                    q[0] < 3 or q[1] < 3 or q[0] + q[2] > a - 3 or q[1] + q[3] > b - 3
                ):
                    continue
                q[:2] += (x, y)
                boxes.append(np.rint(q).astype(int).tolist())
                scores.append(float(sc))
        return [
            boxes[j] + [round(scores[j], 3)]
            for j in np.asarray(cv.dnn.NMSBoxes(boxes, scores, threshold, 0.45)).ravel()
        ]


def actor_fn(root, cuda):
    ort = session(root / "isnetis.onnx", cuda)
    size = ort.get_inputs()[0].shape[-1]

    def seg(im):
        h, w = im.shape[:2]
        sc = min(size / w, size / h)
        a, b = round(sc * w), round(sc * h)
        y = (size - b) // 2
        x = (size - a) // 2
        inp = np.zeros((size, size, 3), np.float32)
        inp[y : y + b, x : x + a] = cv.resize(im[:, :, ::-1], (a, b)) / 255.0
        out = ort.run(
            None, {"img": np.ascontiguousarray(inp.transpose(2, 0, 1)[None])}
        )[0][0, 0]
        return cv.resize(out[y : y + b, x : x + a], (w, h))

    return seg


def dil(m, n):
    return (
        cv.dilate(
            m.astype("uint8"),
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1)),
        )
        > 0
    )


def registered(src, fg, inside):
    g = [cv.cvtColor(x, cv.COLOR_BGR2GRAY) for x in src]
    h, w = g[0].shape
    mat = [np.eye(3)]
    stats = []
    for a, b, m1, m2 in zip(g, g[1:], fg, fg[1:]):
        valid = inside & ~m1
        pts = cv.goodFeaturesToTrack(
            a, 350, 0.004, 6, mask=valid.astype("uint8"), blockSize=5
        )
        step = None
        count = 0
        err = 1000
        if pts is not None and len(pts) >= 6:
            opt = {"winSize": (19, 19), "maxLevel": 2}
            p, ok, e = cv.calcOpticalFlowPyrLK(a, b, pts, None, **opt)
            q, back, _ = cv.calcOpticalFlowPyrLK(b, a, p, None, **opt)
            x, y = np.rint(p[:, 0]).astype(int).T
            valid = (
                ((ok & back).ravel() > 0)
                & (np.linalg.norm((q - pts)[:, 0], axis=1) < 1.0)
                & (e.ravel() < 18)
                & (inside & ~m2)[y.clip(0, h - 1), x.clip(0, w - 1)]
            )
            if valid.sum() >= 6:
                u = pts[valid, 0]
                v = p[valid, 0]
                tr, k = cv.estimateAffinePartial2D(u, v, ransacReprojThreshold=2.4)
                if tr is not None:
                    i = k.ravel() > 0
                    count = int(i.sum())
                    err = float(
                        np.median(
                            np.linalg.norm(u[i] @ tr[:, :2].T + tr[:, 2] - v[i], axis=1)
                        )
                    )
                    if (
                        count >= 6
                        and np.linalg.norm(np.ptp(u[i], axis=0)) > 62
                        and 0.92 < np.linalg.det(tr[:, :2]) < 1.09
                    ):
                        step = np.vstack((tr, [0, 0, 1]))
        mat.append((step if step is not None else np.eye(3)) @ mat[-1])
        stats.append((count, round(err, 2), int(step is not None)))
    return mat, stats


def source_masks(src, known, seg):
    y, x = np.where(known)
    rect = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    masks = {}
    for j in sorted(set(range(0, len(src), 4)) | {len(src) - 1}):
        inp = src[j].copy()
        inp[~known] = 0
        m = np.zeros_like(known)
        m[rect] = seg(inp[rect]) > 0.16
        masks[j] = m & known
    allm = []
    for j in range(len(src)):
        a = j // 4 * 4
        b = min(a + 4, len(src) - 1)
        if a == b or a == j:
            mask = masks[a]
        else:
            f = (j - a) / (b - a)

            # Interpolate the silhouette instead of freezing the union of a moving leg over four frames.
            def sdf(m):
                return cv.distanceTransform(
                    m.astype("uint8"), cv.DIST_L2, 3
                ) - cv.distanceTransform((~m).astype("uint8"), cv.DIST_L2, 3)

            if masks[a].any() and masks[b].any():
                mask = (1 - f) * sdf(masks[a]) + f * sdf(masks[b]) >= -3
            else:
                mask = masks[a] | masks[b]
        allm.append(dil(mask, 6))
    return allm


def dist(mask):
    return cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 5)


def fade(v):
    a = np.clip(v, 0, 1)
    return a * a * (3 - 2 * a)


def complete_plate(rgb, cert):
    # Normalized multiscale fill for unobserved cells. Only reliable pixels carry sharp detail.
    good = cert > 0.7
    if not good.any():
        return rgb
    sampled = rgb[good]
    low, high = np.percentile(sampled, [8, 78], axis=0).astype("f")
    num = np.clip(rgb.astype("f"), low, high) * cert[:, :, None]
    den = cert.copy()
    layers = []
    while min(den.shape) >= 4:
        layers.append((num, den))
        num = cv.pyrDown(num)
        den = cv.pyrDown(den)
    out = np.broadcast_to(np.median(sampled, axis=0).astype("f"), num.shape).copy()
    for a, w in reversed(layers):
        out = cv.resize(out, w.shape[::-1], interpolation=cv.INTER_LINEAR)
        u = np.minimum(w * 1.6, 1)[:, :, None]
        out = out * (1 - u) + a * (u / np.maximum(w[:, :, None], 1e-5))
    tint = cv.GaussianBlur(out, (0, 0), 8)
    mix = fade((cert - 0.2) / 0.7)[:, :, None]
    return np.rint(tint * (1 - mix) + rgb * mix).clip(0, 255).astype("uint8")


def build(src, known, split, ref, prev, root, cuda):

    h, w = known.shape
    seg = actor_fn(root, cuda)
    fg = source_masks(src, known, seg)
    inn = dist(known)
    mat, stats = registered(src, fg, inn > 10)
    det = Detector(root, cuda)

    def warp(im, tr):
        return cv.warpAffine(im, tr[:2], (w, h), flags=cv.INTER_LINEAR)

    # Mosaic at last shared frame. Prefer nearby observations with clear foreground separation.
    atlas = np.zeros_like(src[0])
    best = np.zeros((h, w), "f")
    supports = np.zeros_like(best)
    for i, im in sorted(prev.items()):
        if any(not s[2] for s in stats[i:ref]):
            continue
        prob = seg(im)
        boxes = det.find(im, 0.13)
        forbidden = (prob > 0.08) | fg[i]
        # A cropped actor can be missed in a distorted panorama. Reject unreliable anchor frames.
        if np.sum(forbidden & (prob > 0.08) & fg[i]) < 0.22 * fg[i].sum():
            continue
        exits = fg[i] & (inn > 0) & (inn < 9)
        if exits.any():
            forbidden |= (dist(~exits) < dist(~known) * 1.07 + 9) & (~known)
        for x, y, b, c, s in boxes:
            x = max(x, 0)
            y = max(y, 0)
            if (
                known[y : y + c, x : x + b].mean() < 0.25
                and not known[min(h - 1, y + c // 2), min(w - 1, x + b // 2)]
            ):
                forbidden[y : y + c, x : x + b] = True
        conf = fade((dist(~forbidden) - 9) / 17)
        conf *= fade((cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f") - 4) / 10)
        tr = mat[ref] @ np.linalg.inv(mat[i])
        # Where the camera has genuinely seen the stage, prefer that RGB over generated candidates.
        real = (inn > 4) & ~forbidden
        frame = np.where(real[:, :, None], src[i], im)
        conf *= 1 + real.astype("f") * 3
        score = warp(conf, tr)
        supports += score > 0.62
        score *= np.exp(-abs(ref - i) / 30)
        upd = score > best
        atlas[upd] = warp(frame, tr)[upd]
        best[upd] = score[upd]
    cert = fade((best - 0.12) / 0.26) * fade(supports / 2.0)
    cert = np.minimum(cert, fade((dist(cert > 0.3) - 2) / 10))
    if not cert.any():
        return None
    atlas = complete_plate(atlas, cert)
    # Reserve actor exits using boundary arc and projected movement, including temporal margin.
    outer = ~known
    outside = dist(outer)
    rim = (inn > 0) & (inn < 9)
    # If an arc is occupied, allow motion to extend along a widening corridor.
    edge_weight = fade((outside - 4) / 20)
    anchors = np.empty((len(src) - split, h, w, 3), np.uint8)
    masks = np.empty(anchors.shape[:3], np.uint8)
    for i in range(split, len(src)):
        tr = mat[i] @ np.linalg.inv(mat[ref])
        view = cv.warpAffine(atlas, tr[:2], (w, h), borderMode=cv.BORDER_REFLECT_101)
        cm = warp(cert, tr)
        if any(not s[2] for s in stats[min(ref, i) : max(ref, i)]):
            cm *= 0
        occupied = fg[i] & rim
        d = dist(~occupied)
        allow = fade((d - outside * 1.004 - 1) / 13)
        a = edge_weight * cm * allow
        # Do not replace an unreliable plate with repeated border pixels.
        # Only coarse scene colour, never repeated legs, is present in the moving corridor.
        anchors[i - split] = view
        masks[i - split] = np.rint(255 * a)

    return (anchors, masks) if masks.any() else None


class ShotBackdrop:
    """Only keep the shared source tail and a few decoded anchors in chronological order."""

    def __init__(self, root, cuda, next_starts):
        self.root = root
        self.cuda = cuda
        self.next_starts = next_starts
        self.previous = None

    def capture_from(self, shot, start, count):
        if self.previous and self.previous[0] == (shot, start):
            return 0
        self.previous = None
        following = self.next_starts.get((shot, start))
        return (
            max(0, min(count - 25, following - start))
            if following is not None
            else count
        )

    def prepare(self, path, frames, known, reverse):
        if self.previous is None:
            return
        started = time.perf_counter()
        _, before, ref, anchors = self.previous
        self.previous = None
        data = build(
            before + frames, known, len(before), ref, anchors, self.root, self.cuda
        )
        if data is not None:
            seq = slice(None, None, -1 if reverse else 1)
            np.savez(path, img=data[0][seq], alpha=data[1][seq])
        print(
            f"VR360 同镜头空景 {path.stem} {'启用' if data is not None else '无可靠背景，跳过'} {time.perf_counter() - started:.2f}s",
            flush=True,
        )

    def remember(self, shot, start, frames, files):
        following = self.next_starts.get((shot, start))
        if following is None:
            return
        split = following - start
        first = max(0, min(len(files) - 25, split))
        anchors = {
            i - first: cv.imread(str(files[i]))
            for i in range(len(files) - 1, first - 1, -4)
        }
        if any(a is None for a in anchors.values()):
            raise ValueError("空景参考帧读取失败")
        self.previous = (
            (shot, following),
            frames[-(len(files) - first) :][: split - first],
            len(files) - first - 1,
            anchors,
        )
