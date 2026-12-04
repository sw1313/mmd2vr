"""Measure whether nearby distilled denoising calls are predictable on actual outpaint latents."""

from math import prod


def monitor(guider, video_shape):
    predict = guider.predict_noise
    prior = []
    report = []
    # A SyFe stage has two equally sized guides appended after its noisy video frames.
    batch, _, total, _, _ = video_shape
    video_elements = prod(video_shape[1:])
    generated = total // 3

    def probe(candidate):
        video = candidate[..., :video_elements].reshape(video_shape)
        return video[0, ::4, :generated, ::2, ::2].detach().float().cpu()

    def run(x, timestep, model_options, seed):
        result = predict(x, timestep, model_options, seed)
        if (batch != 1 or total % 3 or x.ndim != 3 or x.shape[-1] <= video_elements
                or x.shape != result.shape or timestep.numel() != 1 or guider.cfg != 1.0):
            return result
        value = float(timestep.item())
        current_x = probe(x)
        current_y = probe(result)
        encountered = {"call": len(report) + 1, "sigma": value, "samples": current_y.numel()}
        scale = max(float(current_y.abs().mean()), 1e-6)
        if prior:
            prev_sigma, prev_x, prev_y = prior[-1]
            encountered.update(
                input_change=float((current_x - prev_x).abs().mean()) / max(float(current_x.abs().mean()), 1e-6),
                hold=float((current_y - prev_y).abs().mean()) / scale,
                reuse_residual=float((current_y - (current_x + prev_y - prev_x)).abs().mean()) / scale,
            )
            if len(prior) == 2:
                old_sigma, _, old_y = prior[0]
                spacing = prev_sigma - old_sigma
                if abs(spacing) > 1e-6:
                    step_ratio = min(2., max(0., (value - prev_sigma) / spacing))
                    extrapolated = prev_y + (prev_y - old_y) * step_ratio
                    encountered["linear_extrapolation"] = float((current_y - extrapolated).abs().mean()) / scale
        prior.append((value, current_x, current_y))
        if len(prior) > 2:
            prior.pop(0)
        report.append(encountered)
        return result

    return run, report
