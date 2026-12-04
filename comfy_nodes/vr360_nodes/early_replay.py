"""Test fewer denoiser evaluations without changing Euler Ancestral's update schedule."""


DISTILLED_SIGMAS = (1.0, .99375, .9875, .98125, .975, .909375, .725, .421875, 0.)


def replay_early(guider, sampler, sigmas, reuse_count):
    name = sampler.sampler_function.__name__
    schedule = tuple(sigmas.detach().cpu().tolist())
    if (not 1 <= reuse_count <= 3 or guider.cfg != 1.0
            or name not in ("sample_euler_ancestral", "sample_euler_ancestral_RF")
            or len(schedule) != len(DISTILLED_SIGMAS)
            or any(abs(a - b) > 1e-6 for a, b in zip(schedule, DISTILLED_SIGMAS, strict=True))):
        raise ValueError("Early replay requires the native eight-step LTX-2.5 Euler Ancestral schedule at CFG 1")

    predict = guider.predict_noise
    first = None
    calls = []

    def run(x, timestep, model_options, seed):
        nonlocal first
        step = len(calls)
        sigma = float(timestep.item())
        if step >= len(schedule) - 1 or abs(sigma - schedule[step]) > 1e-6:
            raise ValueError("Unexpected denoiser schedule in the early replay experiment")
        use_cache = 0 < step <= reuse_count
        calls.append({"step": step + 1, "sigma": sigma, "cached": use_cache})
        if use_cache:
            return first.clone()
        result = predict(x, timestep, model_options, seed)
        if step == 0:
            first = result.detach().clone()
        elif step > reuse_count:
            first = None
        return result

    return run, calls
