"""Reproducible Week 12 review using chronological Week 11 observations."""

from pathlib import Path

import numpy as np

from week5_rigorous import (
    FINAL_CANDIDATES,
    LOCAL_RADIUS,
    candidate_pool,
    fit_model,
    posterior,
    replay,
)


ROOT = Path(__file__).resolve().parent.parent
DIMENSIONS = (2, 2, 3, 4, 4, 5, 6, 8)


def load_data(function_id):
    if function_id not in range(1, 9):
        raise ValueError(f"Unknown function: {function_id}")
    folder = ROOT / "week_12" / f"function_{function_id}"
    x = np.load(folder / "inputs.npy")
    y = np.load(folder / "outputs.npy").reshape(-1)
    if (
        x.ndim != 2
        or x.shape != (len(y), DIMENSIONS[function_id - 1])
        or len(y) <= 4
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any((x < 0) | (x > 1))
    ):
        raise ValueError(f"Invalid Week 12 dataset for function {function_id}")
    return x, y


def review(function_id, candidate):
    x, y = load_data(function_id)
    candidate = np.asarray(candidate, dtype=float)
    if candidate.shape != (x.shape[1],) or not np.isfinite(candidate).all():
        raise ValueError(f"Invalid candidate for function {function_id}")
    if np.any((candidate < 0) | (candidate > 1)):
        raise ValueError(f"Candidate for function {function_id} is outside [0, 1]")
    if np.any(np.all(np.round(x, 6) == np.round(candidate, 6), axis=1)):
        raise ValueError(f"Candidate for function {function_id} has already been observed")

    rmse, _, _ = replay(x, y, function_id)
    selected = min(
        (name for name in rmse if name not in ("mean", "ridge")),
        key=lambda name: (rmse[name], name),
    )
    model = fit_model(x, y, selected, 79000 + function_id)
    pool = np.round(candidate_pool(x, y, FINAL_CANDIDATES, 80000 + function_id), 6)
    pool = pool[
        ~np.any(np.all(pool[:, None, :] == np.round(x, 6)[None, :, :], axis=2), axis=1)
    ]
    local = np.linalg.norm(pool - x[np.argmax(y)], axis=1) <= LOCAL_RADIUS
    if not len(pool) or not np.any(local):
        raise ValueError(f"No valid local candidate for function {function_id}")
    means, sds, scores = posterior(model, pool, np.max(y))
    local_score = np.where(local, scores["EI"], -np.inf)
    index = int(np.argmax(local_score))
    candidate_mean, candidate_sd, candidate_scores = posterior(model, candidate[None, :], np.max(y))
    return {
        "function": function_id,
        "x": x,
        "y": y,
        "rmse": rmse,
        "selected": selected,
        "noise": model["noise"],
        "candidate": candidate,
        "candidate_mean": float(candidate_mean[0]),
        "candidate_sd": float(candidate_sd[0]),
        "candidate_ei": float(candidate_scores["EI"][0]),
        "local_candidate": pool[index],
        "local_mean": float(means[index]),
        "local_sd": float(sds[index]),
        "local_ei": float(scores["EI"][index]),
    }


def print_review(result):
    x, y = result["x"], result["y"]
    best = int(np.argmax(y))
    print(f"Function {result['function']} - {len(y)} observations")
    for i, (point, value) in enumerate(zip(x, y), 1):
        print(f"Observation {i:2d}: Input = {point}, Output = {value:.16e}")
    print(f"Latest = {y[-1]:.12g}; best = {y[best]:.12g} at {x[best]}")
    print("Last four chronological held-out RMSE: " +
          ", ".join(f"{name}={value:.6g}" for name, value in result["rmse"].items()))
    print(f"Selected model = {result['selected']}; normalized noise variance = {result['noise']:.3g}")
    print(f"Proposed query = {result['candidate']}; predicted mean = {result['candidate_mean']:.6g}, "
          f"latent sd = {result['candidate_sd']:.6g}, EI = {result['candidate_ei']:.6g}")
    print(f"Sampled local EI maximum = {result['local_candidate']}; "
          f"predicted mean = {result['local_mean']:.6g}, latent sd = {result['local_sd']:.6g}, "
          f"EI = {result['local_ei']:.6g}")
