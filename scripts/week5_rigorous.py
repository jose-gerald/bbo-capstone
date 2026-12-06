"""Chronological model checks and reproducible acquisition for Week 5."""

from math import erf, pi
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
KERNELS = ("rbf", "matern32")
HYPERPARAMETER_TRIALS = 256
REPLAY_CANDIDATES = 2048
FINAL_CANDIDATES = 16384
LOCAL_RADIUS = 0.20


def kernel(a, b, lengthscales, kind):
    distance = np.sqrt(np.sum(((a[:, None, :] - b[None, :, :]) / lengthscales) ** 2, axis=2))
    if kind == "rbf":
        return np.exp(-0.5 * distance**2)
    if kind == "matern32":
        scaled = np.sqrt(3.0) * distance
        return (1.0 + scaled) * np.exp(-scaled)
    raise ValueError(f"Unknown kernel: {kind}")


def fit_gp(x, y, kind, seed):
    """Fit normalization and hyperparameters using only the supplied training set."""
    mean = float(np.mean(y))
    scale = float(np.std(y))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("GP requires non-constant finite training outputs")
    normalized = (y - mean) / scale
    rng = np.random.default_rng(seed)
    best = None
    eye = np.eye(len(x))
    for _ in range(HYPERPARAMETER_TRIALS):
        lengthscales = np.exp(rng.uniform(np.log(0.05), np.log(3.0), x.shape[1]))
        noise = float(np.exp(rng.uniform(np.log(1e-6), np.log(0.5))))
        try:
            chol = np.linalg.cholesky(kernel(x, x, lengthscales, kind) + noise * eye)
        except np.linalg.LinAlgError:
            continue
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, normalized))
        loss = float(0.5 * normalized @ alpha + np.log(np.diag(chol)).sum())
        if best is None or loss < best[0]:
            best = (loss, lengthscales, noise, chol, alpha)
    if best is None:
        raise np.linalg.LinAlgError(f"No valid GP covariance for {kind}")
    return {
        "x": x, "mean": mean, "scale": scale, "kind": kind,
        "lengthscales": best[1], "noise": best[2], "chol": best[3], "alpha": best[4],
    }


def predict_gp(model, points):
    means = []
    deviations = []
    for start in range(0, len(points), 2048):
        chunk = points[start:start + 2048]
        cross = kernel(chunk, model["x"], model["lengthscales"], model["kind"])
        projection = np.linalg.solve(model["chol"], cross.T)
        variance = np.maximum(1.0 - np.sum(projection**2, axis=0), 0.0)
        means.append(model["mean"] + model["scale"] * (cross @ model["alpha"]))
        deviations.append(model["scale"] * np.sqrt(variance))
    return np.concatenate(means), np.concatenate(deviations)


def fit_model(x, y, specification, seed):
    log_output = specification.startswith("log_")
    if log_output and np.any(y <= 0):
        raise ValueError("Log-output GP requires strictly positive training outputs")
    kind = specification[4:] if log_output else specification
    model = fit_gp(x, np.log(y) if log_output else y, kind, seed)
    model["log_output"] = log_output
    return model


def posterior(model, points, best):
    mean, sd = predict_gp(model, points)
    if not model["log_output"]:
        return mean, sd, acquisition(mean, sd, best)
    if best <= 0:
        raise ValueError("Log-output EI requires a positive incumbent")
    with np.errstate(over="raise", invalid="raise"):
        expected = np.exp(mean + 0.5 * sd**2)
        variance = np.expm1(sd**2) * np.exp(2 * mean + sd**2)
        upper = np.exp(mean + 2.0 * sd)
    positive = sd > 0
    z1 = np.zeros_like(mean)
    z0 = np.zeros_like(mean)
    z1[positive] = (mean[positive] + sd[positive] ** 2 - np.log(best)) / sd[positive]
    z0[positive] = (mean[positive] - np.log(best)) / sd[positive]
    cdf1 = 0.5 * (1.0 + np.fromiter((erf(v / np.sqrt(2.0)) for v in z1), float, count=len(z1)))
    cdf0 = 0.5 * (1.0 + np.fromiter((erf(v / np.sqrt(2.0)) for v in z0), float, count=len(z0)))
    improvement = np.maximum(expected - best, 0.0)
    improvement[positive] = expected[positive] * cdf1[positive] - best * cdf0[positive]
    return expected, np.sqrt(np.maximum(variance, 0.0)), {
        "EI": np.maximum(improvement, 0.0), "UCB": upper, "mean": expected,
    }


def ridge_predict(x, y, points):
    """Fixed-penalty linear baseline, with intercept and training-only scaling."""
    mean = float(np.mean(y))
    scale = float(np.std(y))
    if scale == 0:
        return np.full(len(points), mean)
    design = np.column_stack((np.ones(len(x)), x))
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ ((y - mean) / scale))
    return mean + scale * (np.column_stack((np.ones(len(points)), points)) @ weights)


def candidate_pool(x, y, count, seed):
    """Equal numbers of global uniform and clipped local samples."""
    rng = np.random.default_rng(seed)
    global_points = rng.random((count // 2, x.shape[1]))
    best = x[np.argmax(y)]
    local_points = np.clip(best + rng.normal(0.0, 0.10, (count - len(global_points), x.shape[1])), 0, 1)
    return np.vstack((global_points, local_points))


def acquisition(mean, sd, best):
    """Expected improvement and UCB for maximization in the raw output scale."""
    difference = mean - best
    positive = sd > 0
    z = np.zeros_like(mean)
    z[positive] = difference[positive] / sd[positive]
    cdf = 0.5 * (1.0 + np.fromiter((erf(v / np.sqrt(2.0)) for v in z), float, count=len(z)))
    density = np.exp(-0.5 * z**2) / np.sqrt(2.0 * pi)
    improvement = np.maximum(difference, 0.0)
    improvement[positive] = difference[positive] * cdf[positive] + sd[positive] * density[positive]
    return {"EI": np.maximum(improvement, 0.0), "UCB": mean + 2.0 * sd, "mean": mean}


def replay(x, y, function_id):
    """Predict the four historic queries with each fold fitted only to preceding data."""
    specifications = KERNELS + (("log_rbf", "log_matern32") if function_id == 5 else ())
    errors = {name: [] for name in ("mean", "ridge", *specifications)}
    ranks = {kind: {name: [] for name in ("EI", "UCB", "mean", "local_EI")} for kind in specifications}
    regrets = {kind: {name: [] for name in ("EI", "UCB", "mean", "local_EI")} for kind in specifications}
    for fold, heldout in enumerate(range(len(y) - 4, len(y))):
        train_x, train_y = x[:heldout], y[:heldout]
        test = x[heldout:heldout + 1]
        truth = y[heldout]
        predictions = {
            "mean": float(np.mean(train_y)),
            "ridge": float(ridge_predict(train_x, train_y, test)[0]),
        }
        pool = np.vstack((candidate_pool(train_x, train_y, REPLAY_CANDIDATES, 7000 + 100 * function_id + fold), test))
        for kind_id, kind in enumerate(specifications):
            model = fit_model(train_x, train_y, kind, 1000 + 100 * function_id + 10 * fold + kind_id)
            mean, _, scores = posterior(model, pool, np.max(train_y))
            predictions[kind] = float(mean[-1])
            for name, score in scores.items():
                ranks[kind][name].append(float(np.mean(score[:-1] <= score[-1])))
            best_x = train_x[np.argmax(train_y)]
            local_pool = np.linalg.norm(pool[:-1] - best_x, axis=1) <= LOCAL_RADIUS
            test_is_local = np.linalg.norm(test[0] - best_x) <= LOCAL_RADIUS
            if test_is_local and np.any(local_pool):
                ranks[kind]["local_EI"].append(float(np.mean(scores["EI"][:-1][local_pool] <= scores["EI"][-1])))
            else:
                ranks[kind]["local_EI"].append(None)
            # Future logged queries form a hindsight candidate set, not a policy rollout.
            _, _, logged_scores = posterior(model, x[heldout:], np.max(train_y))
            for name, score in logged_scores.items():
                regrets[kind][name].append(float(np.max(y[heldout:]) - y[heldout + np.argmax(score)]))
            local_logged = np.linalg.norm(x[heldout:] - best_x, axis=1) <= LOCAL_RADIUS
            if np.any(local_logged):
                local_score = np.where(local_logged, logged_scores["EI"], -np.inf)
                regrets[kind]["local_EI"].append(float(np.max(y[heldout:]) - y[heldout + np.argmax(local_score)]))
            else:
                regrets[kind]["local_EI"].append(None)
        for name, prediction in predictions.items():
            errors[name].append(float(prediction - truth))
    rmse = {name: float(np.sqrt(np.mean(np.square(values)))) for name, values in errors.items()}
    return rmse, ranks, regrets


def run_function(function_id):
    folder = ROOT / "week_5" / f"function_{function_id}"
    x = np.load(folder / "inputs.npy")
    y = np.load(folder / "outputs.npy").reshape(-1)
    if x.ndim != 2 or len(x) != len(y) or len(y) <= 4 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid dataset for function {function_id}")
    if np.any((x < 0) | (x > 1)):
        raise ValueError(f"Function {function_id} contains inputs outside [0, 1]")
    rmse, ranks, regrets = replay(x, y, function_id)
    specifications = tuple(kind for kind in rmse if kind not in ("mean", "ridge"))
    selected = min(specifications, key=lambda kind: (rmse[kind], kind))
    model = fit_model(x, y, selected, 9000 + function_id)
    pool = np.round(candidate_pool(x, y, FINAL_CANDIDATES, 10000 + function_id), 6)
    # Exclude points already observed, including after six-decimal submission rounding.
    valid = ~np.any(np.all(pool[:, None, :] == np.round(x, 6)[None, :, :], axis=2), axis=1)
    pool = pool[valid]
    if not len(pool):
        raise ValueError(f"No new candidate for function {function_id}")
    mean, sd, scores = posterior(model, pool, np.max(y))
    local = np.linalg.norm(pool - x[np.argmax(y)], axis=1) <= LOCAL_RADIUS
    if not np.any(local):
        raise ValueError(f"No candidate within local radius for function {function_id}")
    scores["local_EI"] = np.where(local, scores["EI"], -np.inf)
    choices = {}
    for name, score in scores.items():
        index = int(np.argmax(score))
        choices[name] = {
            "x": pool[index].tolist(), "mean": float(mean[index]),
            "sd": float(sd[index]), "score": float(score[index]),
            "ei": float(scores["EI"][index]),
            "distance": float(np.min(np.linalg.norm(x - pool[index], axis=1))),
            "distance_to_best": float(np.linalg.norm(x[np.argmax(y)] - pool[index])),
        }
    return {
        "function": function_id, "n": len(y), "best": float(np.max(y)),
        "best_x": x[np.argmax(y)].tolist(), "latest": float(y[-1]),
        "rmse": rmse, "kernel": selected, "ranks": ranks[selected],
        "logged_regrets": regrets[selected],
        "noise": model["noise"], "choices": choices,
    }


def print_report(result):
    print(f"\nFunction {result['function']} (n={result['n']})")
    print(f"Latest = {result['latest']:.8g}; best = {result['best']:.8g} at {result['best_x']}")
    print("Four chronological held-out RMSE:", ", ".join(f"{k}={v:.6g}" for k, v in result["rmse"].items()))
    print(f"Selected GP kernel: {result['kernel']}; fitted normalized noise variance = {result['noise']:.3g}")
    print("Historical query acquisition percentiles (not policy returns):")
    for name, values in result["ranks"].items():
        print(f"  {name}: " + ", ".join("n/a" if v is None else f"{v:.2f}" for v in values))
    print("Hindsight logged-candidate regret (not policy returns):")
    for name, values in result["logged_regrets"].items():
        print(f"  {name}: " + ", ".join("n/a" if v is None else f"{v:.6g}" for v in values))
    for name, choice in result["choices"].items():
        query = "-".join(f"{v:.6f}" for v in choice["x"])
        print(f"  {name}: {query}; predicted mean={choice['mean']:.6g}, latent sd={choice['sd']:.6g}, EI={choice['ei']:.6g}, nearest={choice['distance']:.4f}, from best={choice['distance_to_best']:.4f}")


if __name__ == "__main__":
    for function in range(1, 9):
        print_report(run_function(function))
