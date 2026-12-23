"""Compare Cholesky and conjugate-gradient ridge solutions and conditioning."""

from __future__ import annotations

import inspect

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import cg
from sklearn.preprocessing import StandardScaler

from common import PROCESSED_DIR, RESULTS_DIR, read_matrix, require_file, timed_step

LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def run_cg(matrix: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, int]:
    """Use SciPy's compatible CG tolerance parameter across supported versions."""
    parameters = inspect.signature(cg).parameters
    if "rtol" in parameters:
        return cg(matrix, target, rtol=1e-9, atol=0.0, maxiter=max(100, 10 * len(target)))
    return cg(matrix, target, tol=1e-9, maxiter=max(100, 10 * len(target)))


def main() -> None:
    with timed_step("ridge solver comparison"):
        for name in ("poster_features.csv", "movies.csv"):
            require_file(PROCESSED_DIR / name, name)
        matrix_data = read_matrix()
        user_ids = matrix_data["user_ids"].astype(str)
        movie_keys = matrix_data["movie_keys"].astype(str)
        ratings = matrix_data["ratings"].astype(float)
        observed = matrix_data["observed"].astype(bool)
        poster = pd.read_csv(PROCESSED_DIR / "poster_features.csv").set_index("movie_key").reindex(movie_keys).fillna(0)
        features = StandardScaler().fit_transform(poster.to_numpy(dtype=float))
        design = np.column_stack((np.ones(features.shape[0]), features))
        coefficients = np.zeros((len(user_ids), len(LAMBDAS), design.shape[1]), dtype=float)
        reports: list[dict[str, float | int]] = []
        for lambda_index, value in enumerate(LAMBDAS):
            conditions: list[float] = []
            chol_residuals: list[float] = []
            cg_residuals: list[float] = []
            cg_failures = 0
            for user in range(len(user_ids)):
                indices = np.flatnonzero(observed[user])
                if not len(indices):
                    continue
                x = design[indices]
                y = ratings[user, indices]
                system = x.T @ x + value * np.eye(x.shape[1])
                rhs = x.T @ y
                factor = cho_factor(system, lower=True, check_finite=True)
                chol_solution = cho_solve(factor, rhs, check_finite=True)
                cg_solution, info = run_cg(system, rhs)
                if info != 0:
                    cg_failures += 1
                coefficients[user, lambda_index] = chol_solution
                conditions.append(float(np.linalg.cond(system)))
                scale = max(float(np.linalg.norm(rhs)), 1.0)
                chol_residuals.append(float(np.linalg.norm(system @ chol_solution - rhs) / scale))
                cg_residuals.append(float(np.linalg.norm(system @ cg_solution - rhs) / scale))
            reports.append({
                "lambda": value,
                "condition_number_median": float(np.median(conditions)),
                "condition_number_max": float(np.max(conditions)),
                "cholesky_residual_median": float(np.median(chol_residuals)),
                "cg_residual_median": float(np.median(cg_residuals)),
                "cg_nonconverged_users": cg_failures,
            })
        report = pd.DataFrame(reports)
        report.to_csv(RESULTS_DIR / "ridge_solver_comparison.csv", index=False)
        np.savez_compressed(
            PROCESSED_DIR / "ridge_coefficients.npz",
            user_ids=user_ids.astype("U"), lambdas=np.asarray(LAMBDAS), coefficients=coefficients,
        )
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(report["lambda"], report["condition_number_median"], marker="o", label="Median")
        axes[0].plot(report["lambda"], report["condition_number_max"], marker="s", label="Maximum")
        axes[0].set(xscale="log", yscale="log", xlabel="Ridge lambda", ylabel="Condition number", title="Normal-equation conditioning")
        axes[0].legend()
        axes[1].plot(report["lambda"], report["cholesky_residual_median"], marker="o", label="Cholesky")
        axes[1].plot(report["lambda"], report["cg_residual_median"], marker="s", label="Conjugate gradient")
        axes[1].set(xscale="log", yscale="log", xlabel="Ridge lambda", ylabel="Median relative residual", title="Solver residuals")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "ridge_solver_diagnostics.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
