"""Fit PCHIP and cubic-spline rating curves on common release-year grids."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator

from common import PROCESSED_DIR, RESULTS_DIR, require_file, timed_step


def make_curve(years: np.ndarray, ratings: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit both spline variants, using a constant curve when only one bin exists."""
    if len(years) == 1:
        return np.full_like(grid, ratings[0], dtype=float), np.full_like(grid, ratings[0], dtype=float)
    pchip = PchipInterpolator(years, ratings, extrapolate=True)(grid)
    cubic = CubicSpline(years, ratings, extrapolate=True)(grid)
    return np.asarray(pchip), np.asarray(cubic)


def main() -> None:
    with timed_step("year spline profiles"):
        require_file(PROCESSED_DIR / "ratings_long.csv", "prepared rating records")
        require_file(PROCESSED_DIR / "movies.csv", "prepared movie metadata")
        ratings = pd.read_csv(PROCESSED_DIR / "ratings_long.csv")
        movies = pd.read_csv(PROCESSED_DIR / "movies.csv")
        ratings = ratings.merge(movies[["movie_key", "year"]], on="movie_key", how="left")
        ratings["year"] = pd.to_numeric(ratings["year"], errors="coerce")
        ratings = ratings.dropna(subset=["year"])
        if ratings.empty:
            raise ValueError("No valid release years are available for spline profiles.")
        minimum = int(np.floor(ratings["year"].min() / 5) * 5)
        maximum = int(np.ceil(ratings["year"].max() / 5) * 5)
        grid = np.arange(minimum, maximum + 1, dtype=float)
        output: list[dict[str, object]] = []
        for user_id, group in ratings.groupby("user_id", sort=True):
            group = group.copy()
            group["year_bin"] = (np.floor(group["year"] / 5) * 5).astype(int)
            means = group.groupby("year_bin", sort=True)["rating"].mean()
            years = means.index.to_numpy(dtype=float)
            values = means.to_numpy(dtype=float)
            pchip, cubic = make_curve(years, values, grid)
            for year, pchip_value, cubic_value in zip(grid, pchip, cubic):
                output.append({"user_id": user_id, "year": int(year), "pchip": float(pchip_value), "cubic": float(cubic_value)})
        curves = pd.DataFrame(output)
        curves.to_csv(PROCESSED_DIR / "spline_features.csv", index=False)
        user_errors = curves.assign(error=lambda frame: np.abs(frame["pchip"] - frame["cubic"])).groupby("user_id")["error"].mean()
        pd.DataFrame([{"user_count": int(user_errors.size), "mean_absolute_difference": float(user_errors.mean()),
                       "median_absolute_difference": float(user_errors.median())}]).to_csv(RESULTS_DIR / "spline_comparison.csv", index=False)
        average_curves = curves.groupby("year", sort=True)[["pchip", "cubic"]].mean()
        fig, axis = plt.subplots(figsize=(8, 4.5))
        axis.plot(average_curves.index, average_curves["pchip"], label="PCHIP")
        axis.plot(average_curves.index, average_curves["cubic"], label="Cubic spline", linestyle="--")
        axis.set(xlabel="Release year", ylabel="Average rating", title="Mean user taste curves")
        axis.legend()
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "spline_curve_comparison.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
