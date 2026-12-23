"""Tune rating/content weight and calculate four-component twin similarities."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from common import (
    PROCESSED_DIR,
    SEED,
    rating_similarity_matrix,
    read_matrix,
    require_file,
    row_cosine_similarity,
    timed_step,
)


def _rating_profiles(raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    counts = mask.sum(axis=1)
    means = np.divide((raw * mask).sum(axis=1), counts, out=np.zeros(raw.shape[0]), where=counts > 0)
    return np.where(mask, raw - means[:, None], 0.0)


def _genre_vectors(mask: np.ndarray, ratings: np.ndarray, item_genres: list[list[int]], genre_count: int) -> np.ndarray:
    result = np.zeros((mask.shape[0], genre_count), dtype=float)
    for user in range(mask.shape[0]):
        for item in np.flatnonzero(mask[user]):
            genres = item_genres[item]
            if genres:
                result[user, genres] += max(float(ratings[user, item]), 0.0) / len(genres)
    totals = result.sum(axis=1, keepdims=True)
    return np.divide(result, totals, out=np.zeros_like(result), where=totals > 0)


def _poster_vectors(mask: np.ndarray, ratings: np.ndarray, item_features: np.ndarray) -> np.ndarray:
    result = np.zeros((mask.shape[0], item_features.shape[1]), dtype=float)
    for user in range(mask.shape[0]):
        indices = np.flatnonzero(mask[user])
        if indices.size:
            weights = np.maximum(ratings[user, indices], 0.0)
            if weights.sum() > 0:
                result[user] = np.average(item_features[indices], axis=0, weights=weights)
    return result


def _spline_vectors(mask: np.ndarray, ratings: np.ndarray, years: np.ndarray, grid: np.ndarray, bin_width: int = 5) -> np.ndarray:
    vectors = np.zeros((mask.shape[0], len(grid)), dtype=float)
    for user in range(mask.shape[0]):
        indices = np.flatnonzero(mask[user] & np.isfinite(years))
        if not len(indices):
            continue
        bins = (np.floor(years[indices] / bin_width) * bin_width).astype(int)
        frame = pd.DataFrame({"bin": bins, "rating": ratings[user, indices]})
        averages = frame.groupby("bin", sort=True)["rating"].mean()
        years_used = averages.index.to_numpy(dtype=float)
        values = averages.to_numpy(dtype=float)
        if len(years_used) == 1:
            vectors[user] = values[0]
        else:
            vectors[user] = PchipInterpolator(years_used, values, extrapolate=True)(grid)
    return vectors


def _components(mask: np.ndarray, ratings: np.ndarray, item_genres: list[list[int]], genre_count: int,
                item_features: np.ndarray, years: np.ndarray, grid: np.ndarray, shrinkage: float,
                bin_width: int = 5) -> tuple[np.ndarray, ...]:
    rating = rating_similarity_matrix(_rating_profiles(ratings, mask), mask, shrinkage=shrinkage)
    genre = row_cosine_similarity(_genre_vectors(mask, ratings, item_genres, genre_count))
    spline = row_cosine_similarity(_spline_vectors(mask, ratings, years, grid, bin_width=bin_width))
    poster = row_cosine_similarity(_poster_vectors(mask, ratings, item_features))
    return rating, genre, spline, poster


def _blend(components: tuple[np.ndarray, ...], alpha: float) -> np.ndarray:
    return alpha * components[0] + (1.0 - alpha) * (components[1] + components[2] + components[3]) / 3.0


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    upper = np.triu_indices_from(left, k=1)
    x, y = left[upper], right[upper]
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _golden_section(objective, low: float = 0.0, high: float = 1.0, iterations: int = 24) -> tuple[float, float]:
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    left = high - ratio * (high - low)
    right = low + ratio * (high - low)
    score_left, score_right = objective(left), objective(right)
    for _ in range(iterations):
        if score_left < score_right:
            low, left, score_left = left, right, score_right
            right = low + ratio * (high - low)
            score_right = objective(right)
        else:
            high, right, score_right = right, left, score_left
            left = high - ratio * (high - low)
            score_left = objective(left)
    optimum = (low + high) / 2.0
    return optimum, objective(optimum)


def main() -> None:
    with timed_step("twin similarity and weight tuning"):
        for name in ("movies.csv", "genre_features.csv", "poster_features.csv", "ratings_long.csv"):
            require_file(PROCESSED_DIR / name, name)
        matrix = read_matrix()
        user_ids = matrix["user_ids"].astype(str)
        movie_keys = matrix["movie_keys"].astype(str)
        raw = matrix["ratings"].astype(float)
        observed = matrix["observed"].astype(bool)
        movies = pd.read_csv(PROCESSED_DIR / "movies.csv")
        movies["genres"] = movies["genres"].fillna("[]")
        movies = movies.set_index("movie_key").reindex(movie_keys)
        genres = sorted({genre for value in movies["genres"] for genre in (json.loads(value) if value else [])})
        genre_index = {value: index for index, value in enumerate(genres)}
        item_genres = [[genre_index[g] for g in (json.loads(value) if value else [])] for value in movies["genres"]]
        poster_frame = pd.read_csv(PROCESSED_DIR / "poster_features.csv").set_index("movie_key").reindex(movie_keys).fillna(0)
        item_features = poster_frame.to_numpy(dtype=float)
        years = pd.to_numeric(movies["year"], errors="coerce").to_numpy(dtype=float)
        finite_years = years[np.isfinite(years)]
        if not len(finite_years):
            raise ValueError("No valid release years are available for similarity features.")
        grid = np.arange(np.floor(finite_years.min() / 5) * 5, np.ceil(finite_years.max() / 5) * 5 + 1, dtype=float)

        rng = np.random.default_rng(SEED)
        train_mask = np.zeros_like(observed)
        test_mask = np.zeros_like(observed)
        for user in range(observed.shape[0]):
            indices = np.flatnonzero(observed[user])
            if len(indices) < 2:
                train_mask[user, indices] = True
                continue
            shuffled = rng.permutation(indices)
            held_count = min(len(indices) - 1, max(1, int(np.ceil(0.2 * len(indices)))))
            test_mask[user, shuffled[:held_count]] = True
            train_mask[user, shuffled[held_count:]] = True
        train_components = _components(train_mask, raw, item_genres, len(genres), item_features, years, grid, 10.0)
        test_components = _components(test_mask, raw, item_genres, len(genres), item_features, years, grid, 10.0)
        best_alpha, validation_correlation = _golden_section(lambda value: _correlation(_blend(train_components, value), _blend(test_components, value)))
        full_components = _components(observed, raw, item_genres, len(genres), item_features, years, grid, 10.0)
        weights = (best_alpha, (1.0 - best_alpha) / 3.0, (1.0 - best_alpha) / 3.0, (1.0 - best_alpha) / 3.0)
        full_similarity = _blend(full_components, best_alpha)
        np.savez_compressed(
            PROCESSED_DIR / "similarity_components.npz",
            user_ids=user_ids.astype("U"),
            rating=full_components[0], genre=full_components[1], spline=full_components[2], poster=full_components[3],
            similarity=full_similarity, weights=np.asarray(weights),
        )
        pd.DataFrame([{"rating_weight": weights[0], "genre_weight": weights[1], "spline_weight": weights[2],
                       "poster_weight": weights[3], "validation_correlation": validation_correlation}]
                     ).to_csv(PROCESSED_DIR / "tuned_weights.csv", index=False)
        print(f"Tuned weights={tuple(round(value, 4) for value in weights)}; held-out correlation={validation_correlation:.4f}")


if __name__ == "__main__":
    main()
