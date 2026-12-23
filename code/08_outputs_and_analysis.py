"""Create anonymous twin outputs, montage, and required sensitivity analyses."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from skimage.color import rgb2lab, rgb2gray
from skimage.feature import canny

from common import (
    PROCESSED_DIR,
    RESULTS_DIR,
    SEED,
    read_matrix,
    require_file,
    row_cosine_similarity,
    sobel_edge_density,
    timed_step,
)

REPEATS = 20


def _anonymous_ids(user_ids: np.ndarray) -> dict[str, str]:
    crowd = sorted(str(value) for value in user_ids if str(value) != "ME")
    return {user_id: f"U{index + 1:04d}" for index, user_id in enumerate(crowd)}


def _rankings(similarity: np.ndarray) -> list[np.ndarray]:
    scores = np.asarray(similarity, dtype=float).copy()
    np.fill_diagonal(scores, -np.inf)
    return [np.argsort(-scores[row], kind="stable") for row in range(scores.shape[0])]


def _mean_absolute_change(left: np.ndarray, right: np.ndarray) -> float:
    upper = np.triu_indices_from(left, k=1)
    return float(np.mean(np.abs(left[upper] - right[upper]))) if len(upper[0]) else 0.0


def _make_masked_matrix(observed: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    masked = observed.copy()
    for user in range(observed.shape[0]):
        indices = np.flatnonzero(observed[user])
        if len(indices) > 1:
            count = min(len(indices) - 1, int(round(len(indices) * fraction)))
            if count:
                masked[user, rng.choice(indices, size=count, replace=False)] = False
    return masked


def _synthetic_recovery(centered: np.ndarray, observed: np.ndarray, users: np.ndarray) -> pd.DataFrame:
    sources = np.flatnonzero(users != "ME")
    original = centered[sources]
    original_mask = observed[sources]
    reports: list[dict[str, float | int]] = []
    for sigma in (0.25, 0.5, 1.0):
        rng = np.random.default_rng(SEED + int(sigma * 100))
        synthetic = np.zeros_like(original)
        synthetic_mask = np.zeros_like(original_mask)
        for row in range(len(sources)):
            indices = np.flatnonzero(original_mask[row])
            if not len(indices):
                continue
            keep_count = max(1, int(round(0.7 * len(indices))))
            kept = np.sort(rng.choice(indices, size=min(keep_count, len(indices)), replace=False))
            synthetic_mask[row, kept] = True
            synthetic[row, kept] = original[row, kept] + rng.normal(0.0, sigma, size=len(kept))
        top1 = 0
        top5 = 0
        for row in range(len(sources)):
            common = original_mask & synthetic_mask[row][None, :]
            restricted_original = original * common
            dots = restricted_original @ synthetic[row]
            norms = np.sqrt(np.sum(restricted_original * restricted_original, axis=1) * np.sum(synthetic[row] ** 2))
            raw = np.divide(dots, norms, out=np.zeros(len(sources)), where=norms > 1e-12)
            overlap = common.sum(axis=1)
            scores = raw * overlap / (overlap + 10.0)
            order = np.argsort(-scores, kind="stable")
            top1 += int(order[0] == row)
            top5 += int(row in order[: min(5, len(order))])
        denominator = max(len(sources), 1)
        reports.append({"noise_sigma": sigma, "dropped_item_fraction": 0.30,
                        "top1_recovery_rate": top1 / denominator, "top5_recovery_rate": top5 / denominator,
                        "synthetic_users": len(sources)})
    return pd.DataFrame(reports)


def _shared_genres(genre_vectors: pd.DataFrame, user_index: int, twin_index: int, genres: list[str]) -> str:
    left = genre_vectors.iloc[user_index].to_numpy(dtype=float)
    right = genre_vectors.iloc[twin_index].to_numpy(dtype=float)
    shared = [(genres[index], min(left[index], right[index])) for index in range(len(genres)) if left[index] > 0 and right[index] > 0]
    shared.sort(key=lambda pair: (-pair[1], pair[0]))
    return ", ".join(name for name, _ in shared[:5]) if shared else "None"


def _save_montage(best_twin_index: int, user_ids: np.ndarray, movie_keys: np.ndarray, raw: np.ndarray,
                  observed: np.ndarray, movies: pd.DataFrame) -> None:
    me_index = int(np.flatnonzero(user_ids == "ME")[0])
    shared = np.flatnonzero(observed[me_index] & observed[best_twin_index] & (raw[me_index] >= 4.0) & (raw[best_twin_index] >= 4.0))
    shared = sorted(shared, key=lambda movie: (-(raw[me_index, movie] + raw[best_twin_index, movie]), str(movie_keys[movie])))
    records = movies.set_index("movie_key").reindex(movie_keys)
    posters: list[tuple[str, Image.Image]] = []
    for movie in shared:
        path = str(records.iloc[movie].get("poster_file", ""))
        if path and Path(path).is_file():
            with Image.open(path) as image:
                posters.append((str(records.iloc[movie].get("title", "Film")), image.convert("RGB").copy()))
        if len(posters) == 10:
            break
    columns = min(5, max(1, len(posters)))
    rows = max(1, int(np.ceil(len(posters) / columns)))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.2, rows * 3.3), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    if posters:
        for axis, (title, poster) in zip(axes.flat, posters):
            axis.imshow(poster)
            axis.set_title(title[:42], fontsize=8)
    else:
        axes[0, 0].text(0.5, 0.5, "No jointly highly rated posters available", ha="center", va="center")
    fig.suptitle("Posters both you and your closest twin rated highly", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "shared_high_rated_posters.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _poster_features_for_k(k: int, movies: pd.DataFrame, base_features: pd.DataFrame) -> np.ndarray:
    keys = movies["movie_key"].astype(str).to_numpy()
    base = base_features.set_index("movie_key").reindex(keys).fillna(0)
    columns = [f"palette_{index}_{suffix}" for index in range(5) for suffix in ("l", "a", "b", "weight")]
    if k == 5:
        return np.column_stack((base[columns].to_numpy(dtype=float), base["sobel_edge_density"].to_numpy(dtype=float)))
    records: list[np.ndarray] = []
    for row in movies.itertuples(index=False):
        vector = np.zeros(21, dtype=float)
        if row.poster_file and Path(str(row.poster_file)).is_file():
            with Image.open(row.poster_file) as image:
                rgb = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
            lab = rgb2lab(rgb).reshape(-1, 3)
            model = KMeans(n_clusters=k, random_state=SEED, n_init=10)
            labels = model.fit_predict(lab)
            counts = np.bincount(labels, minlength=k)
            order = np.argsort(-counts, kind="stable")
            centers = model.cluster_centers_[order]
            weights = counts[order] / counts.sum()
            for index in range(min(5, k)):
                vector[index * 4:index * 4 + 3] = centers[index]
                vector[index * 4 + 3] = weights[index]
            vector[-1] = sobel_edge_density(rgb2gray(rgb), threshold=0.1)
        records.append(vector)
    return np.asarray(records)


def _edge_features(method: str, threshold: float, movies: pd.DataFrame, base_features: pd.DataFrame) -> np.ndarray:
    keys = movies["movie_key"].astype(str).to_numpy()
    base = base_features.set_index("movie_key").reindex(keys).fillna(0)
    columns = [f"palette_{index}_{suffix}" for index in range(5) for suffix in ("l", "a", "b", "weight")]
    colors = base[columns].to_numpy(dtype=float)
    densities: list[float] = []
    for row in movies.itertuples(index=False):
        if not row.poster_file or not Path(str(row.poster_file)).is_file():
            densities.append(0.0)
            continue
        with Image.open(row.poster_file) as image:
            rgb = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
        gray = rgb2gray(rgb)
        if method == "sobel":
            densities.append(sobel_edge_density(gray, threshold=threshold))
        else:
            edge_map = canny(gray, sigma=1.0, low_threshold=threshold, high_threshold=min(1.0, 2.0 * threshold))
            densities.append(float(np.mean(edge_map)))
    return np.column_stack((colors, np.asarray(densities)))


def _poster_sensitivity(base_components: tuple[np.ndarray, ...], weights: np.ndarray, raw: np.ndarray, observed: np.ndarray,
                        movies: pd.DataFrame, base_features: pd.DataFrame, user_ids: np.ndarray,
                        baseline: np.ndarray, anon: dict[str, str]) -> pd.DataFrame:
    me_index = int(np.flatnonzero(user_ids == "ME")[0])
    baseline_top = _rankings(baseline)[me_index][0]
    base_vector = _poster_features_for_k(5, movies, base_features)
    reports: list[dict[str, object]] = []
    tests: list[tuple[str, float, np.ndarray]] = []
    tests.extend(("kmeans", float(k), _poster_features_for_k(k, movies, base_features)) for k in (3, 5, 7))
    for method in ("sobel", "canny"):
        for threshold in (0.05, 0.1, 0.2):
            if method == "sobel" and threshold == 0.1:
                features = base_vector
            else:
                features = _edge_features(method, threshold, movies, base_features)
            tests.append((method, threshold, features))
    helpers = runpy.run_path(str(Path(__file__).with_name("06_twin_similarity.py")))
    for kind, value, features in tests:
        candidate_users = helpers["_poster_vectors"](observed, raw, features)
        poster_similarity = row_cosine_similarity(candidate_users)
        components = (base_components[0], base_components[1], base_components[2], poster_similarity)
        similarity = weights[0] * components[0] + weights[1] * components[1] + weights[2] * components[2] + weights[3] * components[3]
        ranking = _rankings(similarity)[me_index][0]
        reports.append({
            "sensitivity": kind,
            "value": value,
            "mean_absolute_similarity_change": _mean_absolute_change(similarity, baseline),
            "top1_unchanged": bool(ranking == baseline_top),
            "my_top1_twin_id": anon.get(str(user_ids[ranking]), ""),
        })
    return pd.DataFrame(reports)


def _save_sensitivity_figures(synthetic: pd.DataFrame, stability: pd.DataFrame, sensitivity: pd.DataFrame,
                              year_sensitivity: pd.DataFrame, ridge_sensitivity: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(synthetic["noise_sigma"], synthetic["top1_recovery_rate"], marker="o", label="Top-1")
    axes[0].plot(synthetic["noise_sigma"], synthetic["top5_recovery_rate"], marker="s", label="Top-5")
    axes[0].set(xlabel="Gaussian noise sigma", ylabel="Recovery rate", ylim=(0, 1), title="Synthetic twins")
    axes[0].legend()
    axes[1].plot(stability["hidden_fraction"], stability["top1_unchanged_mean"], marker="o", label="Top-1 unchanged")
    axes[1].plot(stability["hidden_fraction"], stability["top5_jaccard_mean"], marker="s", label="Top-5 Jaccard")
    axes[1].set(xlabel="Hidden rating fraction", ylabel="Mean stability", ylim=(0, 1), title=f"Rating-hide stability ({REPEATS} repeats)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "recovery_and_stability.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for kind, group in sensitivity.groupby("sensitivity"):
        axes[0].plot(group["value"], group["mean_absolute_similarity_change"], marker="o", label=kind)
    axes[0].set(title="Poster feature sensitivity", xlabel="k / threshold", ylabel="Mean |similarity change|")
    axes[0].legend(fontsize=7)
    axes[1].plot(year_sensitivity["year_bin_width"], year_sensitivity["mean_absolute_similarity_change"], marker="o")
    axes[1].set(title="Year bin-width sensitivity", xlabel="Year-bin width", ylabel="Mean |similarity change|")
    axes[2].plot(ridge_sensitivity["lambda"], ridge_sensitivity["mean_absolute_similarity_change"], marker="o")
    axes[2].set(title="Ridge-lambda sensitivity", xlabel="Ridge lambda", ylabel="Mean |similarity change|", xscale="log")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sensitivity_analysis.png", dpi=150)
    plt.close(fig)


def main() -> None:
    with timed_step("anonymous outputs and sensitivity analyses"):
        for name in ("similarity_components.npz", "tuned_weights.csv", "movies.csv", "poster_features.csv", "ridge_coefficients.npz"):
            require_file(PROCESSED_DIR / name, name)
        matrix = read_matrix()
        user_ids = matrix["user_ids"].astype(str)
        movie_keys = matrix["movie_keys"].astype(str)
        raw = matrix["ratings"].astype(float)
        observed = matrix["observed"].astype(bool)
        centered = matrix["centered"].astype(float)
        anon = _anonymous_ids(user_ids)
        if "ME" not in user_ids:
            raise ValueError("The prepared user matrix does not contain the required ME user.")
        with np.load(PROCESSED_DIR / "similarity_components.npz", allow_pickle=False) as archive:
            components = tuple(archive[name] for name in ("rating", "genre", "spline", "poster"))
            similarity = archive["similarity"]
            weights = archive["weights"]
            saved_users = archive["user_ids"].astype(str)
        if not np.array_equal(user_ids, saved_users):
            raise ValueError("User ordering differs between the matrix and similarity artifacts.")
        me_index = int(np.flatnonzero(user_ids == "ME")[0])
        ranking = _rankings(similarity)[me_index][:5]
        genres_frame = pd.read_csv(PROCESSED_DIR / "genre_features.csv").set_index("user_id").reindex(user_ids).fillna(0)
        genre_names = genres_frame.columns.tolist()
        genre_shared_rows: list[dict[str, object]] = []
        twin_rows: list[dict[str, object]] = []
        for twin_index in ranking:
            twin_id = str(user_ids[twin_index])
            shared = _shared_genres(genres_frame, me_index, int(twin_index), genre_names)
            overlap = int(np.sum(observed[me_index] & observed[twin_index]))
            twin_rows.append({"twin_id": anon[twin_id], "similarity": float(similarity[me_index, twin_index]),
                              "co_rated_films": overlap, "shared_genres": shared})
            for genre in shared.split(", ") if shared != "None" else []:
                genre_shared_rows.append({"twin_id": anon[twin_id], "shared_genre": genre})
        pd.DataFrame(twin_rows).to_csv(RESULTS_DIR / "my_top5_twins.csv", index=False)
        pd.DataFrame(genre_shared_rows, columns=("twin_id", "shared_genre")).to_csv(RESULTS_DIR / "shared_genres.csv", index=False)
        movies = pd.read_csv(PROCESSED_DIR / "movies.csv")
        movies["poster_file"] = movies["poster_file"].fillna("")
        movies["title"] = movies["title"].fillna("")
        movies["genres"] = movies["genres"].fillna("[]")
        _save_montage(int(ranking[0]), user_ids, movie_keys, raw, observed, movies)

        synthetic = _synthetic_recovery(centered, observed, user_ids)
        synthetic.to_csv(RESULTS_DIR / "synthetic_twin_recovery.csv", index=False)

        helpers = runpy.run_path(str(Path(__file__).with_name("06_twin_similarity.py")))
        movies_indexed = movies.set_index("movie_key").reindex(movie_keys)
        all_genres = sorted({genre for value in movies_indexed["genres"] for genre in (json.loads(value) if value else [])})
        genre_lookup = {genre: position for position, genre in enumerate(all_genres)}
        item_genres = [[genre_lookup[g] for g in (json.loads(value) if value else [])] for value in movies_indexed["genres"]]
        poster_table = pd.read_csv(PROCESSED_DIR / "poster_features.csv").set_index("movie_key").reindex(movie_keys).fillna(0)
        poster_features = poster_table.to_numpy(dtype=float)
        years = pd.to_numeric(movies_indexed["year"], errors="coerce").to_numpy(dtype=float)
        finite_years = years[np.isfinite(years)]
        grid = np.arange(np.floor(finite_years.min() / 5) * 5, np.ceil(finite_years.max() / 5) * 5 + 1, dtype=float)
        stability_rows: list[dict[str, object]] = []
        baseline_rankings = _rankings(similarity)
        for fraction in (0.1, 0.2, 0.3):
            unchanged: list[float] = []
            jaccards: list[float] = []
            for repeat in range(REPEATS):
                mask = _make_masked_matrix(observed, fraction, SEED + repeat * 100 + int(fraction * 1000))
                reduced = helpers["_components"](mask, raw, item_genres, len(all_genres), poster_features, years, grid, 10.0)
                reduced_similarity = helpers["_blend"](reduced, float(weights[0]))
                reduced_rankings = _rankings(reduced_similarity)
                unchanged.append(float(np.mean([reduced_rankings[u][0] == baseline_rankings[u][0] for u in range(len(user_ids))])))
                pair_scores = []
                for user in range(len(user_ids)):
                    old_top = set(baseline_rankings[user][:5])
                    new_top = set(reduced_rankings[user][:5])
                    union = old_top | new_top
                    pair_scores.append(len(old_top & new_top) / len(union) if union else 1.0)
                jaccards.append(float(np.mean(pair_scores)))
            stability_rows.append({"hidden_fraction": fraction, "repeats": REPEATS,
                                   "top1_unchanged_mean": float(np.mean(unchanged)), "top1_unchanged_std": float(np.std(unchanged)),
                                   "top5_jaccard_mean": float(np.mean(jaccards)), "top5_jaccard_std": float(np.std(jaccards))})
        stability = pd.DataFrame(stability_rows)
        stability.to_csv(RESULTS_DIR / "twin_stability.csv", index=False)

        base_features = pd.read_csv(PROCESSED_DIR / "poster_features.csv")
        posterior_sensitivity = _poster_sensitivity(components, weights, raw, observed, movies, base_features,
                                                     user_ids, similarity, anon)
        posterior_sensitivity.to_csv(RESULTS_DIR / "sensitivity_k_threshold.csv", index=False)

        spline_helper = helpers["_spline_vectors"]
        year_rows: list[dict[str, object]] = []
        for width in (3, 5, 10):
            spline_vectors = spline_helper(observed, raw, years, grid, bin_width=width)
            spline_similarity = row_cosine_similarity(spline_vectors)
            candidate = weights[0] * components[0] + weights[1] * components[1] + weights[2] * spline_similarity + weights[3] * components[3]
            twin = _rankings(candidate)[me_index][0]
            year_rows.append({"year_bin_width": width, "mean_absolute_similarity_change": _mean_absolute_change(candidate, similarity),
                              "my_top1_unchanged": bool(twin == ranking[0]), "my_top1_twin_id": anon[str(user_ids[twin])]})
        year_sensitivity = pd.DataFrame(year_rows)
        year_sensitivity.to_csv(RESULTS_DIR / "sensitivity_year_bins.csv", index=False)

        with np.load(PROCESSED_DIR / "ridge_coefficients.npz", allow_pickle=False) as archive:
            ridge_users = archive["user_ids"].astype(str)
            lambdas = archive["lambdas"].astype(float)
            coefficients = archive["coefficients"].astype(float)
        if not np.array_equal(user_ids, ridge_users):
            raise ValueError("User ordering differs between the matrix and ridge artifacts.")
        ridge_rows: list[dict[str, object]] = []
        for lambda_index, value in enumerate(lambdas):
            poster_similarity = row_cosine_similarity(coefficients[:, lambda_index, :])
            candidate = weights[0] * components[0] + weights[1] * components[1] + weights[2] * components[2] + weights[3] * poster_similarity
            twin = _rankings(candidate)[me_index][0]
            ridge_rows.append({"lambda": float(value), "mean_absolute_similarity_change": _mean_absolute_change(candidate, similarity),
                               "my_top1_unchanged": bool(twin == ranking[0]), "my_top1_twin_id": anon[str(user_ids[twin])]})
        ridge_sensitivity = pd.DataFrame(ridge_rows)
        ridge_sensitivity.to_csv(RESULTS_DIR / "sensitivity_ridge_lambda.csv", index=False)

        _save_sensitivity_figures(synthetic, stability, posterior_sensitivity, year_sensitivity, ridge_sensitivity)
        print(f"Wrote {len(twin_rows)} anonymized top-twin rows and all sensitivity outputs to {RESULTS_DIR}.")


if __name__ == "__main__":
    main()
