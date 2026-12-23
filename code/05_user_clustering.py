"""Cluster users from their genre, year-curve, and poster-style vectors."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common import PROCESSED_DIR, RESULTS_DIR, SEED, read_matrix, require_file, timed_step


def main() -> None:
    with timed_step("user clustering"):
        for name in ("genre_features.csv", "spline_features.csv", "poster_features.csv", "ratings_long.csv", "movies.csv"):
            require_file(PROCESSED_DIR / name, name)
        matrix = read_matrix()
        user_ids = matrix["user_ids"].astype(str).tolist()
        movie_keys = matrix["movie_keys"].astype(str).tolist()
        ratings = matrix["ratings"].astype(float)
        observed = matrix["observed"].astype(bool)
        genres = pd.read_csv(PROCESSED_DIR / "genre_features.csv").set_index("user_id").reindex(user_ids).fillna(0)
        splines = pd.read_csv(PROCESSED_DIR / "spline_features.csv")
        spline_matrix = splines.pivot(index="user_id", columns="year", values="pchip").reindex(user_ids).fillna(0)
        posters = pd.read_csv(PROCESSED_DIR / "poster_features.csv").set_index("movie_key").reindex(movie_keys).fillna(0)
        poster_values = posters.to_numpy(dtype=float)
        weighted_posters = np.zeros((len(user_ids), poster_values.shape[1]), dtype=float)
        for user in range(len(user_ids)):
            indices = np.flatnonzero(observed[user])
            if indices.size:
                weights = ratings[user, indices]
                weighted_posters[user] = np.average(poster_values[indices], axis=0, weights=weights)
        combined = np.column_stack((genres.to_numpy(dtype=float), spline_matrix.to_numpy(dtype=float), weighted_posters))
        standardized = StandardScaler().fit_transform(combined)
        if len(user_ids) < 3:
            raise ValueError("At least three users are needed to select a clustering silhouette score.")
        distinct_vectors = np.unique(standardized, axis=0).shape[0]
        if distinct_vectors < 2:
            raise ValueError("User features are identical; silhouette-based clustering is undefined.")
        candidates = range(2, min(10, len(user_ids) - 1, distinct_vectors) + 1)
        rows: list[dict[str, float | int]] = []
        best_k, best_score = 2, -1.0
        for k in candidates:
            labels = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(standardized)
            score = float(silhouette_score(standardized, labels, metric="euclidean"))
            rows.append({"k": k, "silhouette": score})
            if score > best_score:
                best_k, best_score = k, score
        model = KMeans(n_clusters=best_k, random_state=SEED, n_init=10).fit(standardized)
        assignments = pd.DataFrame({"user_id": user_ids, "cluster": model.labels_})
        assignments.to_csv(PROCESSED_DIR / "user_clusters.csv", index=False)
        score_frame = pd.DataFrame(rows)
        score_frame.to_csv(RESULTS_DIR / "cluster_silhouette_scores.csv", index=False)
        coordinates = PCA(n_components=2, random_state=SEED).fit_transform(standardized)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].plot(score_frame["k"], score_frame["silhouette"], marker="o")
        axes[0].set(xlabel="Number of clusters (k)", ylabel="Silhouette score", title="Select k")
        axes[1].scatter(coordinates[:, 0], coordinates[:, 1], c=model.labels_, s=14, cmap="tab10", alpha=0.75)
        axes[1].set(title=f"User clusters (k={best_k})", xlabel="PCA 1", ylabel="PCA 2")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "cluster_diagnostics.png", dpi=150)
        plt.close(fig)
        print(f"Selected k={best_k}, silhouette={best_score:.4f}")


if __name__ == "__main__":
    main()
