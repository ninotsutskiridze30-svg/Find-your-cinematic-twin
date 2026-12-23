"""Extract deterministic Lab palettes and compare custom Sobel with Canny."""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from skimage.color import rgb2lab, rgb2gray
from skimage.feature import canny

from common import PROCESSED_DIR, RESULTS_DIR, SEED, require_file, sobel_edge_density, timed_step


def main() -> None:
    with timed_step("poster feature extraction"):
        require_file(PROCESSED_DIR / "movies.csv", "prepared movie metadata")
        movies = pd.read_csv(PROCESSED_DIR / "movies.csv")
        movies["poster_file"] = movies["poster_file"].fillna("")
        features: list[dict[str, object]] = []
        edge_rows: list[dict[str, object]] = []
        for row in movies.itertuples(index=False):
            record: dict[str, object] = {"movie_key": row.movie_key}
            poster_file = str(row.poster_file)
            if poster_file:
                with Image.open(poster_file) as image:
                    rgb = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
                lab = rgb2lab(rgb).reshape(-1, 3)
                model = KMeans(n_clusters=5, random_state=SEED, n_init=10)
                labels = model.fit_predict(lab)
                counts = np.bincount(labels, minlength=5)
                order = np.argsort(-counts, kind="stable")
                fractions = counts[order] / counts.sum()
                colors = model.cluster_centers_[order]
                for index in range(5):
                    for channel, name in enumerate(("l", "a", "b")):
                        record[f"palette_{index}_{name}"] = float(colors[index, channel])
                    record[f"palette_{index}_weight"] = float(fractions[index])
                gray = rgb2gray(rgb)
                record["sobel_edge_density"] = sobel_edge_density(gray, threshold=0.1)
                canny_map = canny(gray, sigma=1.0, low_threshold=0.1, high_threshold=0.2)
                canny_density = float(np.mean(canny_map))
                edge_rows.append({"movie_key": row.movie_key, "sobel_threshold": 0.1, "sobel_density": record["sobel_edge_density"], "canny_density": canny_density})
            else:
                for index in range(5):
                    for channel in ("l", "a", "b"):
                        record[f"palette_{index}_{channel}"] = 0.0
                    record[f"palette_{index}_weight"] = 0.0
                record["sobel_edge_density"] = 0.0
                edge_rows.append({"movie_key": row.movie_key, "sobel_threshold": 0.1, "sobel_density": 0.0, "canny_density": 0.0})
            features.append(record)
        pd.DataFrame(features).to_csv(PROCESSED_DIR / "poster_features.csv", index=False)
        edge_frame = pd.DataFrame(edge_rows)
        edge_frame.to_csv(PROCESSED_DIR / "edge_comparison.csv", index=False)
        summary = edge_frame[["sobel_density", "canny_density"]].agg(["mean", "median"]).T
        summary.index.name = "edge_method"
        summary.reset_index().to_csv(RESULTS_DIR / "sobel_canny_comparison.csv", index=False)
        print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
