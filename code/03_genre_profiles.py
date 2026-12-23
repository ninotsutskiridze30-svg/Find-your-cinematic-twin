"""Build rating-weighted and normalized genre vectors for all users."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, read_matrix, require_file, timed_step


def main() -> None:
    with timed_step("genre profiles"):
        require_file(PROCESSED_DIR / "ratings_long.csv", "prepared rating records")
        require_file(PROCESSED_DIR / "movies.csv", "prepared movie metadata")
        data = read_matrix()
        ratings = pd.read_csv(PROCESSED_DIR / "ratings_long.csv")
        movies = pd.read_csv(PROCESSED_DIR / "movies.csv")
        movies["genres"] = movies["genres"].fillna("[]")
        genre_map: dict[str, list[str]] = {}
        all_genres: set[str] = set()
        for row in movies.itertuples(index=False):
            value = json.loads(row.genres) if row.genres else []
            genre_map[row.movie_key] = value
            all_genres.update(value)
        genres = sorted(all_genres)
        user_ids = data["user_ids"].astype(str).tolist()
        index = {user_id: position for position, user_id in enumerate(user_ids)}
        genre_index = {genre: position for position, genre in enumerate(genres)}
        vectors = np.zeros((len(user_ids), len(genres)), dtype=np.float64)
        for row in ratings.itertuples(index=False):
            film_genres = genre_map.get(row.movie_key, [])
            if not film_genres:
                continue
            contribution = max(float(row.rating), 0.0) / len(film_genres)
            for genre in film_genres:
                vectors[index[row.user_id], genre_index[genre]] += contribution
        totals = vectors.sum(axis=1, keepdims=True)
        vectors = np.divide(vectors, totals, out=np.zeros_like(vectors), where=totals > 0)
        output = pd.DataFrame(vectors, columns=genres)
        output.insert(0, "user_id", user_ids)
        output.to_csv(PROCESSED_DIR / "genre_features.csv", index=False)


if __name__ == "__main__":
    main()
