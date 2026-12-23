"""Clean inputs, TMDB-match Letterboxd films, and create the centered matrix."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common import (
    LETTERBOXD_FILE,
    ML_DIR,
    PROCESSED_DIR,
    LOGGER,
    TMDBClient,
    download_poster,
    ensure_directories,
    require_file,
    timed_step,
)


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.casefold())


def infer_year(title: str) -> tuple[str, int | None]:
    match = re.search(r"\s*\((\d{4})\)\s*$", title)
    if match:
        return title[: match.start()].strip(), int(match.group(1))
    return title.strip(), None


def resolve_letterboxd_file() -> Path:
    """Use the expected CSV or an unambiguous CSV inside an exported archive folder."""
    if LETTERBOXD_FILE.is_file():
        return LETTERBOXD_FILE
    candidates = [path for path in LETTERBOXD_FILE.parent.rglob("ratings.csv") if path.is_file()]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError("Multiple Letterboxd ratings.csv files were found; place the intended one at the documented path.")
    raise FileNotFoundError(f"Missing your Letterboxd ratings CSV. Expected {LETTERBOXD_FILE}; see README.md for setup.")


def main() -> None:
    ensure_directories()
    require_file(ML_DIR / "ratings.csv", "MovieLens ratings.csv")
    require_file(ML_DIR / "movies.csv", "MovieLens movies.csv")
    require_file(ML_DIR / "links.csv", "MovieLens links.csv")
    letterboxd_file = resolve_letterboxd_file()
    client = TMDBClient()

    with timed_step("prepare data and match films"):
        ml_ratings = pd.read_csv(ML_DIR / "ratings.csv")
        ml_movies = pd.read_csv(ML_DIR / "movies.csv")
        links = pd.read_csv(ML_DIR / "links.csv")
        letterboxd = pd.read_csv(letterboxd_file)
        expected = {"Date", "Name", "Year", "Letterboxd URI", "Rating"}
        missing_columns = expected.difference(letterboxd.columns)
        if missing_columns:
            raise ValueError(f"Letterboxd CSV is missing columns: {', '.join(sorted(missing_columns))}")
        if not {"userId", "movieId", "rating"}.issubset(ml_ratings.columns):
            raise ValueError("MovieLens ratings.csv must contain userId, movieId, and rating columns.")
        if not {"movieId", "title", "genres"}.issubset(ml_movies.columns):
            raise ValueError("MovieLens movies.csv must contain movieId, title, and genres columns.")

        top_ids = set(ml_ratings["movieId"].value_counts().head(300).index.astype(int))
        selected_movies = ml_movies[ml_movies["movieId"].isin(top_ids)].copy()
        selected_movies = selected_movies.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
        movie_records: dict[str, dict[str, Any]] = {}
        tmdb_to_key: dict[int, str] = {}
        title_year_to_key: dict[tuple[str, int | None], str] = {}
        details_by_id: dict[int, dict[str, Any]] = {}
        total_selected = len(selected_movies)
        for film_index, row in enumerate(selected_movies.itertuples(index=False), start=1):
            if film_index % 25 == 0 or film_index == total_selected:
                LOGGER.info("MovieLens film metadata: %d/%d", film_index, total_selected)
            key = f"ml:{int(row.movieId)}"
            title, parsed_year = infer_year(str(row.title))
            tmdb_id = int(row.tmdbId) if pd.notna(row.tmdbId) else None
            genres: list[str] = []
            poster_path = None
            if tmdb_id is not None:
                details = client.get(f"movie/{tmdb_id}")
                details_by_id[tmdb_id] = details
                genres = [str(value["name"]) for value in details.get("genres", []) if value.get("name")]
                poster_path = details.get("poster_path")
                tmdb_to_key[tmdb_id] = key
            file_path = download_poster(poster_path)
            year = parsed_year
            if tmdb_id is not None:
                date = details_by_id[tmdb_id].get("release_date", "")
                if len(str(date)) >= 4 and str(date)[:4].isdigit():
                    year = int(str(date)[:4])
            movie_records[key] = {
                "movie_key": key,
                "title": title,
                "year": year,
                "tmdb_id": tmdb_id,
                "genres": json.dumps(genres, ensure_ascii=False),
                "poster_path": poster_path,
                "poster_file": str(file_path) if file_path else "",
                "ml_genres": str(row.genres),
            }
            title_year_to_key[(normalize_title(title), year)] = key

        matched_ratings: list[dict[str, Any]] = []
        crowd = ml_ratings[ml_ratings["movieId"].isin(top_ids)]
        for row in crowd.itertuples(index=False):
            matched_ratings.append({"user_id": f"ml:{int(row.userId)}", "movie_key": f"ml:{int(row.movieId)}", "rating": float(row.rating)})

        unmatched: set[str] = set()
        total_letterboxd = len(letterboxd)
        for film_index, row in enumerate(letterboxd.itertuples(index=False), start=1):
            if film_index % 25 == 0 or film_index == total_letterboxd:
                LOGGER.info("Letterboxd film matching: %d/%d", film_index, total_letterboxd)
            title = str(getattr(row, "Name")).strip()
            if not title or title.casefold() == "nan":
                raise ValueError("Letterboxd ratings contain a row without a film title.")
            normalized = normalize_title(title)
            raw_year = pd.to_numeric(getattr(row, "Year"), errors="coerce")
            year = int(raw_year) if pd.notna(raw_year) and float(raw_year).is_integer() else None
            rating = pd.to_numeric(getattr(row, "Rating"), errors="coerce")
            if pd.isna(rating) or not 0.0 <= float(rating) <= 5.0:
                raise ValueError(f"Invalid Letterboxd rating for film {title!r}; expected a number from 0 to 5.")
            existing_key = title_year_to_key.get((normalized, year))
            if existing_key and movie_records[existing_key].get("tmdb_id") is not None:
                matched_ratings.append({"user_id": "ME", "movie_key": existing_key, "rating": float(rating)})
                continue
            search_params: dict[str, Any] = {"query": title}
            if year is not None:
                search_params["year"] = year
            search = client.get("search/movie", search_params)
            candidates = search.get("results", [])
            exact = [candidate for candidate in candidates if normalize_title(str(candidate.get("title", ""))) == normalized or normalize_title(str(candidate.get("original_title", ""))) == normalized]
            same_year = [candidate for candidate in exact if year is not None and str(candidate.get("release_date", ""))[:4] == str(year)]
            chosen = (same_year or exact or candidates)
            if not chosen:
                key = title_year_to_key.get((normalized, year))
                if key is None:
                    token = hashlib.sha256(f"unmatched:{normalized}:{year}".encode("utf-8")).hexdigest()[:16]
                    key = f"lb:{token}"
                    movie_records[key] = {
                        "movie_key": key, "title": title, "year": year, "tmdb_id": None,
                        "genres": "[]", "poster_path": None, "poster_file": "", "ml_genres": "",
                    }
                    title_year_to_key[(normalized, year)] = key
                unmatched.add(key)
                matched_ratings.append({"user_id": "ME", "movie_key": key, "rating": float(rating)})
                continue
            match = chosen[0]
            tmdb_id = int(match["id"])
            details = details_by_id.get(tmdb_id)
            if details is None:
                details = client.get(f"movie/{tmdb_id}")
                details_by_id[tmdb_id] = details
            key = tmdb_to_key.get(tmdb_id)
            match_year = str(details.get("release_date", ""))[:4]
            film_year = int(match_year) if match_year.isdigit() else year
            if key is None:
                key = title_year_to_key.get((normalized, film_year))
            if key is None:
                token = hashlib.sha256(f"{tmdb_id}:{normalized}:{film_year}".encode("utf-8")).hexdigest()[:16]
                key = f"lb:{token}"
                genres = [str(value["name"]) for value in details.get("genres", []) if value.get("name")]
                poster_path = details.get("poster_path")
                file_path = download_poster(poster_path)
                movie_records[key] = {
                    "movie_key": key,
                    "title": str(details.get("title") or title),
                    "year": film_year,
                    "tmdb_id": tmdb_id,
                    "genres": json.dumps(genres, ensure_ascii=False),
                    "poster_path": poster_path,
                    "poster_file": str(file_path) if file_path else "",
                    "ml_genres": "",
                }
                tmdb_to_key[tmdb_id] = key
                title_year_to_key[(normalized, film_year)] = key
            matched_ratings.append({"user_id": "ME", "movie_key": key, "rating": float(rating)})

        if not movie_records:
            raise ValueError("No movies were selected; check that MovieLens data is valid.")
        rating_frame = pd.DataFrame(matched_ratings)
        rating_frame = rating_frame.groupby(["user_id", "movie_key"], as_index=False, sort=True)["rating"].mean()
        users = sorted(rating_frame["user_id"].unique(), key=lambda value: (value != "ME", value))
        movie_keys = sorted(movie_records)
        user_index = {value: index for index, value in enumerate(users)}
        movie_index = {value: index for index, value in enumerate(movie_keys)}
        raw = np.zeros((len(users), len(movie_keys)), dtype=np.float32)
        observed = np.zeros_like(raw, dtype=bool)
        for row in rating_frame.itertuples(index=False):
            i = user_index[row.user_id]
            j = movie_index[row.movie_key]
            raw[i, j] = float(row.rating)
            observed[i, j] = True
        means = np.divide(raw.sum(axis=1), observed.sum(axis=1), out=np.zeros(len(users), dtype=np.float32), where=observed.sum(axis=1) > 0)
        centered = np.where(observed, raw - means[:, None], 0.0).astype(np.float32)
        np.savez_compressed(
            PROCESSED_DIR / "user_item_matrix.npz",
            user_ids=np.asarray(users, dtype="U"),
            movie_keys=np.asarray(movie_keys, dtype="U"),
            ratings=raw,
            observed=observed,
            centered=centered,
            user_means=means,
        )
        pd.DataFrame([movie_records[key] for key in movie_keys]).to_csv(PROCESSED_DIR / "movies.csv", index=False)
        rating_frame.to_csv(PROCESSED_DIR / "ratings_long.csv", index=False)
        missing_posters = sum(not bool(record["poster_file"]) for record in movie_records.values())
        print(f"Letterboxd films not matched to TMDB: {len(unmatched)}")
        print(f"Films with no available poster: {missing_posters}")
        print(f"Included {len(top_ids)} most-rated MovieLens films and {len(movie_records) - len(top_ids)} additional Letterboxd films.")


if __name__ == "__main__":
    main()
