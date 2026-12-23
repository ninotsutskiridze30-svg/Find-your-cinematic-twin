"""Shared paths, caching, numerical helpers, and logging for the project."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import requests
from PIL import Image

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ML_DIR = RAW_DIR / "ml-latest-small"
LETTERBOXD_FILE = RAW_DIR / "my_letterboxd" / "ratings.csv"
CACHE_DIR = RAW_DIR / "cache"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
TMDB_BASE = "https://api.themoviedb.org/3"
IMAGE_BASE = "https://image.tmdb.org/t/p/w185"
_LAST_IMAGE_REQUEST = 0.0

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("cinematic_twin")


def ensure_directories() -> None:
    """Create project data and output directories without touching user data."""
    for path in (ML_DIR, LETTERBOXD_FILE.parent, CACHE_DIR / "tmdb", CACHE_DIR / "posters", PROCESSED_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


@contextmanager
def timed_step(name: str) -> Iterator[None]:
    """Log elapsed time and preserve any exception from a pipeline step."""
    started = time.perf_counter()
    LOGGER.info("Starting %s", name)
    try:
        yield
    finally:
        LOGGER.info("Finished %s in %.2f seconds", name, time.perf_counter() - started)


def require_file(path: Path, purpose: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {purpose}: {path}. See README.md for setup instructions.")


def _cache_key(endpoint: str, params: dict[str, Any]) -> str:
    safe_params = {key: value for key, value in params.items() if key != "api_key"}
    payload = json.dumps([endpoint, safe_params], sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class TMDBClient:
    """Small rate-limited TMDB client with disk-cached JSON GET responses."""

    def __init__(self) -> None:
        key = os.environ.get("TMDB_API_KEY", "").strip()
        if not key:
            raise RuntimeError("TMDB_API_KEY is not set. Set it in your environment; never put it in source code.")
        self._key = key
        self._last_request = 0.0
        self._cache = CACHE_DIR / "tmdb"
        self._cache.mkdir(parents=True, exist_ok=True)

    def get(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        query = dict(params or {})
        query["api_key"] = self._key
        cache_file = self._cache / f"{_cache_key(endpoint, query)}.json"
        if cache_file.exists():
            with cache_file.open("r", encoding="utf-8") as handle:
                return json.load(handle)

        url = f"{TMDB_BASE}/{endpoint.lstrip('/')}"
        max_attempts = 4
        for attempt in range(max_attempts):
            delay = 0.25 - (time.monotonic() - self._last_request)
            if delay > 0:
                time.sleep(delay)
            try:
                response = requests.get(url, params=query, timeout=(5, 15))
            except requests.RequestException as exc:
                self._last_request = time.monotonic()
                if attempt + 1 == max_attempts:
                    raise RuntimeError(f"TMDB request failed for {endpoint} after {max_attempts} attempts ({type(exc).__name__}).") from None
                retry_delay = 0.5 * (2 ** attempt)
                LOGGER.warning("TMDB request to %s failed (%s); retrying in %.1f seconds (%d/%d).",
                               endpoint, type(exc).__name__, retry_delay, attempt + 2, max_attempts)
                time.sleep(retry_delay)
                continue
            self._last_request = time.monotonic()
            if response.status_code == 429 and attempt + 1 < max_attempts:
                retry_after = response.headers.get("Retry-After", "1")
                try:
                    time.sleep(max(float(retry_after), 1.0))
                except ValueError:
                    time.sleep(1.0)
                continue
            if 500 <= response.status_code < 600 and attempt + 1 < max_attempts:
                retry_delay = 0.5 * (2 ** attempt)
                LOGGER.warning("TMDB returned HTTP %d for %s; retrying in %.1f seconds (%d/%d).",
                               response.status_code, endpoint, retry_delay, attempt + 2, max_attempts)
                time.sleep(retry_delay)
                continue
            if response.status_code >= 400:
                raise RuntimeError(f"TMDB returned HTTP {response.status_code} for {endpoint}.")
            try:
                payload = response.json()
            except ValueError as exc:
                raise RuntimeError(f"TMDB returned invalid JSON for {endpoint}.") from None
            if not isinstance(payload, dict):
                raise RuntimeError(f"TMDB returned an unexpected response for {endpoint}.")
            temporary = cache_file.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            temporary.replace(cache_file)
            return payload
        raise RuntimeError(f"TMDB request to {endpoint} did not complete after {max_attempts} attempts.")


def download_poster(poster_path: str | None) -> Path | None:
    """Download and cache a TMDB poster, returning None when no poster exists."""
    global _LAST_IMAGE_REQUEST
    if not poster_path:
        return None
    filename = hashlib.sha256(poster_path.encode("utf-8")).hexdigest() + ".jpg"
    destination = CACHE_DIR / "posters" / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        try:
            with Image.open(destination) as image:
                image.verify()
            return destination
        except (OSError, ValueError):
            destination.unlink()
    try:
        delay = 0.1 - (time.monotonic() - _LAST_IMAGE_REQUEST)
        if delay > 0:
            time.sleep(delay)
        response = requests.get(f"{IMAGE_BASE}/{poster_path.lstrip('/')}", timeout=(5, 12))
        _LAST_IMAGE_REQUEST = time.monotonic()
        response.raise_for_status()
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(response.content)
        with Image.open(temporary) as image:
            image.verify()
        temporary.replace(destination)
    except (requests.RequestException, OSError, ValueError) as exc:
        LOGGER.warning("Could not download poster %s: %s", poster_path, exc)
        temporary_path = destination.with_suffix(".tmp")
        if temporary_path.exists():
            temporary_path.unlink()
        return None
    return destination


def read_matrix(path: Path | None = None) -> dict[str, np.ndarray]:
    """Load matrix arrays without allowing pickled objects."""
    source = path or (PROCESSED_DIR / "user_item_matrix.npz")
    require_file(source, "prepared user-item matrix")
    with np.load(source, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Return a bounded cosine similarity; a zero vector has similarity zero."""
    left = np.asarray(left, dtype=float).ravel()
    right = np.asarray(right, dtype=float).ravel()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))


def row_cosine_similarity(features: np.ndarray) -> np.ndarray:
    """Compute pairwise row cosine similarities with safe zero-vector handling."""
    values = np.asarray(features, dtype=float)
    norms = np.linalg.norm(values, axis=1)
    normalized = np.divide(values, norms[:, None], out=np.zeros_like(values), where=norms[:, None] > 1e-12)
    return np.clip(normalized @ normalized.T, -1.0, 1.0)


def rating_similarity_matrix(centered: np.ndarray, observed: np.ndarray, shrinkage: float = 10.0) -> np.ndarray:
    """Compute co-rated cosine similarity, shrunk toward zero for small overlaps."""
    values = np.asarray(centered, dtype=float)
    mask = np.asarray(observed, dtype=bool)
    count_users = values.shape[0]
    result = np.zeros((count_users, count_users), dtype=float)
    integer_mask = mask.astype(np.int32)
    for row in range(count_users):
        common = mask[row]
        overlap = integer_mask @ common.astype(np.int32)
        restricted = values * common[None, :]
        dot_products = restricted @ (values[row] * common)
        norms = np.sqrt(np.sum(restricted * restricted, axis=1) * np.sum(values[row, common] ** 2))
        raw = np.divide(dot_products, norms, out=np.zeros(count_users, dtype=float), where=norms > 1e-12)
        result[row] = np.clip(raw, -1.0, 1.0) * overlap / (overlap + shrinkage)
    return (result + result.T) / 2.0


def similarity_score(rating: float, genre: float, spline: float, poster: float, weights: tuple[float, float, float, float]) -> float:
    """Blend the four specified similarities using normalized nonnegative weights."""
    components = np.asarray([rating, genre, spline, poster], dtype=float)
    weight_array = np.asarray(weights, dtype=float)
    if not np.isfinite(components).all():
        raise ValueError("similarity components must be finite")
    if weight_array.shape != (4,) or np.any(weight_array < 0) or not np.isfinite(weight_array).all():
        raise ValueError("weights must contain four finite nonnegative values")
    total = float(weight_array.sum())
    if total <= 0:
        raise ValueError("at least one similarity weight must be positive")
    return float(np.dot(components, weight_array / total))


def sobel_edge_density(image: np.ndarray, threshold: float = 0.1) -> float:
    """Compute edge density with explicit NumPy Sobel convolution and magnitude threshold."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    pixels = np.asarray(image, dtype=float)
    if pixels.ndim == 3:
        if pixels.shape[2] < 3:
            raise ValueError("color images must have at least three channels")
        pixels = pixels[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    if pixels.ndim != 2 or pixels.size == 0:
        raise ValueError("image must be a non-empty 2-D grayscale or 3-D RGB array")
    if not np.isfinite(pixels).all():
        raise ValueError("image pixels must be finite")
    if pixels.max() > 1.0:
        pixels = pixels / 255.0
    padded = np.pad(pixels, 1, mode="edge")
    gx = (
        padded[:-2, 2:] + 2.0 * padded[1:-1, 2:] + padded[2:, 2:]
        - padded[:-2, :-2] - 2.0 * padded[1:-1, :-2] - padded[2:, :-2]
    )
    gy = (
        padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
        - padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
    )
    magnitude = np.hypot(gx, gy)
    return float(np.mean(magnitude >= threshold))
