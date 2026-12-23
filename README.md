# Finding Your Cinematic Twin

A reproducible numerical-programming project that compares Letterboxd ratings with MovieLens users to identify taste twins. It is a similarity-analysis project, **not a recommender**: it does not predict ratings or recommend films.

## Project contents

- `code/00_download.py` downloads and safely extracts MovieLens latest-small.
- `code/01_prepare_data.py` validates the Letterboxd export, matches films through TMDB, and creates the mean-centred user-item matrix.
- `code/02_poster_features.py` extracts Lab palettes and compares a NumPy Sobel implementation with scikit-image Canny.
- `code/03_genre_profiles.py` builds rating-weighted normalized genre profiles.
- `code/04_spline_profiles.py` fits PCHIP and cubic-spline rating curves by five-year release bins.
- `code/05_user_clustering.py` selects a user-clustering `k` by silhouette score and saves diagnostics.
- `code/06_twin_similarity.py` tunes rating/content weights on an 80/20 rating split and calculates the four similarity components.
- `code/07_ridge_solver.py` compares ridge solutions using Cholesky and conjugate gradient.
- `code/08_outputs_and_analysis.py` writes anonymized twin results, a poster montage, and sensitivity/error analyses.
- `code/run_all.py` runs all steps sequentially and stops on errors.

## Setup

Requires Python 3.11. From the repository root, create and activate an environment, then install dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Export your Letterboxd ratings as CSV and put the file at `data/raw/my_letterboxd/ratings.csv`. The loader also accepts a nested Letterboxd export folder if it contains exactly one `ratings.csv`; multiple matches are an explicit error. The CSV must have these columns: `Date`, `Name`, `Year`, `Letterboxd URI`, and `Rating`. Do not add a username column. The pipeline adds these rows as user `ME`; duplicate user/film entries are averaged.

Create a TMDB API key at [the TMDB developer site](https://www.themoviedb.org/settings/api). Set it in the current shell; do not put it in Python files or commit it:

```powershell
$env:TMDB_API_KEY = "your-api-key"
```

For Command Prompt, use `set TMDB_API_KEY=your-api-key` in the same window that runs the pipeline. TMDB metadata and poster downloads are cached under `data/raw/cache/`; the key is not written to the cache. Letterboxd movie titles and years are sent to TMDB for matching; ratings and user identifiers are not sent. Missing API credentials, malformed inputs, and request failures are reported explicitly.

## Run

```powershell
python code/run_all.py
```

Measured runtime on the project laptop was **386 seconds (6 min 26 sec) with a populated cache**. A cold-start run was **not verified under ten minutes**: an earlier attempt spent 1,060 seconds in data preparation before failing on a transient TMDB connection error. TMDB requests now retry transient connection/5xx errors with bounded backoff, but a successful cold-start total has not yet been measured. Network speed and the size of your Letterboxd export affect the elapsed time. Preparation logs anonymous progress counts without printing titles or user IDs. If a run stops on a network error, rerun the same command: successful TMDB responses and posters are cached on disk, so completed requests are reused rather than fetched again. All stochastic steps use seed 42.

Unit tests for Sobel edge density and similarity weighting:

```powershell
python -m unittest discover -s code/tests -v
```

## Outputs

- `results/my_top5_twins.csv`: five anonymous crowd IDs, similarity, overlap size, and shared genres.
- `results/shared_genres.csv` and `results/shared_high_rated_posters.png`.
- `results/cluster_silhouette_scores.csv`, `results/cluster_diagnostics.png`.
- `results/spline_comparison.csv`, `results/spline_curve_comparison.png`, and `results/sobel_canny_comparison.csv`.
- `results/ridge_solver_comparison.csv`, `results/ridge_solver_diagnostics.png`.
- `results/synthetic_twin_recovery.csv`, `results/twin_stability.csv`, and their recovery/stability figure.
- `results/sensitivity_k_threshold.csv`, `results/sensitivity_year_bins.csv`, `results/sensitivity_ridge_lambda.csv`, and `results/sensitivity_analysis.png`.
- Intermediate matrices and feature tables are written to `data/processed/` for reproducibility. Raw ratings, cached data, and processed data are excluded from Git by default. Result tables use anonymous IDs rather than Letterboxd or MovieLens user IDs.

TMDB metadata and poster images are provided by TMDB. MovieLens latest-small is provided by GroupLens; respect their respective terms of use.