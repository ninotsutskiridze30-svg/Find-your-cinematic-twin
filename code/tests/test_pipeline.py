"""Small deterministic unit tests for custom Sobel and similarity calculations."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from common import similarity_score, sobel_edge_density  # noqa: E402


class SobelTests(unittest.TestCase):
    def test_constant_image_has_no_edges(self) -> None:
        self.assertEqual(sobel_edge_density(np.ones((8, 8), dtype=float), threshold=0.1), 0.0)

    def test_step_edge_has_positive_density(self) -> None:
        image = np.zeros((12, 12), dtype=float)
        image[:, 6:] = 1.0
        density = sobel_edge_density(image, threshold=0.1)
        self.assertGreater(density, 0.0)
        self.assertLessEqual(density, 1.0)


class TMDBRetryTests(unittest.TestCase):
    def test_transient_connection_error_retries_and_caches_response(self) -> None:
        response = mock.Mock(status_code=200, json=mock.Mock(return_value={"results": []}))
        with tempfile.TemporaryDirectory() as temporary, \
             mock.patch.dict(os.environ, {"TMDB_API_KEY": "test-key"}), \
             mock.patch.object(common, "CACHE_DIR", Path(temporary)), \
             mock.patch.object(common.time, "sleep"), \
             mock.patch.object(common.requests, "get", side_effect=[common.requests.ConnectionError(), response]) as request:
            client = common.TMDBClient()
            result = client.get("search/movie", {"query": "unit test"})
            cached_result = client.get("search/movie", {"query": "unit test"})

        self.assertEqual(result, {"results": []})
        self.assertEqual(cached_result, result)
        self.assertEqual(request.call_count, 2)


class SimilarityTests(unittest.TestCase):
    def test_equal_weights_average_components(self) -> None:
        score = similarity_score(1.0, 0.5, 0.0, -0.5, (1.0, 1.0, 1.0, 1.0))
        self.assertAlmostEqual(score, 0.25)

    def test_zero_weight_and_invalid_weights(self) -> None:
        self.assertAlmostEqual(similarity_score(0.7, 0.0, 0.0, 0.0, (1.0, 0.0, 0.0, 0.0)), 0.7)
        with self.assertRaises(ValueError):
            similarity_score(0.0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
