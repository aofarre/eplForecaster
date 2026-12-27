import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import InSeasonForecaster, PreSeasonForecaster, TeamParams, _simulate


class FixedScores:
    def __init__(self, scores):
        self.scores = iter(scores)

    def poisson(self, _mean):
        return next(self.scores)


class ProjectedPointsTests(unittest.TestCase):
    def setUp(self):
        self.params = {name: TeamParams(name) for name in ("A", "B", "C")}
        self.played = [
            {"home_team": "A", "away_team": "B", "home_goals": 2, "away_goals": 0, "result": "H"},
            {"home_team": "B", "away_team": "C", "home_goals": 1, "away_goals": 1, "result": "D"},
        ]

    def test_in_season_points_include_played_and_simulated_matches(self):
        forecaster = InSeasonForecaster("2026/27", self.params)
        forecaster.blended_params = self.params
        forecaster._played = self.played
        forecaster._remaining = [{"home_team": "A", "away_team": "B"}]
        with patch("model.np.random.default_rng", return_value=FixedScores([1, 0, 0, 2, 1, 1])):
            result = forecaster.predict(n_simulations=3)

        np.testing.assert_array_equal(result.simulated_points, [[6, 1, 1], [3, 4, 1], [4, 2, 1]])
        rows = {row["team"]: row for row in result.to_json([{"team": "A", "points": 3}])["teams"]}
        self.assertEqual(rows["A"]["proj_points"], 4.3)
        self.assertEqual(rows["B"]["proj_points"], 2.3)
        self.assertEqual(rows["C"]["proj_points"], 1.0)
        self.assertEqual(rows["A"]["points"], 3)
        self.assertEqual(sorted(row["proj_rank"] for row in rows.values()), [1, 2, 3])

    def test_completed_season_has_only_earned_points(self):
        teams, ranks, points = _simulate(self.params, self.played, [], n_simulations=2)
        self.assertEqual(teams, ["A", "B", "C"])
        np.testing.assert_array_equal(points, [[3, 1, 1], [3, 1, 1]])
        np.testing.assert_array_equal(ranks, [[1, 3, 2], [1, 3, 2]])

    def test_pre_season_forecast_passes_simulated_points_through(self):
        forecaster = PreSeasonForecaster("2026/27")
        forecaster.team_params = {name: self.params[name] for name in ("A", "B")}
        with patch("model.np.random.default_rng", return_value=FixedScores([1, 0, 0, 0])):
            result = forecaster.predict(n_simulations=1)
        rows = {row["team"]: row for row in result.to_json()["teams"]}
        self.assertEqual(rows["A"]["proj_points"], 4.0)
        self.assertEqual(rows["B"]["proj_points"], 1.0)
        self.assertIsNone(rows["A"]["points"])


if __name__ == "__main__":
    unittest.main()
