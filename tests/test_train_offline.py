import json
import sys

import numpy as np
import pytest

from tools import train_offline


def test_training_updates_only_the_selected_league(tmp_path, monkeypatch):
    path = tmp_path / "spread.json"
    nfl_model = {"bias": 1.0, "weights": {"ppg_diff": 0.1}}
    college_model = {"bias": -1.0, "weights": {"ppg_diff": -0.1}}
    path.write_text(json.dumps({"leagues": {"nfl": nfl_model}}), encoding="utf-8")
    monkeypatch.setattr(train_offline, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(train_offline, "HistoryStore", lambda db: None)
    monkeypatch.setattr(train_offline, "build_spread_dataset", lambda store, league: (np.zeros((1, 1)), np.ones(1)))
    monkeypatch.setattr(train_offline, "train_logistic_regression", lambda *args: college_model)
    monkeypatch.setattr(sys, "argv", ["train_offline.py", "--league", "college-football", "--min-samples", "1"])

    train_offline.main()

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "leagues": {"nfl": nfl_model, "college-football": college_model}
    }

    updated_nfl = {"bias": 2.0, "weights": {"ppg_diff": 0.2}}
    monkeypatch.setattr(train_offline, "train_logistic_regression", lambda *args: updated_nfl)
    monkeypatch.setattr(sys, "argv", ["train_offline.py", "--league", "nfl", "--min-samples", "1"])
    train_offline.main()
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "leagues": {"nfl": updated_nfl, "college-football": college_model}
    }


def test_training_does_not_overwrite_legacy_model(tmp_path, monkeypatch):
    path = tmp_path / "spread.json"
    legacy = '{"bias": 1.0, "weights": {}}'
    path.write_text(legacy, encoding="utf-8")
    monkeypatch.setattr(train_offline, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(train_offline, "HistoryStore", lambda db: None)
    monkeypatch.setattr(train_offline, "build_spread_dataset", lambda store, league: (np.zeros((1, 1)), np.ones(1)))
    monkeypatch.setattr(train_offline, "train_logistic_regression", lambda *args: {})
    monkeypatch.setattr(sys, "argv", ["train_offline.py", "--min-samples", "1"])

    with pytest.raises(ValueError, match="migrate"):
        train_offline.main()
    assert path.read_text(encoding="utf-8") == legacy
