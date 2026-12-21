"""Mobile-safe inference: pure Python, no numpy/sklearn required at runtime.

Loads regression weights trained offline (see tools/train_offline.py) and scores
feature dicts produced by features.py.
"""

import json
import logging
import math
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_WEIGHTS_DIR = Path(__file__).parent / "model_weights"


def sigmoid(x):
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


class Predictor:
    """Loads JSON models per bet type; spread models are keyed by league."""

    def __init__(self, weights_dir=DEFAULT_WEIGHTS_DIR):
        self.weights_dir = Path(weights_dir)
        self._cache = {}

    def _weights_for(self, bet_type, league=None):
        if bet_type not in self._cache:
            path = self.weights_dir / f"{bet_type}.json"
            if path.is_file():
                self._cache[bet_type] = json.loads(path.read_text(encoding="utf-8"))
                log.info(
                    "Loaded trained weights for bet_type=%s from %s", bet_type, path
                )
            else:
                self._cache[bet_type] = None
                log.info(
                    "No trained weights found for bet_type=%s at %s", bet_type, path
                )
        model = self._cache[bet_type]
        if bet_type == "spread" and model is not None:
            if not isinstance(model, dict) or not isinstance(
                model.get("leagues"), dict
            ):
                raise ValueError(
                    "Spread weights must contain a 'leagues' mapping; migrate the legacy model first."
                )
            if not league:
                log.warning("Cannot select spread weights without a league")
                return None
            model = model["leagues"].get(league)
            if model is None:
                log.info("No trained spread weights found for league=%s", league)
        return model

    def has_weights(self, bet_type, league=None):
        return self._weights_for(bet_type, league) is not None

    def uses_offset(self, bet_type, league=None):
        """True if the model corrects an offset (e.g. the market) rather than scoring from scratch."""
        model = self._weights_for(bet_type, league)
        return bool(model and model.get("offset"))

    def predict_probability(self, bet_type, features, league=None):
        """Returns probability in [0, 1], or None if no trained weights are available yet.

        A model with an "offset" names a feature added with a fixed coefficient of 1, so the
        weights learn a correction to it (e.g. the market's logit) rather than the whole score.
        """
        model = self._weights_for(bet_type, league)
        if model is None:
            return None

        score = model.get("bias", 0.0)
        offset = model.get("offset")
        if offset:
            if features.get(offset) is None:
                log.debug("Missing offset feature %s for bet_type=%s", offset, bet_type)
                return None
            score += features[offset]
        for name, weight in model.get("weights", {}).items():
            score += weight * features.get(name, 0.0)
        probability = sigmoid(score)
        log.debug(
            "Predicted bet_type=%s probability=%.4f features=%s",
            bet_type,
            probability,
            features,
        )
        return probability
