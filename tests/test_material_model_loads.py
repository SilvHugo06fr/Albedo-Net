"""Le classifieur livré se charge (empreinte et version vérifiées) et répond."""
import numpy as np

from materials import CLASSIFIABLE_MATERIALS, classify_material


def test_classifier_loads_and_predicts():
    patch = np.random.default_rng(0).random((3, 64, 64)).astype("float32")
    result = classify_material(patch)
    assert result.material in CLASSIFIABLE_MATERIALS
    assert 0.0 <= result.proba_max <= 1.0
