"""Liste de référence des clés de villes et contrôle de cohérence entre modules."""
from __future__ import annotations

from config import CITY_MODELS

# Source canonique : toute ville ayant un modele entraine (checkpoint .pt).
# Ne PAS redupliquer cette liste ailleurs -- importer CANONICAL_CITY_KEYS.
CANONICAL_CITY_KEYS: frozenset[str] = frozenset(CITY_MODELS)

# ──────────────────────────────────────────────────────────────────────────
# Exceptions documentees -- tout ecart au principe "les 4 modules doivent
# couvrir exactement CANONICAL_CITY_KEYS" doit etre declare ici.
# ──────────────────────────────────────────────────────────────────────────

# "provence_rurale" n'est pas une commune : pas de scan de calibration
# ilot de chaleur dedie (cf. heat_island_calibration.py, DEFAULT_*_THRESHOLD
# volontairement pessimistes servent de repli). A retirer de cette
# exception le jour ou une vraie calibration existe pour ce modele.
CITIES_WITHOUT_HEAT_ISLAND_CALIBRATION: frozenset[str] = frozenset({"provence_rurale"})

EXTRA_SCRAPING_ONLY_CITY_KEYS: frozenset[str] = frozenset({
    "rouen", "reims", "dijon", "bordeaux", "rennes", "amiens", "caen",
    "toulon", "aix_en_provence", "bayonne", "pau", "brest",
})

# "provence_rurale" n'a pas de centre-ville ponctuel pertinent (ce n'est pas
# une commune) -- absence volontaire de confidence.CITY_CENTERS_APPROX,
# le signal de distance est simplement ignore pour ce modele (cf. docstring
# confidence.py).
CITIES_WITHOUT_APPROX_CENTER: frozenset[str] = frozenset({"provence_rurale"})
