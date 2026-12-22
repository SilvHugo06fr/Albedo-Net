"""Score de confiance d'une prédiction (haute, moyenne ou faible).

C'est une indication de fiabilité, pas une marge d'erreur mesurée sur le terrain.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from math import asin, cos, radians, sin, sqrt
from typing import Optional

logger = logging.getLogger("albedo.app.confidence")

# ──────────────────────────────────────────────────────────────────────────
# Ponderation des signaux -- calibree a l'oeil (meme logique de prudence
# que materials.py / heat_island_calibration.py / postprocess_plausibility.py
# : explicite, ajustable, PAS statistiquement validee).
# ──────────────────────────────────────────────────────────────────────────

PENALTY_BUILDING_MATCH_MEDIUM: int = 15
PENALTY_BUILDING_MATCH_NONE: int = 100  # garde-fou -- ne devrait pas arriver ici (pas d'albedo si "none")
PENALTY_MATERIAU_SUSPECT: int = 30
PENALTY_MATERIAU_SANS_REFERENCE: int = 5  # "indetermine" -- pas suspect, juste moins d'info disponible
PENALTY_NODATA_MAX: int = 20   # penalite si nodata_ratio est au maximum autorise (proche du seuil de rejet)
PENALTY_DISTANCE_CENTRE_VILLE: int = 10
DISTANCE_WARNING_KM: float = 20.0  # seuil approximatif pour un batiment considere comme tres excentre
PENALTY_MATERIAU_PROBA_FAIBLE: int = 15  # cf. materials.py v3.0 -- classifieur ML peu sur de sa prediction

# Seuil de probabilite (predict_proba, classifieur RandomForest de
# materials.py v3.0) en-dessous duquel une prediction materiau, bien que
# tranchee, est consideree peu fiable. DOIT rester coherent avec
# materials.MIN_RELIABLE_PROBA -- les deux existent separement (pas
# d'import croise pour eviter un couplage dur entre les deux modules),
# mais un changement de l'un doit s'accompagner d'une revue de l'autre.
MATERIAU_PROBA_WARNING: float = 0.6

# Verification runtime (pas un import croise dur au niveau module, pour ne
# pas creer de dependance de chargement entre confidence.py et materials.py --
# cf. discussion ci-dessus). Import local + try/except : si materials.py
# n'est pas encore chargeable (ex. modele .joblib absent, cf.
# materials._ModelCache._load), on ne veut pas faire planter confidence.py
# pour autant, ce module doit rester utilisable independamment. Le but est
# uniquement de detecter une desynchronisation SILENCIEUSE des deux
# constantes (bug potentiel deja signale dans la docstring ci-dessus).
def _check_materiau_proba_threshold_sync() -> None:
    try:
        from materials import MIN_RELIABLE_PROBA
    except Exception:
        logger.debug(
            "Impossible de verifier la coherence MATERIAU_PROBA_WARNING vs "
            "materials.MIN_RELIABLE_PROBA (import materials.py a echoue) -- "
            "ignore, ce module reste utilisable independamment."
        )
        return
    if MIN_RELIABLE_PROBA != MATERIAU_PROBA_WARNING:
        logger.warning(
            "DESYNCHRONISATION DETECTEE : confidence.MATERIAU_PROBA_WARNING=%.2f "
            "!= materials.MIN_RELIABLE_PROBA=%.2f. Ces deux constantes existent "
            "separement par choix (pas d'import croise dur), mais un changement "
            "de l'une doit s'accompagner d'une revue de l'autre (cf. commentaire "
            "au-dessus de MATERIAU_PROBA_WARNING). Verifier si ce changement est "
            "delibere ou si l'une des deux constantes a ete oubliee lors d'une "
            "mise a jour.",
            MATERIAU_PROBA_WARNING, MIN_RELIABLE_PROBA,
        )


_check_materiau_proba_threshold_sync()

# Bornes de score -> niveau. >= 80 haute, [55,80) moyenne, < 55 faible.
SCORE_THRESHOLDS: dict[str, int] = {"haute": 80, "moyenne": 55}

# Coordonnees APPROXIMATIVES du centre-ville de chaque cle CITY_MODELS (cf.
# config.py) -- pas une valeur officielle/precise, juste un point de
# reference grossier pour detecter un batiment tres excentre par rapport a
# la zone probable d'entrainement du modele. A NE PAS utiliser pour autre
# chose qu'un signal faible dans ce score composite.
CITY_CENTERS_APPROX: dict[str, tuple[float, float]] = {
    "paris": (48.8566, 2.3522),
    "lyon": (45.7640, 4.8357),
    "marseille": (43.2965, 5.3698),
    "toulouse": (43.6047, 1.4442),
    "nice": (43.7102, 7.2620),
    "nantes": (47.2184, -1.5536),
    "strasbourg": (48.5734, 7.7521),
    "montpellier": (43.6108, 3.8767),
    "lille": (50.6292, 3.0573),
    "grenoble": (45.1885, 5.7245),
    "clermont": (45.7772, 3.0870),
    "metz": (49.1193, 6.1757),
    "tours": (47.3941, 0.6848),
    "rouen": (49.4432, 1.0999),
    "reims": (49.2583, 4.0317),
    "dijon": (47.3220, 5.0415),
    "bordeaux": (44.8378, -0.5792),
    "rennes": (48.1173, -1.6778),
    "amiens": (49.8941, 2.2958),
    "caen": (49.1829, -0.3707),
    "toulon": (43.1242, 5.9280),
    "aix_en_provence": (43.5297, 5.4474),
    "bayonne": (43.4929, -1.4748),
    "pau": (43.2951, -0.3708),
    "brest": (48.3904, -4.4861),
    # "provence_rurale" volontairement absent : pas une ville, pas de centre
    # ponctuel pertinent -- ce signal est simplement ignore pour ce modele
    # (city_key present mais absent de ce dict -> pas de penalite appliquee).
}


@dataclass
class ConfidenceResult:
    score: int  # 0-100, PAS une probabilite calibree
    niveau: str  # "haute" / "moyenne" / "faible"
    raisons: list[str] = field(default_factory=list)  # explications lisibles des penalites appliquees


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1_r, lon1_r, lat2_r, lon2_r = map(radians, (lat1, lon1, lat2, lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = sin(dlat / 2) ** 2 + cos(lat1_r) * cos(lat2_r) * sin(dlon / 2) ** 2
    return 6371.0 * 2 * asin(sqrt(a))


def compute_confidence(
    plausibilite_materiau: Optional[str],
    building_match_confidence: Optional[str] = None,
    nodata_ratio: Optional[float] = None,
    city_key: Optional[str] = None,
    building_lat: Optional[float] = None,
    building_lon: Optional[float] = None,
    material_proba_max: Optional[float] = None,
) -> ConfidenceResult:
    """Calcule un score de confiance composite (0-100) pour UNE prediction.

    Tous les arguments sont optionnels sauf plausibilite_materiau : chaque
    signal absent (None) est simplement ignore (pas de penalite ni bonus),
    pour que cette fonction reste utilisable a l'identique dans les 3 modes
    de l'app (adresse unique/lot : building_match_confidence dispo ; zone :
    absent -- cf. docstring module).
    """
    score = 100
    raisons: list[str] = []

    if building_match_confidence == "medium":
        score -= PENALTY_BUILDING_MATCH_MEDIUM
        raisons.append(
            f"batiment associe par proximite, pas par correspondance exacte "
            f"(-{PENALTY_BUILDING_MATCH_MEDIUM})"
        )
    elif building_match_confidence == "none":
        score -= PENALTY_BUILDING_MATCH_NONE
        raisons.append("aucun batiment fiable associe -- score invalide")

    if plausibilite_materiau == "suspecte_reclassification":
        score -= PENALTY_MATERIAU_SUSPECT
        raisons.append(
            f"albedo incoherent avec le materiau estime, probable confusion "
            f"materiau (-{PENALTY_MATERIAU_SUSPECT})"
        )
    elif plausibilite_materiau == "sans_reference":
        score -= PENALTY_MATERIAU_SANS_REFERENCE
        raisons.append(
            f"materiau indetermine, pas de plage de reference pour "
            f"sanity-check (-{PENALTY_MATERIAU_SANS_REFERENCE})"
        )

    if material_proba_max is not None and material_proba_max < MATERIAU_PROBA_WARNING:
        score -= PENALTY_MATERIAU_PROBA_FAIBLE
        raisons.append(
            f"classifieur materiau peu sur de sa prediction "
            f"(probabilite={material_proba_max:.0%}), risque de confusion "
            f"(-{PENALTY_MATERIAU_PROBA_FAIBLE})"
        )

    if nodata_ratio is not None and nodata_ratio > 0:
        penalty = round(PENALTY_NODATA_MAX * min(nodata_ratio, 1.0) / 0.10)
        if penalty > 0:
            score -= penalty
            raisons.append(f"{nodata_ratio:.0%} de pixels nodata dans le patch (-{penalty})")

    if city_key and building_lat is not None and building_lon is not None:
        center = CITY_CENTERS_APPROX.get(city_key)
        if center:
            dist_km = _haversine_km(building_lat, building_lon, center[0], center[1])
            if dist_km > DISTANCE_WARNING_KM:
                score -= PENALTY_DISTANCE_CENTRE_VILLE
                raisons.append(
                    f"batiment a ~{dist_km:.0f} km du centre-ville de reference du "
                    f"modele '{city_key}' (signal grossier, -{PENALTY_DISTANCE_CENTRE_VILLE})"
                )

    score = max(0, min(100, score))

    if score >= SCORE_THRESHOLDS["haute"]:
        niveau = "haute"
    elif score >= SCORE_THRESHOLDS["moyenne"]:
        niveau = "moyenne"
    else:
        niveau = "faible"

    if not raisons:
        raisons.append("aucun signal de degradation detecte")

    return ConfidenceResult(score=score, niveau=niveau, raisons=raisons)