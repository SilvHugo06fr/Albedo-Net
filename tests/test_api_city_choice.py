"""Tests du choix manuel du modèle (/api/cities, paramètre `city`) et des
messages d'erreur destinés aux utilisateurs. Aucun réseau, aucun checkpoint."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import main
from config import CITY_MODELS, RURAL_MODELS
from test_api_single_integration import (
    _fake_calibration,
    _fake_fetch_result,
    _fake_geocode_found,
    _fake_material_result,
)


@pytest.fixture
def client():
    return TestClient(main.app)


def _nominal_patches():
    return (
        patch("main.geocode_address", return_value=_fake_geocode_found()),
        patch("main._resolve_city_key_auto", return_value="marseille"),
        patch("main.fetch_building_and_ortho", return_value=_fake_fetch_result()),
        patch("main.extract_raw_and_normalized_patch", return_value=("raw", "norm", 0.0)),
        patch("main.predict_albedo", return_value=0.30),
        patch("main.classify_material", return_value=_fake_material_result()),
        patch("main.calibrate_albedo", return_value=_fake_calibration()),
        patch("main._ortho_to_data_url", return_value=None),
    )


def test_cities_lists_every_model_including_rural(client):
    body = client.get("/api/cities").json()
    keys = {c["key"] for c in body["cities"]}
    assert keys == set(CITY_MODELS)
    rural = {c["key"] for c in body["cities"] if c["rural"]}
    assert rural == set(RURAL_MODELS)
    assert all(isinstance(c["downloaded"], bool) for c in body["cities"])


def test_single_unknown_city_returns_400(client):
    resp = client.get("/api/single", params={"address": "10 rue X", "city": "atlantide"})
    assert resp.status_code == 400


def test_single_city_overrides_automatic_choice(client):
    p = _nominal_patches()
    with p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]:
        body = client.get(
            "/api/single",
            params={"address": "10 rue X", "city": "provence_rurale"},
        ).json()
    assert body["model_used"] == "provence_rurale"


def test_single_without_city_keeps_automatic_choice(client):
    p = _nominal_patches()
    with p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]:
        body = client.get("/api/single", params={"address": "10 rue X"}).json()
    assert body["model_used"] == "marseille"


def test_single_no_building_message_tells_user_what_to_do(client):
    with (
        patch("main.geocode_address", return_value=_fake_geocode_found()),
        patch("main._resolve_city_key_auto", return_value="paris"),
        patch("main.fetch_building_and_ortho", return_value=_fake_fetch_result(confidence="none")),
        patch("main._ortho_to_data_url", return_value=None),
    ):
        body = client.get("/api/single", params={"address": "Place X"}).json()
    assert body["albedo"] is None
    assert "numéro" in body["error"]


def test_single_missing_checkpoint_explains_how_to_download(client):
    p = _nominal_patches()
    with (
        p[0], p[1], p[2], p[3], p[5], p[6], p[7],
        patch("main.predict_albedo", side_effect=FileNotFoundError("absent")),
        patch("main.get_checkpoint_path", return_value="/chemin/inexistant/best_finetune.pt"),
    ):
        body = client.get("/api/single", params={"address": "10 rue X"}).json()
    assert body["albedo"] is None
    assert "download_checkpoints.py" in body["error"]
