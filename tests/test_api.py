"""Automated tests for the prediction service. Run from the project root:  pytest -v

T1-T5 follow the report's test table; the others cover more invalid inputs and edge cases.
"""
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from app.app import MAX_CHARS, app

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    return app.test_client()


def post(client, payload, **kw):
    return client.post("/predict", json=payload, **kw)


# ---------------------------------------------------------------- valid input
def test_T1_valid_message(client):
    r = post(client, {"text": "My card has not arrived yet"})
    body = r.get_json()
    assert r.status_code == 200
    assert isinstance(body["intent"], str) and body["intent"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body) == {"intent", "confidence"}


def test_valid_message_is_deterministic(client):
    a = post(client, {"text": "Why was my transfer declined?"}).get_json()
    b = post(client, {"text": "Why was my transfer declined?"}).get_json()
    assert a == b


def test_special_characters_and_unicode(client):
    for text in ["¿Dónde está mi tarjeta?!! 💳", "بطاقتي لم تصل بعد", "<script>alert(1)</script>", "a" * 10]:
        r = post(client, {"text": text})
        assert r.status_code == 200, text


def test_text_with_surrounding_spaces_and_newlines(client):
    r = post(client, {"text": "   my card is lost \n\n"})
    assert r.status_code == 200


def test_text_at_the_length_limit_is_accepted(client):
    r = post(client, {"text": "card " * (MAX_CHARS // 5)})
    assert len(("card " * (MAX_CHARS // 5))) == MAX_CHARS
    assert r.status_code == 200


# ---------------------------------------------------------------- invalid input
def test_T2_missing_field(client):
    r = post(client, {})
    assert r.status_code == 400 and "text" in r.get_json()["error"]
    r = post(client, {"message": "my card is lost"})
    assert r.status_code == 400


@pytest.mark.parametrize("bad", [123, 4.5, None, True, ["my card"], {"a": 1}])
def test_T3_wrong_data_type(client, bad):
    r = post(client, {"text": bad})
    assert r.status_code == 400 and "string" in r.get_json()["error"]


def test_T4_text_too_long(client):
    r = post(client, {"text": "a" * (MAX_CHARS + 1)})
    assert r.status_code == 413


def test_empty_and_whitespace_text(client):
    for text in ["", "   ", "\n\t "]:
        r = post(client, {"text": text})
        assert r.status_code == 400, repr(text)


def test_T5_invalid_json(client):
    r = client.post("/predict", data="{not json", content_type="application/json")
    assert r.status_code == 400


def test_body_is_not_a_json_object(client):
    for payload in (["text"], "my card", 5):
        r = post(client, payload)
        assert r.status_code == 400


def test_wrong_content_type(client):
    r = client.post("/predict", data="text=my card", content_type="application/x-www-form-urlencoded")
    assert r.status_code == 400


def test_oversized_request_body(client):
    r = client.post("/predict", data=json.dumps({"text": "a" * 50_000}), content_type="application/json")
    assert r.status_code == 413


def test_wrong_http_method(client):
    assert client.get("/predict").status_code == 405
    assert client.put("/predict", json={"text": "x"}).status_code == 405


def test_unknown_route(client):
    r = client.get("/nothing-here")
    assert r.status_code == 404 and "error" in r.get_json()


def test_errors_are_json(client):
    for r in (post(client, {}), client.get("/predict"), client.get("/nope")):
        assert r.is_json and "error" in r.get_json()


# ---------------------------------------------------------------- health and model quality
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok" and body["labels"] == 77


def test_model_accuracy_through_the_api(client):
    """The deployed INT8 model, called through the API, must still be accurate on real test messages."""
    f = ROOT / "data" / "splits" / "test.csv"
    if not f.exists():
        pytest.skip("test split not found")
    df = pd.read_csv(f).sample(300, random_state=0)
    labels = json.loads((ROOT / "data" / "labels.json").read_text())
    hits = sum(post(client, {"text": t}).get_json()["intent"] == labels[y] for t, y in zip(df["text"].astype(str), df["label"]))
    acc = hits / len(df)
    print(f"API accuracy on 300 test messages: {acc:.3f}")
    assert acc >= float(os.environ.get("MIN_API_ACCURACY", "0.85"))
