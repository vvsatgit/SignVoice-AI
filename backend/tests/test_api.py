from fastapi.testclient import TestClient

from app.main import create_app
from helpers import empty_frame, make_frame, make_sample_frames


def test_health_and_untrained_model_status(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database_ok"] is True
    assert body["model_loaded"] is False
    assert body["service"] == "SignVoice AI backend"

    status = client.get("/api/model/status").json()
    assert status["trained"] is False
    assert status["labels"] == []
    assert status["message"] == "Model not trained"
    assert status["feature_dim"] == 178

    evaluate = client.post("/api/model/evaluate")
    assert evaluate.status_code == 409

    training = client.get("/api/training/status").json()
    assert training["status"] == "idle"


def test_training_cannot_start_without_a_dataset(client):
    response = client.post("/api/model/train", json={"epochs": 2, "batch_size": 4, "seq_len": 12})
    assert response.status_code == 400
    assert "At least two different signs" in response.json()["detail"]
    assert client.get("/api/training/status").json()["status"] == "idle"


def test_sentence_endpoint(client):
    response = client.post("/api/sentence/generate", json={"tokens": ["I", "WATER", "NEED"], "language": "en"})
    assert response.status_code == 200
    body = response.json()
    assert body["sentence"] == "I need water."
    assert body["tokens"] == ["I", "WATER", "NEED"]
    assert body["editable"] is True

    tamil = client.post("/api/sentence/generate", json={"tokens": ["I", "DOCTOR", "NEED"], "language": "ta"})
    assert tamil.status_code == 200
    assert tamil.json()["sentence"] == "எனக்கு மருத்துவர் தேவை."

    empty = client.post("/api/sentence/generate", json={"tokens": [], "language": "en"})
    assert empty.status_code == 200
    assert empty.json()["sentence"] == ""

    invalid_language = client.post("/api/sentence/generate", json={"tokens": ["HELLO"], "language": "fr"})
    assert invalid_language.status_code == 422
    assert "language" in invalid_language.json()["detail"].lower()


def test_sign_library_and_custom_signs(client):
    library = client.get("/api/signs").json()
    assert library["total"] == 20
    assert library["trained_count"] == 0
    assert library["vocabulary_count"] == 20
    by_label = {item["label"]: item for item in library["items"]}
    assert "HELLO" in by_label and "THANK YOU" in by_label and "WATER" in by_label
    assert by_label["HELLO"]["meaning"].startswith("A greeting")
    assert by_label["HELLO"]["status"] == "no_data"
    assert by_label["HELLO"]["recognition_supported"] is False
    assert by_label["HELLO"]["sample_count"] == 0
    assert by_label["HELLO"]["reference_media"] is None

    created = client.post(
        "/api/signs",
        json={"name": "Good morning", "meaning": "A greeting used in the morning.", "category": "Greeting"},
    )
    assert created.status_code == 201
    item = created.json()["item"]
    assert item["label"] == "GOOD MORNING"
    assert item["name"] == "Good Morning"
    assert item["is_custom"] is True
    assert item["status"] == "no_data"

    duplicate = client.post("/api/signs", json={"name": "good_morning", "meaning": "Duplicate entry."})
    assert duplicate.status_code == 400
    assert "already exists" in duplicate.json()["detail"]

    starter_duplicate = client.post("/api/signs", json={"name": "Water", "meaning": "Duplicate starter sign."})
    assert starter_duplicate.status_code == 400

    invalid = client.post("/api/signs", json={"name": "1 invalid!", "meaning": "Should fail."})
    assert invalid.status_code == 400

    searched = client.get("/api/signs", params={"q": "morning"}).json()
    assert searched["total"] == 1
    assert searched["items"][0]["label"] == "GOOD MORNING"
    assert client.get("/api/signs").json()["vocabulary_count"] == 21


def test_settings_validation_and_persistence(config, client):
    defaults = client.get("/api/settings").json()
    assert defaults["confidence_threshold"] == 0.7
    assert defaults["language"] == "en"
    assert defaults["auto_speak"] is False
    assert defaults["theme"] == "dark"
    assert defaults["save_history"] is True

    updated = client.put(
        "/api/settings",
        json={
            "confidence_threshold": 0.82,
            "language": "ta",
            "auto_speak": False,
            "speech_rate": 1.25,
            "theme": "light",
            "show_face": True,
            "sentence_pause_seconds": 2.5,
        },
    )
    assert updated.status_code == 200
    body = updated.json()
    assert body["confidence_threshold"] == 0.82
    assert body["language"] == "ta"
    assert body["auto_speak"] is False
    assert body["theme"] == "light"
    assert body["show_face"] is True
    assert body["sentence_pause_seconds"] == 2.5
    # Unrelated defaults are preserved.
    assert body["show_hands"] is True

    for bad_payload in (
        {"confidence_threshold": 1.5},
        {"speech_rate": 9},
        {"language": "fr"},
        {"theme": "neon"},
        {"unknown_setting": True},
    ):
        assert client.put("/api/settings", json=bad_payload).status_code == 422

    # A fresh app instance reading the same SQLite database sees the saved settings.
    with TestClient(create_app(config)) as second_client:
        persisted = second_client.get("/api/settings").json()
        assert persisted["confidence_threshold"] == 0.82
        assert persisted["language"] == "ta"
        assert persisted["theme"] == "light"


def test_dataset_sample_endpoints(client):
    frames = make_sample_frames("HELLO", 30)
    created = client.post(
        "/api/dataset/samples",
        json={"label": "Hello", "signer_id": "signer-1", "frames": frames, "frames_per_second": 12},
    )
    assert created.status_code == 201
    sample = created.json()["sample"]
    assert sample["label"] == "HELLO"
    assert sample["frame_count"] == 30
    assert sample["feature_version"] == "signvoice-landmarks-v1"
    assert sample["signer_id"] == "signer-1"
    assert created.json()["stats"]["per_label"]["HELLO"] == 1

    stats = client.get("/api/dataset/stats").json()
    assert stats["total_samples"] == 1
    assert stats["num_labels"] == 1
    assert stats["num_signers"] == 1

    library = {item["label"]: item for item in client.get("/api/signs").json()["items"]}
    assert library["HELLO"]["sample_count"] == 1
    assert library["HELLO"]["status"] == "needs_training"
    assert library["HELLO"]["recognition_supported"] is False

    listed = client.get("/api/dataset/samples", params={"label": "hello"}).json()
    assert listed["total"] == 1
    assert listed["items"][0]["sample_id"] == sample["sample_id"]
    assert client.get("/api/dataset/samples", params={"label": "WATER"}).json()["total"] == 0

    # A label typed during collection becomes a custom sign in the library.
    wave_frames = make_sample_frames("WATER", 30)
    wave = client.post(
        "/api/dataset/samples",
        json={"label": "Wave", "signer_id": "signer-2", "frames": wave_frames},
    )
    assert wave.status_code == 201
    wave_sample = wave.json()["sample"]
    assert wave_sample["label"] == "WAVE"
    library = {item["label"]: item for item in client.get("/api/signs").json()["items"]}
    assert "WAVE" in library
    assert library["WAVE"]["is_custom"] is True
    assert library["WAVE"]["sample_count"] == 1

    # Rejections: invalid label, no hand landmarks, too few frames.
    bad_label = client.post(
        "/api/dataset/samples",
        json={"label": "1 bad", "signer_id": "s1", "frames": frames},
    )
    assert bad_label.status_code == 400

    no_hands = [empty_frame() for _ in range(30)]
    no_hand_response = client.post(
        "/api/dataset/samples",
        json={"label": "HELLO", "signer_id": "s1", "frames": no_hands},
    )
    assert no_hand_response.status_code == 400
    assert "detected hand" in no_hand_response.json()["detail"]

    too_few = client.post(
        "/api/dataset/samples",
        json={"label": "HELLO", "signer_id": "s1", "frames": frames[:4]},
    )
    assert too_few.status_code == 422

    deleted = client.delete(f"/api/dataset/samples/{sample['sample_id']}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert deleted.json()["stats"]["per_label"].get("HELLO", 0) == 0
    assert client.delete(f"/api/dataset/samples/{sample['sample_id']}").status_code == 404
    assert client.delete("/api/dataset/samples/not-a-real-sample").status_code == 404


def test_history_crud_search_stats_export_and_persistence(config, client):
    first = client.post(
        "/api/history",
        json={
            "tokens": ["I", "WATER", "NEED"],
            "generated_sentence": "I need water.",
            "final_sentence": "I need water.",
            "confidence": 0.8,
            "language": "en",
        },
    )
    assert first.status_code == 201
    first_item = first.json()["item"]
    assert first_item["tokens"] == ["I", "WATER", "NEED"]
    assert first_item["confidence"] == 0.8

    second = client.post(
        "/api/history",
        json={
            "tokens": ["I", "DOCTOR", "NEED"],
            "generated_sentence": "I need a doctor.",
            "final_sentence": "I need a doctor.",
            "confidence": 0.6,
            "language": "ta",
        },
    )
    assert second.status_code == 201
    second_id = second.json()["item"]["id"]

    listing = client.get("/api/history").json()
    assert listing["total"] == 2
    assert len(listing["items"]) == 2

    searched = client.get("/api/history", params={"q": "doctor"}).json()
    assert searched["total"] == 1
    assert searched["items"][0]["id"] == second_id

    stats = client.get("/api/history/stats").json()
    assert stats["total_translations"] == 2
    assert stats["average_confidence"] == 0.7
    assert {entry["label"] for entry in stats["top_signs"]} >= {"WATER", "DOCTOR"}

    # Editing the final sentence and language updates the same record (no duplicate).
    patched = client.patch(
        f"/api/history/{first_item['id']}",
        json={"final_sentence": "I really need water.", "language": "ta"},
    )
    assert patched.status_code == 200
    assert patched.json()["item"]["final_sentence"] == "I really need water."
    assert patched.json()["item"]["language"] == "ta"
    assert client.get("/api/history", params={"q": "really"}).json()["total"] == 1
    assert client.patch("/api/history/999999", json={"final_sentence": "Missing."}).status_code == 404

    export = client.get("/api/history/export.csv")
    assert export.status_code == 200
    assert export.headers["content-type"].startswith("text/csv")
    assert "attachment" in export.headers["content-disposition"]
    csv_text = export.content.decode("utf-8-sig")
    assert csv_text.splitlines()[0] == "id,timestamp,tokens,generated_sentence,final_sentence,confidence,language"
    assert "I really need water." in csv_text
    assert "I | WATER | NEED" in csv_text

    # Persistence across a fresh application instance using the same SQLite file.
    with TestClient(create_app(config)) as second_client:
        persisted = second_client.get("/api/history").json()
        assert persisted["total"] == 2
        assert any(item["final_sentence"] == "I really need water." for item in persisted["items"])

    invalid = client.post("/api/history", json={"tokens": [], "final_sentence": "   ", "confidence": 0.5, "language": "en"})
    assert invalid.status_code == 422
    assert client.post(
        "/api/history",
        json={"tokens": ["HELLO"], "final_sentence": "Hello.", "confidence": 2.0, "language": "en"},
    ).status_code == 422

    deleted = client.delete(f"/api/history/{second_id}")
    assert deleted.status_code == 200
    assert client.delete(f"/api/history/{second_id}").status_code == 404
    assert client.get("/api/history").json()["total"] == 1

    cleared = client.delete("/api/history")
    assert cleared.status_code == 200
    assert cleared.json()["deleted"] == 1
    assert client.get("/api/history").json()["total"] == 0
    assert client.get("/api/history/stats").json()["total_translations"] == 0


def test_unknown_routes_and_missing_frontend_build(client):
    api_404 = client.get("/api/does-not-exist")
    assert api_404.status_code == 404
    assert api_404.json()["detail"] == "Not Found"
    frontend_missing = client.get("/")
    assert frontend_missing.status_code == 404
    assert "Frontend build not found" in frontend_missing.json()["detail"]


def test_websocket_recognition_untrained_protocol(client):
    with client.websocket_connect("/ws/recognition") as websocket:
        status = websocket.receive_json()
        assert status["type"] == "status"
        assert status["model_loaded"] is False
        assert status["labels"] == []
        assert status["feature_version"] == "signvoice-landmarks-v1"
        assert status["config"]["seq_len"] == 30
        assert status["config"]["confidence_threshold"] == 0.7

        websocket.send_json({"type": "frame", "frame": make_frame("HELLO")})
        prediction = websocket.receive_json()
        assert prediction["type"] == "prediction"
        assert prediction["model_loaded"] is False
        assert prediction["hands_detected"] is True
        assert prediction["hand_count"] == 1
        assert prediction["buffer_fill"] == 1
        assert prediction["buffer_size"] == 30
        assert prediction["prediction"] is None
        assert prediction["tokens"] == []
        assert prediction["committed_token"] is None

        ws = websocket
        ws.send_text("not-json")
        error = ws.receive_json()
        assert error["type"] == "error" and error["code"] == "invalid_json"

        ws.send_json({"type": "frame", "frame": {"hands": "bad"}})
        error = ws.receive_json()
        assert error["type"] == "error" and error["code"] == "invalid_frame"

        ws.send_json({"type": "frame", "frame": empty_frame()})
        no_hands = ws.receive_json()
        assert no_hands["type"] == "prediction"
        assert no_hands["hands_detected"] is False

        ws.send_json({"type": "config", "confidence_threshold": 0.85, "min_stable_seconds": 0.5})
        applied = ws.receive_json()
        assert applied["type"] == "config_applied"
        assert applied["config"]["confidence_threshold"] == 0.85
        assert applied["config"]["min_stable_predictions"] == 6

        ws.send_json({"type": "config", "confidence_threshold": 5})
        error = ws.receive_json()
        assert error["type"] == "error" and error["code"] == "invalid_config"

        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"

        ws.send_json({"type": "reset"})
        reset = ws.receive_json()
        assert reset["type"] == "reset" and reset["tokens"] == []

        ws.send_json({"type": "undo"})
        undo = ws.receive_json()
        assert undo["type"] == "undo" and undo["tokens"] == []

        ws.send_json({"type": "unknown-kind"})
        error = ws.receive_json()
        assert error["type"] == "error" and error["code"] == "unsupported_type"


def test_websocket_training_state_stream(client):
    with client.websocket_connect("/ws/training") as websocket:
        initial = websocket.receive_json()
        assert initial["type"] == "training_update"
        assert initial["status"] == "idle"
        assert "logs" in initial
        websocket.send_text("ping")
        pong = websocket.receive_json()
        assert pong["type"] == "pong"
