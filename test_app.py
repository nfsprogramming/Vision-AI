import pytest
import app as app_module
from app import app, sanitize_name


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_page_routes(client):
    """Verify that all core dashboard pages render successfully."""
    for path in ["/", "/analytics", "/cameras", "/settings"]:
        response = client.get(path)
        assert response.status_code == 200, f"Expected 200 for {path}, got {response.status_code}"


def test_health_endpoint(client):
    """Verify healthcheck endpoint returns 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_security_headers(client):
    """Verify security headers are present on responses."""
    response = client.get("/")
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "DENY"
    assert "Content-Security-Policy" in response.headers
    assert "Referrer-Policy" in response.headers


def test_get_attendance(client):
    """Verify attendance endpoint returns a JSON list."""
    response = client.get("/attendance")
    assert response.status_code == 200
    assert isinstance(response.get_json(), list)


def test_api_analytics(client):
    """Verify analytics API returns aggregated metrics."""
    response = client.get("/api/analytics")
    assert response.status_code == 200
    data = response.get_json()
    assert "labels" in data
    assert "data" in data
    assert "total_today" in data
    assert "total_all" in data


def test_api_settings_and_validation(client):
    """Verify settings query, update, and strict threshold bounds validation."""
    response = client.get("/api/settings")
    assert response.status_code == 200
    config = response.get_json()
    assert "MATCH_THRESHOLD" in config

    # Valid update
    update_res = client.post("/api/settings", json={"MATCH_THRESHOLD": 10})
    assert update_res.status_code == 200
    assert update_res.get_json() == {"status": "success"}

    # Verify updated
    get_res = client.get("/api/settings")
    assert get_res.get_json()["MATCH_THRESHOLD"] == 10

    # Invalid updates (out of range / wrong type)
    for bad_val in [0, -5, 999, True, "10"]:
        bad_res = client.post("/api/settings", json={"MATCH_THRESHOLD": bad_val})
        assert bad_res.status_code == 400

    # Reset back to default
    client.post("/api/settings", json={"MATCH_THRESHOLD": 8})


def test_recognize_validation(client):
    """Verify recognize endpoint rejects missing or invalid image data."""
    response = client.post("/recognize", json={})
    assert response.status_code == 400
    assert "error" in response.get_json()

    bad_b64 = client.post("/recognize", json={"image": "data:image/jpeg;base64,!!!invalid!!!"})
    assert bad_b64.status_code == 400


def test_cross_origin_post_rejected(client):
    """Verify cross-origin POST requests are denied."""
    response = client.post(
        "/api/settings",
        json={"MATCH_THRESHOLD": 8},
        headers={"Origin": "https://evil.example"},
    )
    assert response.status_code == 403


def test_api_key_enforcement(client, monkeypatch):
    """Verify ADMIN_API_KEY blocks unauthenticated API calls when configured."""
    monkeypatch.setattr(app_module, "ADMIN_API_KEY", "test-secret-key")
    assert client.get("/attendance").status_code == 401
    assert client.post("/api/settings", json={"MATCH_THRESHOLD": 8}).status_code == 401
    assert (
        client.get("/attendance", headers={"X-API-Key": "test-secret-key"}).status_code
        == 200
    )


def test_sanitize_name_prevents_csv_and_xss_injection():
    """Verify dangerous characters and formula prefixes are stripped from names."""
    assert sanitize_name("=CMD|' /C calc'!A0") == "CMD C calcA0"
    assert sanitize_name("+1234") == "1234"
    assert sanitize_name("<script>alert(1)</script>") == "scriptalert1script"
    assert sanitize_name("Alex_01") == "Alex_01"
