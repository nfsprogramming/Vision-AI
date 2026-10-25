import os
import pytest
from app import app, get_config, save_config

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_page_routes(client):
    """Verify that all core dashboard pages render successfully."""
    for path in ['/', '/analytics', '/cameras', '/settings']:
        response = client.get(path)
        assert response.status_code == 200, f"Expected 200 for {path}, got {response.status_code}"

def test_get_attendance(client):
    """Verify attendance endpoint returns a JSON list."""
    response = client.get('/attendance')
    assert response.status_code == 200
    assert isinstance(response.get_json(), list)

def test_api_analytics(client):
    """Verify analytics API returns aggregated metrics."""
    response = client.get('/api/analytics')
    assert response.status_code == 200
    data = response.get_json()
    assert 'labels' in data
    assert 'data' in data
    assert 'total_today' in data
    assert 'total_all' in data

def test_api_settings(client):
    """Verify settings can be queried and updated via API."""
    response = client.get('/api/settings')
    assert response.status_code == 200
    config = response.get_json()
    assert 'MATCH_THRESHOLD' in config

    # Update threshold
    update_res = client.post('/api/settings', json={'MATCH_THRESHOLD': 10})
    assert update_res.status_code == 200
    assert update_res.get_json() == {'status': 'success'}

    # Verify updated
    get_res = client.get('/api/settings')
    assert get_res.get_json()['MATCH_THRESHOLD'] == 10

    # Reset back to default
    client.post('/api/settings', json={'MATCH_THRESHOLD': 8})

def test_recognize_validation(client):
    """Verify recognize endpoint rejects requests without image data."""
    response = client.post('/recognize', json={})
    assert response.status_code == 400
    assert 'error' in response.get_json()
