"""Tests unitaires de la réception des webhooks GitHub."""

import hashlib
import hmac
import json

from fastapi.testclient import TestClient

import webhook.receiver as receiver


SECRET = "test-secret-webhook"
client = TestClient(receiver.app)


def create_signature(payload: bytes) -> str:
    """Génère une signature valide pour les tests."""
    digest = hmac.new(
        SECRET.encode("utf-8"),
        payload,
        hashlib.sha256,
    ).hexdigest()
    return f"sha256={digest}"


def setup_webhook(monkeypatch):
    """Configure les paramètres nécessaires aux tests."""
    monkeypatch.setattr(receiver, "GITHUB_WEBHOOK_SECRET", SECRET)
    monkeypatch.setattr(receiver, "GITHUB_REPO", "KhalilSedghiani03/MLOps_projet")
    monkeypatch.setattr(receiver, "GITHUB_BRANCH", "main")


def create_payload(ref="refs/heads/main"):
    """Construit un événement push GitHub de test."""
    data = {
        "ref": ref,
        "repository": {
            "full_name": "KhalilSedghiani03/MLOps_projet"
        },
    }
    return json.dumps(data).encode("utf-8")


def test_valid_webhook_triggers_prefect(monkeypatch):
    """Un push valide sur main déclenche le déploiement Prefect."""
    setup_webhook(monkeypatch)

    async def fake_trigger():
        return {"id": "test-flow-run-id"}

    monkeypatch.setattr(receiver, "trigger_prefect_deployment", fake_trigger)

    payload = create_payload()
    response = client.post(
        "/webhook",
        content=payload,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "push",
            "X-Hub-Signature-256": create_signature(payload),
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "accepted"
    assert response.json()["flow_run_id"] == "test-flow-run-id"


def test_invalid_signature_is_rejected(monkeypatch):
    """Une signature invalide doit être rejetée."""
    setup_webhook(monkeypatch)

    response = client.post(
        "/webhook",
        content=create_payload(),
        headers={
            "X-GitHub-Event": "push",
            "X-Hub-Signature-256": "sha256=invalid",
        },
    )

    assert response.status_code == 401


def test_wrong_branch_is_ignored(monkeypatch):
    """Un push sur une autre branche ne déclenche pas Prefect."""
    setup_webhook(monkeypatch)

    payload = create_payload(ref="refs/heads/develop")
    response = client.post(
        "/webhook",
        content=payload,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "push",
            "X-Hub-Signature-256": create_signature(payload),
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ignored"


def test_non_push_event_is_ignored(monkeypatch):
    """Un événement autre que push est ignoré."""
    setup_webhook(monkeypatch)

    payload = create_payload()
    response = client.post(
        "/webhook",
        content=payload,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "issues",
            "X-Hub-Signature-256": create_signature(payload),
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ignored"


def test_wrong_repository_is_ignored(monkeypatch):
    """Un événement provenant d'un autre dépôt est ignoré."""
    setup_webhook(monkeypatch)

    data = {
        "ref": "refs/heads/main",
        "repository": {"full_name": "autre-utilisateur/autre-depot"},
    }
    payload = json.dumps(data).encode("utf-8")

    response = client.post(
        "/webhook",
        content=payload,
        headers={
            "Content-Type": "application/json",
            "X-GitHub-Event": "push",
            "X-Hub-Signature-256": create_signature(payload),
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ignored"
