"""Réception et validation des webhooks GitHub."""

import hashlib
import hmac
import os
from urllib.parse import quote

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request

load_dotenv()

app = FastAPI(title="GitHub Webhook - MLOps Project")

GITHUB_WEBHOOK_SECRET = os.getenv("GITHUB_WEBHOOK_SECRET", "")
GITHUB_REPO = os.getenv("GITHUB_REPO", "")
GITHUB_BRANCH = os.getenv("GITHUB_BRANCH", "main")

PREFECT_API_URL = os.getenv(
    "PREFECT_API_URL", "http://127.0.0.1:4200/api"
).rstrip("/")
PREFECT_FLOW_NAME = os.getenv("PREFECT_FLOW_NAME", "")
PREFECT_DEPLOYMENT_NAME = os.getenv("PREFECT_DEPLOYMENT_NAME", "")


def verify_signature(payload: bytes, signature: str) -> bool:
    """Vérifie la signature HMAC SHA-256 envoyée par GitHub."""
    if not GITHUB_WEBHOOK_SECRET or not signature:
        return False

    expected_signature = "sha256=" + hmac.new(
        GITHUB_WEBHOOK_SECRET.encode("utf-8"),
        payload,
        hashlib.sha256,
    ).hexdigest()

    return hmac.compare_digest(expected_signature, signature)


async def trigger_prefect_deployment() -> dict:
    """Déclenche le déploiement Prefect configuré dans .env."""
    if not PREFECT_FLOW_NAME or not PREFECT_DEPLOYMENT_NAME:
        raise RuntimeError("Nom du flow ou du déploiement Prefect manquant.")

    flow_name = quote(PREFECT_FLOW_NAME, safe="")
    deployment_name = quote(PREFECT_DEPLOYMENT_NAME, safe="")

    async with httpx.AsyncClient(timeout=20.0) as client:
        deployment_response = await client.get(
            f"{PREFECT_API_URL}/deployments/name/"
            f"{flow_name}/{deployment_name}"
        )
        deployment_response.raise_for_status()

        deployment = deployment_response.json()
        deployment_id = deployment.get("id")

        if not deployment_id:
            raise RuntimeError("Identifiant du déploiement Prefect introuvable.")

        run_response = await client.post(
            f"{PREFECT_API_URL}/deployments/{deployment_id}/create_flow_run",
            json={},
        )
        run_response.raise_for_status()

        return run_response.json()


@app.get("/health")
async def health_check():
    """Vérifie que l'API webhook fonctionne."""
    return {"status": "ok"}


@app.post("/webhook")
async def receive_github_webhook(request: Request):
    """Reçoit, vérifie et traite un événement GitHub."""
    payload = await request.body()

    signature = request.headers.get("X-Hub-Signature-256", "")
    if not verify_signature(payload, signature):
        raise HTTPException(
            status_code=401,
            detail="Signature GitHub invalide.",
        )

    try:
        event_data = await request.json()
    except ValueError as exc:
        print("DEBUG Content-Type:", request.headers.get("content-type"))
        print("DEBUG Payload:", repr(payload))
        print("DEBUG JSON Error:", str(exc))
        raise HTTPException(
            status_code=400,
            detail="Corps JSON invalide.",
        ) from exc

    if not isinstance(event_data, dict):
        raise HTTPException(
            status_code=400,
            detail="Le corps JSON doit être un objet.",
        )

    event_type = request.headers.get("X-GitHub-Event", "")

    if event_type != "push":
        return {"status": "ignored", "reason": "Événement non pris en charge."}

    repository = event_data.get("repository", {}).get("full_name")
    if repository != GITHUB_REPO:
        return {"status": "ignored", "reason": "Dépôt non autorisé."}

    expected_ref = f"refs/heads/{GITHUB_BRANCH}"
    if event_data.get("ref") != expected_ref:
        return {"status": "ignored", "reason": "Branche non concernée."}

    try:
        flow_run = await trigger_prefect_deployment()
    except (httpx.HTTPError, RuntimeError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Impossible de déclencher Prefect : {exc}",
        ) from exc

    return {
        "status": "accepted",
        "message": "Webhook validé. Exécution Prefect déclenchée.",
        "flow_run_id": flow_run.get("id"),
    }
