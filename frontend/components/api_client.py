"""HTTP client used by the Streamlit pages to call the FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


class ApiError(Exception):
    def __init__(self, message: str, status_code: int | None = None, payload: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.payload = payload


def _error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return f"Error {response.status_code}"
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, list):  # request validation errors
        return " ; ".join(f"{'.'.join(map(str, e.get('loc', [])[1:]))}: {e.get('msg', '')}" for e in detail)
    return str(detail or f"Error {response.status_code}")


class ApiClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 300.0) -> None:
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers={"X-API-Key": api_key}, timeout=timeout)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise ApiError("The IndusAI API is unreachable. Check that the backend is running (BACKEND_URL).") from exc
        except httpx.TimeoutException as exc:
            raise ApiError("The API did not answer in time.") from exc
        if response.is_error:
            payload = response.json() if response.headers.get("content-type", "").startswith("application/json") else None
            raise ApiError(_error_message(response), response.status_code, payload)
        if response.status_code == 204:
            return None
        if response.headers.get("content-type", "").startswith("application/pdf"):
            return response.content
        return response.json()

    # -- system ----------------------------------------------------------------------------
    def alive(self) -> bool:
        try:
            return self._client.get("/health", timeout=3).is_success
        except httpx.HTTPError:
            return False

    def health(self, check_llm: bool = True) -> dict:
        return self._request("GET", "/api/system/health", params={"check_llm": check_llm})

    def pipeline(self) -> dict:
        return self._request("GET", "/api/system/pipeline")

    def evaluations(self) -> list[dict]:
        return self._request("GET", "/api/system/evaluations")

    def evaluation(self, name: str) -> dict:
        return self._request("GET", f"/api/system/evaluations/{name}")

    # -- documents -------------------------------------------------------------------------
    def documents(self, collection: str | None = None) -> list[dict]:
        return self._request("GET", "/api/documents", params={"collection": collection} if collection else None)

    def upload_document(self, filename: str, data: bytes, category: str | None, source_url: str | None) -> dict:
        form = {k: v for k, v in {"category": category, "source_url": source_url}.items() if v}
        return self._request("POST", "/api/documents", files={"file": (filename, data, "application/pdf")}, data=form)

    def import_corpus(self) -> dict:
        return self._request("POST", "/api/documents/import-corpus")

    def update_document(self, document_id: int, changes: dict) -> dict:
        return self._request("PATCH", f"/api/documents/{document_id}", json=changes)

    def delete_document(self, document_id: int) -> None:
        self._request("DELETE", f"/api/documents/{document_id}")

    def reindex_document(self, document_id: int) -> dict:
        return self._request("POST", f"/api/documents/{document_id}/reindex")

    def document_file(self, document_id: int) -> bytes:
        return self._request("GET", f"/api/documents/{document_id}/file")

    def page_image(self, document_id: int, page: int, zoom: float = 1.5) -> bytes:
        try:
            response = self._client.get(f"/api/documents/{document_id}/pages/{page}/image", params={"zoom": zoom})
        except httpx.HTTPError as exc:
            raise ApiError("The page preview could not be loaded.") from exc
        if response.is_error:
            raise ApiError(_error_message(response), response.status_code)
        return response.content

    def document_text(self, document_id: int, stage: str, parsing_mode: str | None = None) -> dict:
        params = {"stage": stage} | ({"parsing_mode": parsing_mode} if parsing_mode else {})
        return self._request("GET", f"/api/documents/{document_id}/text", params=params)

    def document_tables(self, document_id: int) -> list[dict]:
        return self._request("GET", f"/api/documents/{document_id}/tables")

    def document_chunks(self, document_id: int) -> list[dict]:
        return self._request("GET", f"/api/documents/{document_id}/chunks")

    # -- RAG -------------------------------------------------------------------------------
    def ask(self, payload: dict) -> dict:
        return self._request("POST", "/api/rag/ask", json=payload)

    def search(self, query: str, top_k: int, mode: str | None, document_ids: list[int] | None = None) -> dict:
        params: dict[str, Any] = {"q": query, "top_k": top_k}
        if mode:
            params["mode"] = mode
        if document_ids:
            params["document_id"] = document_ids
        return self._request("GET", "/api/rag/search", params=params)

    # -- extraction ------------------------------------------------------------------------
    def run_extraction(self, document_id: int, engine: str) -> dict:
        return self._request("POST", "/api/extractions", json={"document_id": document_id, "engine": engine})

    def extractions(self, document_id: int | None = None) -> list[dict]:
        return self._request("GET", "/api/extractions", params={"document_id": document_id} if document_id else None)

    def approve_extraction(self, extraction_id: int, data: dict | None, note: str | None) -> dict:
        return self._request("POST", f"/api/extractions/{extraction_id}/approve", json={"data": data, "note": note})

    def reject_extraction(self, extraction_id: int, note: str | None) -> dict:
        return self._request("POST", f"/api/extractions/{extraction_id}/reject", json={"note": note})

    # -- decision support ------------------------------------------------------------------
    def compare(self, document_ids: list[int], common_only: bool) -> dict:
        return self._request("POST", "/api/decision/compare", json={"document_ids": document_ids, "common_only": common_only})

    def requirements(self, text: str, document_ids: list[int]) -> dict:
        return self._request("POST", "/api/decision/requirements", json={"requirements": text, "document_ids": document_ids})


@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient(os.getenv("BACKEND_URL", "http://localhost:8000"), os.getenv("API_KEY", ""))
