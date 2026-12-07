"""HTTP REST client for the Streamlit frontend to communicate with FastAPI."""

import os
import httpx


def get_backend_url() -> str:
    return os.getenv("BACKEND_URL", "http://127.0.0.1:8000").strip().rstrip("/")


class ApiClientError(RuntimeError):
    """Raised when the FastAPI backend returns a 4xx/5xx error."""

    def __init__(self, status_code: int | None, detail: str):
        self.status_code = status_code
        self.detail = detail
        prefix = f"API Error {status_code}" if status_code is not None else "API Error"
        super().__init__(f"{prefix}: {detail}")


class BackendClient:
    """Thin wrapper over FastAPI REST endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 30.0):
        self.base_url = (base_url or get_backend_url()).rstrip("/")
        self.api_base = f"{self.base_url}/api/v1"
        self.timeout = timeout

    def _trust_env(self) -> bool:
        return not self.base_url.startswith(("http://127.0.0.1", "http://localhost"))

    def _request(self, method: str, path: str, is_root: bool = False, timeout: float | None = None, **kwargs):
        url = f"{self.base_url}{path}" if is_root else f"{self.api_base}{path}"
        req_timeout = timeout if timeout is not None else self.timeout
        with httpx.Client(timeout=req_timeout, trust_env=self._trust_env()) as client:
            resp = client.request(method, url, **kwargs)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise ApiClientError(resp.status_code, str(detail))
        if resp.status_code == 204 or not resp.content:
            return {"status": "deleted"} if method == "DELETE" else None
        if resp.headers.get("content-type", "").startswith("application/json"):
            return resp.json()
        return resp.text

    def health(self) -> dict:
        return self._request("GET", "/health", is_root=True)

    # Prompts & Versions
    def list_prompts(self, search: str | None = None, limit: int = 100, offset: int = 0) -> list[dict]:
        params: dict = {"limit": limit, "offset": offset}
        if search:
            params["search"] = search
        return self._request("GET", "/prompts", params=params)

    def create_prompt(self, name: str, description: str, initial_content: str, change_note: str) -> dict:
        return self._request(
            "POST",
            "/prompts",
            json={
                "name": name,
                "description": description,
                "initial_content": initial_content,
                "change_note": change_note,
            },
        )

    def update_prompt(self, prompt_id: int, payload: dict) -> dict:
        return self._request("PATCH", f"/prompts/{prompt_id}", json=payload)

    def delete_prompt(self, prompt_id: int) -> dict:
        return self._request("DELETE", f"/prompts/{prompt_id}")

    def create_version(self, prompt_id: int, content: str, change_note: str) -> dict:
        return self._request(
            "POST",
            f"/prompts/{prompt_id}/versions",
            json={"content": content, "change_note": change_note},
        )

    def diff_versions(self, prompt_id: int, v1_id: int, v2_id: int) -> dict:
        return self._request("GET", f"/prompts/{prompt_id}/diff", params={"v1": v1_id, "v2": v2_id})

    # Collections & Test Cases
    def list_collections(self, limit: int = 100, offset: int = 0) -> list[dict]:
        return self._request("GET", "/collections", params={"limit": limit, "offset": offset})

    def create_collection(self, name: str, description: str) -> dict:
        return self._request("POST", "/collections", json={"name": name, "description": description})

    def update_collection(self, collection_id: int, payload: dict) -> dict:
        return self._request("PATCH", f"/collections/{collection_id}", json=payload)

    def delete_collection(self, collection_id: int) -> dict:
        return self._request("DELETE", f"/collections/{collection_id}")

    def add_test_case(self, collection_id: int, payload: dict) -> dict:
        return self._request("POST", f"/collections/{collection_id}/cases", json=payload)

    def update_test_case(self, case_id: int, payload: dict) -> dict:
        return self._request("PATCH", f"/cases/{case_id}", json=payload)

    def delete_test_case(self, case_id: int) -> dict:
        return self._request("DELETE", f"/cases/{case_id}")

    def import_test_cases(self, collection_id: int, cases: list[dict]) -> list[dict]:
        return self._request("POST", f"/collections/{collection_id}/import", json={"cases": cases})

    def toggle_test_case(self, case_id: int) -> dict:
        return self._request("PATCH", f"/cases/{case_id}/toggle")

    # Runs & Evaluations
    def list_runs(self) -> list[dict]:
        return self._request("GET", "/runs")

    def get_run(self, run_id: int) -> dict:
        return self._request("GET", f"/runs/{run_id}")

    def create_run(self, payload: dict) -> dict:
        req_timeout = self.timeout if payload.get("run_async") else 300.0
        return self._request("POST", "/runs", json=payload, timeout=req_timeout)

    def rejudge_run_errors(self, run_id: int) -> dict:
        return self._request("POST", f"/runs/{run_id}/rejudge-errors", timeout=180.0)

    # Regressions
    def compare_runs(self, baseline_run_id: int, candidate_run_id: int, thresholds: dict) -> dict:
        return self._request(
            "POST",
            "/regressions/compare",
            json={
                "baseline_run_id": baseline_run_id,
                "candidate_run_id": candidate_run_id,
                "thresholds": thresholds,
            },
        )

    def list_regressions(self) -> list[dict]:
        return self._request("GET", "/regressions")

    def get_regression(self, report_id: int) -> dict:
        return self._request("GET", f"/regressions/{report_id}")

    def export_regression_raw(self, report_id: int, fmt: str = "json") -> str:
        with httpx.Client(timeout=30.0, trust_env=self._trust_env()) as client:
            resp = client.get(f"{self.api_base}/regressions/{report_id}/export", params={"format": fmt})
            resp.raise_for_status()
            return resp.text
