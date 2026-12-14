"""Single, user-supplied OpenAI-compatible API connection for prediction and repair."""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# Intentionally empty in the public repository. Configure both at run time.
API_BASE_URL = ""
API_KEY_FILE = ""


class ConfigurationError(ValueError):
    pass


class APIError(RuntimeError):
    pass


class APIClient:
    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key

    def complete(self, *, model: str, reasoning_effort: str, prompt: str,
                 schema_name: str, schema: dict, timeout: int = 180) -> dict:
        body = json.dumps({
            "model": model,
            "reasoning_effort": reasoning_effort,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": schema_name, "strict": True, "schema": schema}},
        }).encode("utf-8")
        request = Request(
            self.base_url + "/chat/completions", data=body, method="POST",
            headers={"Authorization": "Bearer " + self._api_key,
                     "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                result = json.load(response)
        except HTTPError as exc:
            raise APIError(f"API request failed with HTTP {exc.code}") from exc
        except (URLError, OSError, ValueError) as exc:
            raise APIError(f"API request failed: {type(exc).__name__}") from exc
        if not isinstance(result, dict):
            raise APIError("API response must be a JSON object")
        return result


def create_client() -> APIClient:
    base_url = os.environ.get("CAS764_API_BASE_URL", API_BASE_URL).strip()
    key_file = os.environ.get("CAS764_API_KEY_FILE", API_KEY_FILE).strip()
    if not base_url or not key_file:
        raise ConfigurationError(
            "API configuration is missing. Set CAS764_API_BASE_URL and "
            "CAS764_API_KEY_FILE to your API base URL and private key-file path."
        )
    if not base_url.startswith("https://"):
        raise ConfigurationError("CAS764_API_BASE_URL must be an HTTPS API base URL")
    path = Path(key_file).expanduser()
    if not path.is_file():
        raise ConfigurationError("CAS764_API_KEY_FILE does not point to a readable file")
    key = path.read_text(encoding="utf-8").strip()
    if not key or "\n" in key or "\r" in key:
        raise ConfigurationError("The API key file must contain one nonempty key")
    return APIClient(base_url, key)
