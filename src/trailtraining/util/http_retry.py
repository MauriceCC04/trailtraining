# src/trailtraining/util/http_retry.py
"""Shared HTTP retry logic for external provider integrations.

Retries on:
  - 429 (rate limit): uses Retry-After header when present
  - 5xx: exponential backoff
  - Timeouts / connection errors: exponential backoff

Does NOT retry on 4xx (except 429) — these are raised immediately
as ExternalServiceError with context.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import requests

from trailtraining.util.errors import ExternalServiceError

log = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES = 6
DEFAULT_TIMEOUT = 30


def _wait_message(service_name: str, reason: str, wait: float, attempt: int, total: int) -> None:
    log.warning(
        "%s: %s; retrying in %ss (attempt %d of %d)...",
        service_name,
        reason,
        int(wait) if float(wait).is_integer() else round(wait, 1),
        attempt + 1,
        total,
    )


def request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout: int = DEFAULT_TIMEOUT,
    service_name: str = "external service",
    auth_hint: Optional[str] = None,
    **kwargs: Any,
) -> requests.Response:
    """Execute an HTTP request with retry logic for transient failures.

    Each wait is logged so a slow service doesn't look like a hung command.
    ``auth_hint`` is shown for 401/403 responses (e.g. how to sign in again).
    Raises ExternalServiceError with context on permanent failures.
    """
    last_err: Optional[Exception] = None

    for attempt in range(max_retries):
        is_last = attempt == max_retries - 1
        try:
            resp = session.request(method, url, timeout=timeout, **kwargs)
        except (requests.Timeout, requests.ConnectionError) as err:
            last_err = err
            if not is_last:
                wait = min(30, 2**attempt)
                kind = "timed out" if isinstance(err, requests.Timeout) else "connection failed"
                _wait_message(service_name, kind, wait, attempt + 1, max_retries)
                time.sleep(wait)
            continue

        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            wait = int(retry_after) if (retry_after and retry_after.isdigit()) else (2**attempt)
            wait = min(60, max(1, wait))
            last_err = ExternalServiceError(
                message=f"{service_name} rate limit reached (HTTP 429)",
                hint="Wait a few minutes and try again.",
            )
            if not is_last:
                _wait_message(
                    service_name, "rate limited (HTTP 429)", wait, attempt + 1, max_retries
                )
                time.sleep(wait)
            continue

        if 500 <= resp.status_code <= 599:
            last_err = ExternalServiceError(
                message=f"{service_name} server error ({resp.status_code}) for {method} {url}",
                hint=resp.text[:300]
                if resp.text
                else "The service may be temporarily unavailable.",
            )
            if not is_last:
                wait = min(30, 2**attempt)
                _wait_message(
                    service_name, f"server error {resp.status_code}", wait, attempt + 1, max_retries
                )
                time.sleep(wait)
            continue

        if 400 <= resp.status_code <= 499:
            body = resp.text[:300] if resp.text else ""
            if resp.status_code in (401, 403) and auth_hint:
                hint = auth_hint + (f" ({service_name} said: {body})" if body else "")
                raise ExternalServiceError(
                    message=f"{service_name} refused access (HTTP {resp.status_code})",
                    hint=hint,
                )
            raise ExternalServiceError(
                message=f"{service_name} request failed with HTTP {resp.status_code}",
                hint=body or f"{method} {url}",
            )

        return resp

    if isinstance(last_err, ExternalServiceError):
        raise last_err

    raise ExternalServiceError(
        message=f"{service_name} request failed after {max_retries} attempts: {method} {url}",
        hint=(
            f"{last_err}. Check your internet connection and try again."
            if last_err
            else "Check network access and service availability."
        ),
    )
