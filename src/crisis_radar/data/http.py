"""HTTP helpers: retried GET returning bytes, and link discovery on HTML pages."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from urllib.parse import urljoin

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

# A fetcher's network dependency: ``get(url, params) -> bytes``. Tests inject a fake.
Getter = Callable[..., bytes]


class FetchError(RuntimeError):
    """A download failed or returned something that is not the expected data."""


class TransientHTTPError(FetchError):
    """429 or 5xx: retried, and reported if it persists."""


@retry(
    retry=retry_if_exception_type((TransientHTTPError, requests.ConnectionError, requests.Timeout)),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    reraise=True,
)
def get(url: str, params: Mapping[str, str] | None = None, timeout: float = 90) -> bytes:
    """GET ``url`` and return the body; retries on 429/5xx and connection errors."""
    # Default requests User-Agent on purpose: FRED stalls requests with custom agents.
    resp = requests.get(url, params=params, timeout=timeout)
    if resp.status_code == 429 or resp.status_code >= 500:
        raise TransientHTTPError(f"{resp.status_code} from {url}")
    if resp.status_code >= 400:
        raise FetchError(f"HTTP {resp.status_code} from {resp.url}")
    return resp.content


def find_link(html: str, pattern: str, base_url: str) -> str:
    """Return the absolute URL of the first ``href`` whose file name matches ``pattern``."""
    for href in re.findall(r'href="([^"]+)"', html):
        if re.search(pattern, href.split("?")[0].rsplit("/", 1)[-1]):
            if href.startswith("//"):
                return "https:" + href
            return urljoin(base_url, href)
    raise FetchError(
        f"no link matching {pattern!r} on {base_url}; the page layout may have changed"
    )
