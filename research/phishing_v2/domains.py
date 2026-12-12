"""Offline registrable-domain extraction utilities.

All URLs are treated strictly as offline strings using tldextract's bundled
Public Suffix List snapshot with network fetching disabled.
"""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import urlparse

import tldextract

# Disable live PSL downloads and filesystem cache so extraction is deterministic
# and strictly offline.
_OFFLINE_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=None,
    include_psl_private_domains=False,
)


def extract_registrable_domain(url: str, domain_fallback: str | None = None) -> str:
    """Extract a lowercase registrable domain (eTLD+1 or host/IP) offline from a URL string."""
    raw_url = (url or "").strip()
    if raw_url:
        extracted = _OFFLINE_EXTRACTOR(raw_url)
        reg_domain = extracted.top_domain_under_public_suffix or extracted.domain
        if reg_domain:
            return reg_domain.lower()

        parsed = urlparse(raw_url if "://" in raw_url else f"http://{raw_url}")
        if parsed.hostname:
            return parsed.hostname.lower().strip(".")

    raw_fallback = (domain_fallback or "").strip()
    if raw_fallback:
        extracted = _OFFLINE_EXTRACTOR(raw_fallback)
        reg_domain = extracted.top_domain_under_public_suffix or extracted.domain
        if reg_domain:
            return reg_domain.lower()
        return raw_fallback.lower().strip(".")

    raise ValueError(f"Could not extract registrable domain from url={url!r}, fallback={domain_fallback!r}")


def extract_registrable_domains(
    urls: Iterable[str],
    domains: Iterable[str] | None = None,
) -> list[str]:
    """Extract offline registrable domains for an iterable of URL strings."""
    if domains is None:
        return [extract_registrable_domain(str(u)) for u in urls]
    return [extract_registrable_domain(str(u), str(d)) for u, d in zip(urls, domains)]
