from types import SimpleNamespace

from app.services.search_manager import SearchManager
from app.services.search_providers.base import SearchResult


def test_search_manager_default_allowlist_includes_expanded_official_domains() -> None:
    """Expose the full official-domain allowlist when settings are empty."""
    manager = SearchManager(SimpleNamespace())

    assert "cabinet.gov.eg" in manager.allowed_domains
    assert "moj.gov.eg" in manager.allowed_domains
    assert "aljaridaofficial.gov.eg" in manager.allowed_domains
    assert "fra.gov.eg" in manager.allowed_domains
    assert "cbe.org.eg" in manager.allowed_domains
    assert "eta.gov.eg" in manager.allowed_domains
    assert "gafi.gov.eg" in manager.allowed_domains
    assert "ntra.gov.eg" in manager.allowed_domains
    assert "edaegypt.gov.eg" in manager.allowed_domains


def test_search_manager_accepts_subdomains_of_allowlisted_hosts() -> None:
    """Keep subdomain matches valid for official sites."""
    manager = SearchManager(SimpleNamespace(legal_web_allowed_domains="moj.gov.eg"))
    result = SearchResult(
        title="وزارة العدل",
        url="https://services.moj.gov.eg/cases",
        snippet="",
        source="test",
    )

    assert manager._allowed_result(result) is True
