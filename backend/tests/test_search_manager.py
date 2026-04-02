from types import SimpleNamespace

from app.services.search_manager import SearchManager
from app.services.search_providers.base import SearchResult


def test_search_manager_default_allowlist_includes_expanded_official_domains() -> None:
    """Expose the configured Egyptian legal-site allowlist when settings are empty."""
    manager = SearchManager(SimpleNamespace())

    assert "egypt.gov.eg" in manager.allowed_domains
    assert "emj-eg.com" in manager.allowed_domains
    assert "esc.gov.eg" in manager.allowed_domains
    assert "hccourt.gov.eg" in manager.allowed_domains
    assert "lawegypt.net" in manager.allowed_domains
    assert "manshurat.org" in manager.allowed_domains
    assert "lawerlaws.com" in manager.allowed_domains
    assert "sajplus.com" in manager.allowed_domains
    assert "qanony.app" in manager.allowed_domains
    assert "moohamy.com" in manager.allowed_domains
    assert "estisharti.com" in manager.allowed_domains
    assert "guides.loc.gov" in manager.allowed_domains
    assert "egyptjustice.com" in manager.allowed_domains
    assert "egyptlaws.com" in manager.allowed_domains
    assert "nyulawglobal.org" in manager.allowed_domains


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


def test_search_manager_prioritizes_domains_by_allowlist_order() -> None:
    """Prefer higher-trust domains earlier in the configured allowlist."""
    manager = SearchManager(
        SimpleNamespace(legal_web_allowed_domains="egypt.gov.eg,moohamy.com")
    )
    results = [
        SearchResult(
            title="استشارة",
            url="https://moohamy.com/fatwa",
            snippet="",
            source="test",
        ),
        SearchResult(
            title="قانون",
            url="https://www.egypt.gov.eg/arabic/laws/default.aspx",
            snippet="",
            source="test",
        ),
    ]

    filtered = manager._filter_results(results)

    assert [item.url for item in filtered] == [
        "https://www.egypt.gov.eg/arabic/laws/default.aspx",
        "https://moohamy.com/fatwa",
    ]
