from app.services.legal_source_catalog import load_default_legal_source_catalog


def test_default_legal_source_catalog_contains_expected_curated_domains() -> None:
    """Expose the exact curated 15-site Egyptian legal source catalog."""
    catalog = load_default_legal_source_catalog()

    assert [entry.domain for entry in catalog] == [
        "egypt.gov.eg",
        "emj-eg.com",
        "esc.gov.eg",
        "hccourt.gov.eg",
        "lawegypt.net",
        "manshurat.org",
        "lawerlaws.com",
        "sajplus.com",
        "qanony.app",
        "moohamy.com",
        "estisharti.com",
        "guides.loc.gov",
        "egyptjustice.com",
        "egyptlaws.com",
        "nyulawglobal.org",
    ]


def test_default_legal_source_catalog_assigns_expected_trust_tiers() -> None:
    """Keep trust tiers aligned with the curated categories."""
    catalog = {entry.domain: entry for entry in load_default_legal_source_catalog()}

    assert catalog["egypt.gov.eg"].trust_tier == 1
    assert catalog["egypt.gov.eg"].support_level == "authoritative"
    assert catalog["emj-eg.com"].can_support_authoritative_claims is True
    assert catalog["lawegypt.net"].trust_tier == 2
    assert catalog["lawegypt.net"].support_level == "strong_secondary"
    assert catalog["moohamy.com"].trust_tier == 3
    assert catalog["moohamy.com"].can_support_authoritative_claims is False
    assert catalog["moohamy.com"].support_level == "informational"
    assert catalog["guides.loc.gov"].trust_tier == 4
    assert catalog["guides.loc.gov"].support_level == "reference"
