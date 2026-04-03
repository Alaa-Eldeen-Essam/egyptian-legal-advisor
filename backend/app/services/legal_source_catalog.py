"""Static curated Egyptian legal source catalog used for web retrieval policy."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class LegalSourceCatalogEntry:
    """One curated legal website from the internal Egyptian source catalog.

    Attributes:
        domain: Canonical hostname used for allowlisting and ranking.
        category: Stable internal category key.
        category_label: Human-readable Arabic category label.
        trust_tier: Lower numbers indicate stronger trust.
        display_name: Human-readable source name shown in prompts and citations.
        seed_url: Canonical source URL used for discovery and smoke tests.
        can_support_authoritative_claims: Whether the source may substantively
            support legal conclusions instead of only providing context.
        support_level: Internal source-strength bucket used by retrieval and
            answer-grounding logic.
        support_label: Human-readable Arabic support-strength label.
        order: Curated source order for deterministic ranking within a tier.
    """

    domain: str
    category: str
    category_label: str
    trust_tier: int
    display_name: str
    seed_url: str
    can_support_authoritative_claims: bool
    support_level: str
    support_label: str
    order: int


DEFAULT_LEGAL_SOURCE_CATALOG = (
    LegalSourceCatalogEntry(
        domain="egypt.gov.eg",
        category="official_government",
        category_label="مواقع حكومية رسمية",
        trust_tier=1,
        display_name="بوابة الحكومة المصرية - القوانين",
        seed_url="https://www.egypt.gov.eg/arabic/laws/default.aspx",
        can_support_authoritative_claims=True,
        support_level="authoritative",
        support_label="مصدر رسمي معتمد",
        order=0,
    ),
    LegalSourceCatalogEntry(
        domain="emj-eg.com",
        category="official_government",
        category_label="مواقع حكومية رسمية",
        trust_tier=1,
        display_name="الموسوعة القانونية - وزارة العدل",
        seed_url="https://emj-eg.com",
        can_support_authoritative_claims=True,
        support_level="authoritative",
        support_label="مصدر رسمي معتمد",
        order=1,
    ),
    LegalSourceCatalogEntry(
        domain="esc.gov.eg",
        category="official_government",
        category_label="مواقع حكومية رسمية",
        trust_tier=1,
        display_name="مجلس الدولة المصري",
        seed_url="https://esc.gov.eg/ar/homepage/",
        can_support_authoritative_claims=True,
        support_level="authoritative",
        support_label="مصدر رسمي معتمد",
        order=2,
    ),
    LegalSourceCatalogEntry(
        domain="hccourt.gov.eg",
        category="official_government",
        category_label="مواقع حكومية رسمية",
        trust_tier=1,
        display_name="المحكمة الدستورية العليا",
        seed_url="https://hccourt.gov.eg",
        can_support_authoritative_claims=True,
        support_level="authoritative",
        support_label="مصدر رسمي معتمد",
        order=3,
    ),
    LegalSourceCatalogEntry(
        domain="lawegypt.net",
        category="egyptian_library",
        category_label="موسوعات ومكتبات قانونية مصرية",
        trust_tier=2,
        display_name="الموسوعة القانونية المصرية",
        seed_url="https://lawegypt.net",
        can_support_authoritative_claims=True,
        support_level="strong_secondary",
        support_label="مرجع قانوني ثانوي قوي",
        order=4,
    ),
    LegalSourceCatalogEntry(
        domain="manshurat.org",
        category="egyptian_library",
        category_label="موسوعات ومكتبات قانونية مصرية",
        trust_tier=2,
        display_name="منشورات قانونية",
        seed_url="https://manshurat.org",
        can_support_authoritative_claims=True,
        support_level="strong_secondary",
        support_label="مرجع قانوني ثانوي قوي",
        order=5,
    ),
    LegalSourceCatalogEntry(
        domain="lawerlaws.com",
        category="egyptian_library",
        category_label="موسوعات ومكتبات قانونية مصرية",
        trust_tier=2,
        display_name="الموسوعة القانونية الشاملة",
        seed_url="https://www.lawerlaws.com",
        can_support_authoritative_claims=True,
        support_level="strong_secondary",
        support_label="مرجع قانوني ثانوي قوي",
        order=6,
    ),
    LegalSourceCatalogEntry(
        domain="sajplus.com",
        category="egyptian_library",
        category_label="موسوعات ومكتبات قانونية مصرية",
        trust_tier=2,
        display_name="المنصة القانونية - SajPlus",
        seed_url="https://sajplus.com",
        can_support_authoritative_claims=True,
        support_level="strong_secondary",
        support_label="مرجع قانوني ثانوي قوي",
        order=7,
    ),
    LegalSourceCatalogEntry(
        domain="qanony.app",
        category="legal_consultation",
        category_label="استشارات قانونية أونلاين",
        trust_tier=3,
        display_name="منصة قانوني",
        seed_url="https://qanony.app",
        can_support_authoritative_claims=False,
        support_level="informational",
        support_label="مرجع معلوماتي غير رسمي",
        order=8,
    ),
    LegalSourceCatalogEntry(
        domain="moohamy.com",
        category="legal_consultation",
        category_label="استشارات قانونية أونلاين",
        trust_tier=3,
        display_name="محامي دوت كوم",
        seed_url="https://moohamy.com",
        can_support_authoritative_claims=False,
        support_level="informational",
        support_label="مرجع معلوماتي غير رسمي",
        order=9,
    ),
    LegalSourceCatalogEntry(
        domain="estisharti.com",
        category="legal_consultation",
        category_label="استشارات قانونية أونلاين",
        trust_tier=3,
        display_name="منصة استشارتي",
        seed_url="https://estisharti.com",
        can_support_authoritative_claims=False,
        support_level="informational",
        support_label="مرجع معلوماتي غير رسمي",
        order=10,
    ),
    LegalSourceCatalogEntry(
        domain="guides.loc.gov",
        category="international_reference",
        category_label="مصادر دولية عن القانون المصري",
        trust_tier=4,
        display_name="مكتبة الكونغرس - دليل القانون المصري",
        seed_url="https://guides.loc.gov/law-egypt",
        can_support_authoritative_claims=False,
        support_level="reference",
        support_label="مرجع دولي/مرجعي",
        order=11,
    ),
    LegalSourceCatalogEntry(
        domain="egyptjustice.com",
        category="international_reference",
        category_label="مصادر دولية عن القانون المصري",
        trust_tier=4,
        display_name="Egypt Justice",
        seed_url="https://egyptjustice.com",
        can_support_authoritative_claims=False,
        support_level="reference",
        support_label="مرجع دولي/مرجعي",
        order=12,
    ),
    LegalSourceCatalogEntry(
        domain="egyptlaws.com",
        category="international_reference",
        category_label="مصادر دولية عن القانون المصري",
        trust_tier=4,
        display_name="Egypt Laws",
        seed_url="https://www.egyptlaws.com",
        can_support_authoritative_claims=False,
        support_level="reference",
        support_label="مرجع دولي/مرجعي",
        order=13,
    ),
    LegalSourceCatalogEntry(
        domain="nyulawglobal.org",
        category="international_reference",
        category_label="مصادر دولية عن القانون المصري",
        trust_tier=4,
        display_name="GlobaLex - NYU Law",
        seed_url="https://www.nyulawglobal.org/globalex/Egypt1.html",
        can_support_authoritative_claims=False,
        support_level="reference",
        support_label="مرجع دولي/مرجعي",
        order=14,
    ),
)


@lru_cache
def load_default_legal_source_catalog() -> tuple[LegalSourceCatalogEntry, ...]:
    """Return the curated Egyptian legal-source catalog.

    Returns:
        tuple[LegalSourceCatalogEntry, ...]: Ordered static source catalog used
        by search ranking and answer-grounding policy.
    """
    return DEFAULT_LEGAL_SOURCE_CATALOG


def build_active_source_catalog(
    catalog_entries: tuple[LegalSourceCatalogEntry, ...],
    configured_domains: list[str] | None = None,
) -> tuple[LegalSourceCatalogEntry, ...]:
    """Apply domain overrides while preserving curated source metadata.

    Args:
        catalog_entries: Default curated source catalog.
        configured_domains: Optional env-driven domain override list.

    Returns:
        tuple[LegalSourceCatalogEntry, ...]: Active catalog filtered to the
        configured domains, with unknown override domains appended as
        lowest-trust supplementary entries.
    """
    normalized_domains = [item.strip().lower() for item in (configured_domains or []) if item.strip()]
    if not normalized_domains:
        return catalog_entries

    catalog_by_domain = {entry.domain: entry for entry in catalog_entries}
    filtered_entries: list[LegalSourceCatalogEntry] = [
        entry for entry in catalog_entries if entry.domain in normalized_domains
    ]

    next_order = len(filtered_entries)
    for domain in normalized_domains:
        if domain in catalog_by_domain:
            continue
        filtered_entries.append(
            LegalSourceCatalogEntry(
                domain=domain,
                category="override",
                category_label="نطاق مخصص عبر الإعدادات",
                trust_tier=5,
                display_name=domain,
                seed_url=f"https://{domain}/",
                can_support_authoritative_claims=False,
                support_level="reference",
                support_label="مرجع مخصص عبر الإعدادات",
                order=next_order,
            )
        )
        next_order += 1

    return tuple(filtered_entries)
