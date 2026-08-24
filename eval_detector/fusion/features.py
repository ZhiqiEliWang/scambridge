"""
Time-invariant provenance / entity features for the fusion experiment's traditional layer.

Design constraint
-----------------
Every feature here must be computable from the message string (plus metadata
captured *at collection time*) and must return the same value regardless of when
it is computed. This is deliberate: re-enriching historical URLs with live
lookups leaks the label, because scam infrastructure is taken down while
legitimate infrastructure persists. On SmishX, live DNS resolution today
separates the classes by ~24 points (legitimate 100% vs smishing 75.7%), none of
which a detector would have seen at delivery time.

LIVENESS_DEPENDENT lists the features that are therefore excluded from the main
the main tables. They are named explicitly rather than silently omitted so that a
reviewer can see the decision, and so a decay audit can report them separately.
"""

from __future__ import annotations

import ipaddress
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import tldextract

# Offline extractor: use the snapshot bundled with tldextract and never fetch the
# public suffix list at runtime, so features are reproducible and network-free.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())

# Excluded from the main tables. Kept as documentation + for the decay audit.
LIVENESS_DEPENDENT = (
    "domain_resolves_now",
    "tls_valid_now",
    "tls_age_now",
    "redirect_chain_len",
    "redirect_crosses_domain",
    "webpage_has_password_field",
    "reputation_verdict_now",
)

_URL_RE = re.compile(
    r"""(?xi)
    \b(
        (?:https?://|www\.)[^\s<>"'\]\)]+
        |
        (?<![@\w.])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?:/[^\s<>"'\]\)]*)?
    )
    """
)

_PHONE_RE = re.compile(r"(?:\+?\d[\d\-\(\)\s\.]{7,}\d)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}")

_SHORTENERS = frozenset(
    """
    bit.ly t.co goo.gl tinyurl.com ow.ly is.gd buff.ly adf.ly bitly.com cutt.ly
    rebrand.ly tiny.cc shorturl.at rb.gy s.id v.gd t.ly clck.ru shorte.st
    soo.gd u.to x.co qr.ae bl.ink lnkd.in db.tt shar.es rb.ly urlz.fr
    """.split()
)

# Static brand -> canonical registrable domain(s). Used for brand/domain mismatch,
# which is the single most reviewer-legible provenance feature: it encodes exactly
# the "bankofamerica.com vs anyone-else" distinction from the review.
DEFAULT_BRAND_DOMAINS: Mapping[str, frozenset[str]] = {
    "usps": frozenset({"usps.com"}),
    "ups": frozenset({"ups.com"}),
    "fedex": frozenset({"fedex.com"}),
    "dhl": frozenset({"dhl.com"}),
    "irs": frozenset({"irs.gov"}),
    "amazon": frozenset({"amazon.com"}),
    "netflix": frozenset({"netflix.com"}),
    "paypal": frozenset({"paypal.com"}),
    "apple": frozenset({"apple.com", "icloud.com"}),
    "microsoft": frozenset({"microsoft.com", "live.com", "outlook.com"}),
    "google": frozenset({"google.com", "gmail.com"}),
    "bank of america": frozenset({"bankofamerica.com"}),
    "bankofamerica": frozenset({"bankofamerica.com"}),
    "chase": frozenset({"chase.com"}),
    "wells fargo": frozenset({"wellsfargo.com"}),
    "citibank": frozenset({"citi.com", "citibank.com"}),
    "venmo": frozenset({"venmo.com"}),
    "zelle": frozenset({"zellepay.com"}),
    "coinbase": frozenset({"coinbase.com"}),
    "walmart": frozenset({"walmart.com"}),
    "costco": frozenset({"costco.com"}),
    "verizon": frozenset({"verizon.com"}),
    "at&t": frozenset({"att.com"}),
    "t-mobile": frozenset({"t-mobile.com"}),
    "spectrum": frozenset({"spectrum.net"}),
    "e-zpass": frozenset({"e-zpass.com", "ezpass.com"}),
    "ezpass": frozenset({"e-zpass.com", "ezpass.com"}),
    "dmv": frozenset({"dmv.ca.gov", "dmv.org"}),
}

# TLDs over-represented in abuse relative to their size. Static list, so the value
# does not drift with live reputation feeds.
_RISKY_TLDS = frozenset(
    """
    tk ml ga cf gq top xyz club online site icu buzz cyou rest quest sbs cfd
    work link live info biz us cc pw su ru cn ws vip bar wiki host press
    """.split()
)


def _levenshtein(a: str, b: str) -> int:
    """Small-input edit distance; avoids adding a dependency for short domains."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


@dataclass
class ParsedURL:
    raw: str
    host: str
    registered_domain: str
    subdomain: str
    suffix: str
    path: str
    scheme: str
    port: str | None


def _parse_url(raw: str) -> ParsedURL | None:
    u = raw.strip().rstrip(".,;:!?)]}'\"")
    scheme = ""
    if "://" in u:
        scheme, rest = u.split("://", 1)
        scheme = scheme.lower()
    else:
        rest = u
    hostport, _, path = rest.partition("/")
    hostport = hostport.split("?")[0].split("#")[0]
    # strip userinfo (the user@host obfuscation trick)
    if "@" in hostport:
        hostport = hostport.rsplit("@", 1)[1]
    port = None
    host = hostport
    if hostport.count(":") == 1 and not hostport.startswith("["):
        host, _, port = hostport.partition(":")
    host = host.lower().strip(".")
    if not host:
        return None
    if _is_ip_literal(host):
        return ParsedURL(u, host, "", "", "", path, scheme, port)
    ext = _EXTRACT(host)
    if not ext.suffix or not ext.domain:
        return None
    return ParsedURL(
        raw=u,
        host=host,
        registered_domain=f"{ext.domain}.{ext.suffix}",
        subdomain=ext.subdomain,
        suffix=ext.suffix,
        path=path,
        scheme=scheme,
        port=port,
    )


# A bare token like "payment.To" or "david.chen.realty" parses as a valid domain
# because ".to" and ".realty" are real suffixes. Requiring bare (schemeless,
# www-less) candidates to end in a common TLD removes that noise. Measured on
# PsyScam this drops benign URL coverage from 35.7% to 19.3%; on Romance it drops
# coverage from 15.0%/6.7% to 0%/0%, i.e. every "URL" there was a false positive.
_COMMON_BARE_TLDS = frozenset(
    """
    com org net edu gov mil int io co us uk ca de fr jp cn au ru br in it es nl
    se no dk fi pl ch at be cz gr pt ie nz za mx kr tw hk sg info biz tv me app
    dev shop online site store xyz top club live news blog cloud ai
    """.split()
)


def extract_urls(text: str, strict: bool = False) -> list[ParsedURL]:
    """Parse URLs from `text`.

    `strict=True` keeps only candidates with an explicit http(s):// scheme or a
    www. prefix. Otherwise bare domains are kept only when their suffix is a
    common TLD and they do not fall inside an email address.
    """
    text = text or ""
    email_spans = [m.span() for m in _EMAIL_RE.finditer(text)]

    def _in_email(start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in email_spans)

    out: list[ParsedURL] = []
    seen: set[str] = set()
    for m in _URL_RE.finditer(text):
        raw = m.group(1)
        explicit = raw.lower().startswith(("http://", "https://", "www."))
        if strict and not explicit:
            continue
        if not explicit:
            if _in_email(*m.span(1)):
                continue
            p_peek = _parse_url(raw)
            if p_peek is None:
                continue
            # Shorteners live on odd ccTLDs (bit.ly, cutt.ly, qrco.de, shorturl.at)
            # and are exactly the bare domains worth keeping.
            if (p_peek.suffix.split(".")[-1] not in _COMMON_BARE_TLDS
                    and p_peek.registered_domain not in _SHORTENERS):
                continue
        p = _parse_url(raw)
        if p is None:
            continue
        key = (p.host + "/" + p.path).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def _claimed_brands(text: str, brand_domains: Mapping[str, frozenset[str]]) -> list[str]:
    low = (text or "").lower()
    hits = []
    for brand in brand_domains:
        # word-ish boundary; brands with spaces/punctuation are matched literally
        pat = r"(?<![a-z0-9])" + re.escape(brand) + r"(?![a-z0-9])"
        if re.search(pat, low):
            hits.append(brand)
    return hits


@dataclass
class FeatureSpec:
    """Names emitted by `message_features`, split by what they depend on."""

    numeric: Sequence[str] = field(default_factory=lambda: _NUMERIC_FEATURES)
    categorical: Sequence[str] = field(default_factory=lambda: _CATEGORICAL_FEATURES)


_NUMERIC_FEATURES: tuple[str, ...] = (
    "has_url",
    "n_urls",
    "n_registered_domains",
    "host_is_ip",
    "max_subdomain_depth",
    "max_url_length",
    "max_host_dots",
    "has_shortener",
    "max_path_depth",
    "url_has_userinfo",
    "domain_has_hyphen",
    "domain_digit_ratio",
    "has_punycode",
    "has_port",
    "is_https",
    "risky_tld",
    "brand_claimed",
    "brand_domain_mismatch",
    "brand_min_edit_distance",
    "has_phone",
    "has_email",
    "n_digits",
    "msg_length",
)

_CATEGORICAL_FEATURES: tuple[str, ...] = ("tld",)


def message_features(
    text: str,
    brand_domains: Mapping[str, frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Time-invariant features for one message. No network access."""
    brand_domains = brand_domains or DEFAULT_BRAND_DOMAINS
    text = text or ""
    urls = extract_urls(text)
    regdoms = [u.registered_domain for u in urls if u.registered_domain]
    uniq_regdoms = sorted(set(regdoms))

    brands = _claimed_brands(text, brand_domains)
    legit_for_claimed: set[str] = set()
    for b in brands:
        legit_for_claimed |= set(brand_domains[b])

    # Mismatch fires only when a brand is claimed AND a URL is present AND no URL
    # points at that brand's canonical domain. That is the reviewer's exact test.
    if brands and uniq_regdoms:
        mismatch = int(not any(d in legit_for_claimed for d in uniq_regdoms))
    else:
        mismatch = 0

    if legit_for_claimed and uniq_regdoms:
        min_ed = min(
            _levenshtein(d.split(".")[0], t.split(".")[0])
            for d in uniq_regdoms
            for t in legit_for_claimed
        )
    else:
        min_ed = -1

    def _digit_ratio(d: str) -> float:
        core = d.split(".")[0]
        return (sum(c.isdigit() for c in core) / len(core)) if core else 0.0

    feats: dict[str, Any] = {
        "has_url": int(bool(urls)),
        "n_urls": len(urls),
        "n_registered_domains": len(uniq_regdoms),
        "host_is_ip": int(any(_is_ip_literal(u.host) for u in urls)),
        "max_subdomain_depth": max(
            (len([s for s in u.subdomain.split(".") if s]) for u in urls), default=0
        ),
        "max_url_length": max((len(u.raw) for u in urls), default=0),
        "max_host_dots": max((u.host.count(".") for u in urls), default=0),
        "has_shortener": int(any(d in _SHORTENERS for d in uniq_regdoms)),
        "max_path_depth": max(
            (len([p for p in u.path.split("/") if p]) for u in urls), default=0
        ),
        "url_has_userinfo": int(any("@" in u.raw.split("://")[-1].split("/")[0] for u in urls)),
        "domain_has_hyphen": int(any("-" in d.split(".")[0] for d in uniq_regdoms)),
        "domain_digit_ratio": max((_digit_ratio(d) for d in uniq_regdoms), default=0.0),
        "has_punycode": int(any(u.host.startswith("xn--") or ".xn--" in u.host for u in urls)),
        "has_port": int(any(u.port for u in urls)),
        "is_https": int(any(u.scheme == "https" for u in urls)),
        "risky_tld": int(any(u.suffix.split(".")[-1] in _RISKY_TLDS for u in urls)),
        "brand_claimed": int(bool(brands)),
        "brand_domain_mismatch": mismatch,
        "brand_min_edit_distance": min_ed,
        "has_phone": int(bool(_PHONE_RE.search(text))),
        "has_email": int(bool(_EMAIL_RE.search(text))),
        "n_digits": sum(c.isdigit() for c in text),
        "msg_length": len(text),
        "tld": (urls[0].suffix if urls and urls[0].suffix else "<none>"),
    }
    return feats


# ---------------------------------------------------------------------------
# Collection-time ("frozen") metadata features.
# ---------------------------------------------------------------------------

FROZEN_NUMERIC: tuple[str, ...] = (
    "frozen_domain_age_days",
    "frozen_vt_malicious",
    "frozen_vt_phishing",
)
FROZEN_CATEGORICAL: tuple[str, ...] = ("frozen_sender_type", "frozen_registrar")


def frozen_metadata_features(
    *,
    domain_creation_date: Any = None,
    collection_date: Any = None,
    vt_malicious: Any = None,
    vt_phishing: Any = None,
    sender_type: Any = None,
    registrar: Any = None,
) -> dict[str, Any]:
    """
    Features from metadata captured when the corpus was collected.

    `frozen_domain_age_days` is the age of the domain *at collection time*, not
    today. Passing `collection_date=None` falls back to age-unknown (-1) rather
    than silently measuring against the current date, which would reintroduce the
    temporal leak this module exists to avoid.
    """
    import pandas as pd

    def _num(x: Any) -> float:
        v = pd.to_numeric(x, errors="coerce")
        return -1.0 if pd.isna(v) else float(v)

    age = -1.0
    if domain_creation_date is not None and collection_date is not None:
        created = pd.to_datetime(domain_creation_date, errors="coerce")
        collected = pd.to_datetime(collection_date, errors="coerce")
        if not pd.isna(created) and not pd.isna(collected):
            age = float((collected - created).days)

    return {
        "frozen_domain_age_days": age,
        "frozen_vt_malicious": _num(vt_malicious),
        "frozen_vt_phishing": _num(vt_phishing),
        "frozen_sender_type": str(sender_type) if sender_type is not None else "<unknown>",
        "frozen_registrar": str(registrar) if registrar is not None else "<unknown>",
    }


def build_feature_frame(
    texts: Iterable[str],
    frozen: Iterable[Mapping[str, Any]] | None = None,
    brand_domains: Mapping[str, frozenset[str]] | None = None,
):
    """Return a DataFrame of time-invariant features, one row per message."""
    import pandas as pd

    texts = list(texts)
    rows = [message_features(t, brand_domains=brand_domains) for t in texts]
    if frozen is not None:
        frozen = list(frozen)
        if len(frozen) != len(texts):
            raise ValueError("frozen metadata length must match texts length")
        for row, fz in zip(rows, frozen):
            row.update(frozen_metadata_features(**dict(fz)))
    return pd.DataFrame(rows, index=range(len(texts)))
