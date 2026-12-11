"""
PILFER (Fette, Sadeh & Tomasic, WWW 2007) on raw email.

This is PILFER in its home domain: HTML phishing email with links, which is what
the original paper evaluated on (~860 Nazario phishing + ~6,950 SpamAssassin
ham). We implement it faithfully rather than adapting it, because the point of
the comparison is to give PILFER its best case and ask what a content layer adds
*on top* of it -- not to argue PILFER is weak.

Coverage of the original ten features:

  implemented (8)
    1  IP-based URLs
    3  nonmatching URLs (anchor text domain != href target domain)
    4  "here"-style link text pointing at a non-modal domain
    5  HTML email
    6  number of links
    7  number of domains
    8  max dots in a link
    9  contains JavaScript

  omitted (2), both stated in the writeup rather than silently dropped
    2  age of linked-to domains -- requires a WHOIS lookup *today* for mail sent
       two decades ago. Scam infrastructure is taken down and legitimate
       infrastructure persists, so this feature leaks the label through
       differential decay rather than measuring what PILFER measured in 2007.
    10 SpamAssassin score -- needs the scorer run at collection time against
       contemporaneous rules; running today's rules on 2003 mail is a different
       feature. Set `spam_score` on the record if you have it and it will be used.

`pilfer_features` therefore returns 8 features by default and 9 when a
collection-time spam score is supplied.
"""

from __future__ import annotations

import email
import email.policy
import re
from email.message import Message
from typing import Any

from eval_detector.fusion.features import _EXTRACT, _is_ip_literal

_ANCHOR_RE = re.compile(
    r"<a\b[^>]*\bhref\s*=\s*[\"']?([^\"'\s>]+)[\"']?[^>]*>(.*?)</a>",
    re.I | re.S,
)
_TAG_RE = re.compile(r"<[^>]+>")
_JS_RE = re.compile(r"<script\b|javascript:|onclick\s*=|onload\s*=", re.I)
_HTMLISH_RE = re.compile(r"<html\b|<body\b|<table\b|<a\s+href|<br\s*/?>|<div\b", re.I)
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"']+", re.I)

# PILFER's feature 4: link text that says nothing about the destination.
_CLICK_WORDS = frozenset(
    {"here", "click here", "click", "link", "this link", "login", "log in",
     "sign in", "update", "click this link", "follow this link", "continue"}
)


def _registrable(host: str) -> str:
    host = (host or "").lower().strip().strip(".")
    if not host or _is_ip_literal(host):
        return host
    ext = _EXTRACT(host)
    if not ext.suffix or not ext.domain:
        return host
    return f"{ext.domain}.{ext.suffix}"


def _host_of(url: str) -> str:
    u = url.strip()
    if "://" in u:
        u = u.split("://", 1)[1]
    u = u.split("/")[0].split("?")[0].split("#")[0]
    if "@" in u:
        u = u.rsplit("@", 1)[1]
    if u.count(":") == 1 and not u.startswith("["):
        u = u.split(":", 1)[0]
    return u.lower().strip(".")


def get_body(msg: Message) -> tuple[str, bool]:
    """Return (decoded body text, declared_html). Concatenates all text parts."""
    parts: list[str] = []
    declared_html = False
    try:
        walker = msg.walk() if msg.is_multipart() else [msg]
        for p in walker:
            ctype = (p.get_content_type() or "").lower()
            if ctype == "text/html":
                declared_html = True
            if ctype in ("text/html", "text/plain"):
                payload = p.get_payload(decode=True)
                if payload:
                    charset = p.get_content_charset() or "latin-1"
                    try:
                        parts.append(payload.decode(charset, "ignore"))
                    except (LookupError, UnicodeDecodeError):
                        parts.append(payload.decode("latin-1", "ignore"))
    except Exception:
        pass
    return "\n".join(parts), declared_html


def _as_message(raw: bytes | str | Message) -> Message:
    if isinstance(raw, Message):
        return raw
    if isinstance(raw, bytes):
        return email.message_from_bytes(raw, policy=email.policy.compat32)
    return email.message_from_string(raw, policy=email.policy.compat32)


def _links(body: str) -> tuple[list[tuple[str, str]], list[str]]:
    """(anchors as (href, inner html), every link URL: href targets, then URLs written in the text)."""
    anchors = _ANCHOR_RE.findall(body)
    text_urls = _URL_IN_TEXT_RE.findall(_TAG_RE.sub(" ", body))
    return anchors, [h for h, _ in anchors] + text_urls


def link_domains(raw: bytes | str | Message) -> list[str]:
    """Registrable domains of every link destination, including hidden href targets."""
    _, all_urls = _links(get_body(_as_message(raw))[0])
    return sorted({_registrable(h) for h in map(_host_of, all_urls) if h})


def pilfer_features(raw: bytes | str | Message, spam_score: float | None = None) -> dict[str, Any]:
    msg = _as_message(raw)
    body, declared_html = get_body(msg)

    anchors, all_urls = _links(body)

    hosts = [_host_of(u) for u in all_urls]
    hosts = [h for h in hosts if h]
    domains = {_registrable(h) for h in hosts if h}

    # 1: any link whose host is a bare IP
    ip_url = int(any(_is_ip_literal(h) for h in hosts))

    # 3: anchor text names a domain different from the href target
    nonmatching = 0
    # 4: uninformative link text ("here") pointing somewhere off the modal domain
    modal = None
    if domains:
        # sorted() makes ties deterministic; iterating the set directly depended on PYTHONHASHSEED
        modal = max(sorted(domains), key=lambda d: sum(_registrable(h) == d for h in hosts))
    here_link = 0
    for href, inner in anchors:
        target = _registrable(_host_of(href))
        inner_text = _TAG_RE.sub(" ", inner).strip()
        inner_low = " ".join(inner_text.lower().split())
        m = _URL_IN_TEXT_RE.search(inner_text) or re.search(
            r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", inner_low
        )
        if m:
            shown = _registrable(_host_of(m.group(0)))
            if shown and target and shown != target:
                nonmatching = 1
        if inner_low in _CLICK_WORDS and target and modal and target != modal:
            here_link = 1

    feats = {
        "pilfer_ip_url": ip_url,
        "pilfer_nonmatching_url": nonmatching,
        "pilfer_here_link": here_link,
        "pilfer_html_email": int(declared_html or bool(_HTMLISH_RE.search(body))),
        "pilfer_n_links": len(all_urls),
        "pilfer_n_domains": len(domains),
        "pilfer_max_dots": max((h.count(".") for h in hosts), default=0),
        "pilfer_javascript": int(bool(_JS_RE.search(body))),
    }
    if spam_score is not None:
        feats["pilfer_spam_score"] = float(spam_score)
    return feats


PILFER_FEATURES = (
    "pilfer_ip_url",
    "pilfer_nonmatching_url",
    "pilfer_here_link",
    "pilfer_html_email",
    "pilfer_n_links",
    "pilfer_n_domains",
    "pilfer_max_dots",
    "pilfer_javascript",
)

OMITTED_FEATURES = {
    "domain_age": "time-variant; WHOIS today leaks the label via differential takedown",
    "spamassassin_score": "needs contemporaneous rules; pass spam_score= if available",
}


def message_text(msg: Message) -> str:
    """Subject + de-tagged body, i.e. what a content model would be shown."""
    body, _ = get_body(msg)
    subject = msg.get("Subject") or ""
    text = _TAG_RE.sub(" ", body)
    text = re.sub(r"&[a-z]+;", " ", text)
    return re.sub(r"[ \t]+", " ", f"{subject}\n{text}").strip()
