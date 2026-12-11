"""
Phishpedia's reference-based check (Lin et al., USENIX Security 2021), applied to email.

Phishpedia identifies the brand a webpage presents (from its logo) and calls the page phishing when its domain is
not one of that brand's legitimate domains, using a reference list of brands and their domains. For email the
same consistency check runs on:
  brand    the organization the message claims to come from, read from its text by an LLM (an email has no
           page screenshot to recognize a logo in); see eval_detector/fusion/phishpedia_brands.py
  domains  the registrable domains of every link destination, hidden href targets included
           (pilfer.link_domains), i.e. where the message sends the reader
  list     Phishpedia's released domain_map (brand -> legitimate domains), 5,307 brands
A message is flagged when it claims a brand on the list and links to a domain outside that brand's domains.
Messages that claim no listed brand, or carry no link, are not flagged: the check abstains, as Phishpedia does
when no logo matches.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from eval_detector.fusion.pilfer import _registrable

_SUFFIXES = re.compile(r"\b(inc|ltd|llc|corp|corporation|co|company|plc|sa|s a|ag|gmbh|group|the)\b")


def normalize_brand(name: str) -> str:
    name = re.sub(r"[^a-z0-9 ]", " ", (name or "").lower())
    return " ".join(_SUFFIXES.sub(" ", name).split())


class ReferenceList:
    """Phishpedia's brand -> legitimate registrable domains, looked up by brand name or by one of its domains."""

    def __init__(self, path: str | Path):
        raw = json.loads(Path(path).read_text())
        self.by_name = {normalize_brand(b): {_registrable(d) for d in ds} - {""} for b, ds in raw.items()}
        self.by_domain: dict[str, set[str]] = {}
        for domains in self.by_name.values():
            for d in domains:
                self.by_domain.setdefault(d, domains)

    def domains_of(self, brand: str, domain: str) -> set[str] | None:
        return self.by_name.get(normalize_brand(brand)) or self.by_domain.get(_registrable(domain or ""))


def phishpedia_flag(reference: ReferenceList, brand: str, domain: str, link_domains: list[str]) -> int:
    legit = reference.domains_of(brand, domain)
    return int(bool(legit) and bool(set(link_domains) - legit))


def load_brands(path: str | Path) -> dict[int, tuple[str, str]]:
    """Message id -> (claimed brand, its official domain) from phishpedia_brands.py's output."""
    out = {}
    for line in Path(path).open():
        r = json.loads(line)
        parsed = (r.get("parsed") or {}) if not r.get("error") else {}
        out[r["id"]] = (parsed.get("brand", "none"), parsed.get("domain", ""))
    return out
