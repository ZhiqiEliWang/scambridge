"""
Build the email corpus for the PILFER-domain evaluation.

Sources (PILFER's own evaluation setting, Fette et al. 2007):
  phishing  Nazario phishing mboxes            https://monkey.org/~jose/phishing/
  ham       SpamAssassin public corpus         https://spamassassin.apache.org/old/publiccorpus/

`hard_ham` is kept as a separate source label. It is legitimate HTML marketing
mail, so PILFER's strongest features (HTML-ness, nonmatching URLs, JavaScript,
link count) all fire on it. It is the false-positive stress stratum: 67% HTML
and 52 links per message on average, against phishing's 94% and 4.8.

Emits one JSONL record per message with the message text a content model would
see, the label, the source, and the eight PILFER features.
"""

from __future__ import annotations

import argparse
import email
import json
import mailbox
import os
from pathlib import Path

from eval_detector.fusion.pilfer import message_text, pilfer_features

MAX_CHARS = 6000  # keep prompts inside the student's context window


def iter_maildir(path: Path):
    for f in sorted(os.listdir(path)):
        p = path / f
        if p.is_file() and not f.startswith("."):
            with open(p, "rb") as fh:
                yield email.message_from_binary_file(fh)


def iter_mbox(path: Path):
    yield from mailbox.mbox(str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mail-dir", required=True, help="dir holding the downloaded corpora")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.mail_dir)
    sources: list[tuple[str, int, object]] = []
    for d, lbl in [("easy_ham", 0), ("easy_ham_2", 0), ("hard_ham", 0)]:
        if (root / d).is_dir():
            sources.append((d, lbl, iter_maildir(root / d)))
    for f in ["phishing0.mbox", "phishing1.mbox", "phishing2.mbox", "phishing3.mbox"]:
        if (root / f).is_file():
            sources.append((f, 1, iter_mbox(root / f)))

    n = 0
    skipped = 0
    with open(args.out, "w") as out:
        for name, label, it in sources:
            src = "hard_ham" if name == "hard_ham" else ("phishing" if label else "easy_ham")
            for msg in it:
                try:
                    text = message_text(msg)
                    feats = pilfer_features(msg)
                except Exception:
                    skipped += 1
                    continue
                if not text.strip():
                    skipped += 1
                    continue
                rec = {
                    "id": n,
                    "text": text[:MAX_CHARS],
                    "label": label,
                    "source": src,
                    "source_file": name,
                    **feats,
                }
                out.write(json.dumps(rec) + "\n")
                n += 1
    print(f"wrote {n} records to {args.out} (skipped {skipped})")


if __name__ == "__main__":
    main()
