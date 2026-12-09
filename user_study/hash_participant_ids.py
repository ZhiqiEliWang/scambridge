"""Write a copy of the user study data with Prolific IDs replaced by keyed hashes.

The raw export (user_study/user_study_data/, not tracked) holds each participant's
Prolific ID as the response to the first trial. This script replaces that response
with HMAC-SHA256(key, raw_id), truncated, and writes every file unchanged otherwise to
user_study/user_study_data_hashed/. The key lives in the raw folder, so the hashes can
be recomputed there but cannot be linked back to Prolific IDs from the published copy.
Equal raw IDs get equal hashes, so duplicate-participant checks still work.

    python user_study/hash_participant_ids.py
"""

import hashlib
import hmac
import json
import secrets
from pathlib import Path

RAW_DIR = Path("user_study/user_study_data")
OUT_DIR = Path("user_study/user_study_data_hashed")
KEY_FILE = RAW_DIR / ".participant_id_hmac_key"


def load_key() -> bytes:
    if not KEY_FILE.exists():
        KEY_FILE.write_text(secrets.token_hex(32))
    return bytes.fromhex(KEY_FILE.read_text().strip())


def hash_id(key: bytes, raw_id: str) -> str:
    return "pid_" + hmac.new(key, raw_id.encode(), hashlib.sha256).hexdigest()[:16]


def main() -> None:
    key = load_key()
    OUT_DIR.mkdir(exist_ok=True)
    for path in sorted(RAW_DIR.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        trials = json.loads(text)
        first = trials[0]
        assert first["trial_type"] == "survey-text", path
        raw_id = first["response"]["Q0"]
        old = '"Q0":' + json.dumps(raw_id)
        assert text.count(old) == 1, path
        new_text = text.replace(old, '"Q0":' + json.dumps(hash_id(key, raw_id)))

        hashed = json.loads(new_text)
        first["response"]["Q0"] = hash_id(key, raw_id)
        assert hashed == trials, path
        (OUT_DIR / path.name).write_text(new_text, encoding="utf-8")


if __name__ == "__main__":
    main()
