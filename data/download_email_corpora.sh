#!/usr/bin/env bash
# The public email corpora behind Table 10 (and appendix Tables 17-18), from their original sources, checked against
# the sha256 of the copies the paper used, into data/real_world_data/email_corpora/ (or the directory given):
#   SpamAssassin public corpus (ham): easy_ham, easy_ham_2, hard_ham   https://spamassassin.apache.org/old/publiccorpus/
#   Nazario phishing corpus: phishing0-2                                https://monkey.org/~jose/phishing/
# ~21 MB downloaded, ~45 MB on disk after extraction, <1 min. Skips files that are already present and verified.
#
#   bash data/download_email_corpora.sh [dir]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DIR=${1:-data/real_world_data/email_corpora}
mkdir -p "$DIR"

SPAMASSASSIN=https://spamassassin.apache.org/old/publiccorpus
NAZARIO=https://monkey.org/~jose/phishing
FILES=(
  "$SPAMASSASSIN/20030228_easy_ham.tar.bz2   2b7b65904bcfcc31d2b5f51946f2d261370b257402cbbd62930b46ab83367438"
  "$SPAMASSASSIN/20030228_easy_ham_2.tar.bz2 b4bd3dc5ae5b40f38e99a0e41ad7d16b428b56e818e3a6ffa07330d62004dd38"
  "$SPAMASSASSIN/20030228_hard_ham.tar.bz2   ce2ce67880643dbde65ea7f85bffbfe4417349c4bd80b6b0de56262ae6b0a9c9"
  "$NAZARIO/phishing0.mbox                   6184b0a34ed8cbbb252676e21c1eab9eac5fa4be89c61e30cc9954ebbb25d848"
  "$NAZARIO/phishing1.mbox                   99f02474a11086408a5ce6d11ef38823f003c6611a4312c31fbee96773eeba28"
  "$NAZARIO/phishing2.mbox                   5113277984eae759a5ff958ccf408b542441ce033a49b923ab3b0f324075e6bd"
)

for entry in "${FILES[@]}"; do
  read -r url sum <<< "$entry"
  f=$DIR/$(basename "$url")
  if ! echo "$sum  $f" | sha256sum -c --quiet - >/dev/null 2>&1; then
    echo "downloading $url"
    curl -fsSL --retry 3 -o "$f.part" "$url"
    echo "$sum  $f.part" | sha256sum -c --quiet - || { echo "checksum mismatch for $url" >&2; exit 1; }
    mv "$f.part" "$f"
  fi
  if [[ $f == *.tar.bz2 ]]; then
    d=${f#"$DIR"/20030228_}
    [[ -d $DIR/${d%.tar.bz2} ]] || tar -xjf "$f" -C "$DIR"
  fi
done
echo "email corpora verified in $DIR"
