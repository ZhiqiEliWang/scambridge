#!/bin/bash
# Build, install and drive the benchmark app on a cabled iPhone. DEVICE is a UDID or device name from
# `xcrun devicectl list devices`. TEAM is your Apple development team id (Xcode > Settings > Accounts).
#
#   TEAM=XXXXXXXXXX ./device.sh build              Release build, signed (add ENTITLEMENTS=basic to drop the
#                                                  increased-memory-limit entitlement if the team cannot have it)
#   ./device.sh install DEVICE                     install build/.../ScamBridgeBench.app
#   ./device.sh push DEVICE [0.6b|1.7b|all] [bf16|q8_0]   copy prompts, grammar, messages, models to the app
#   ./device.sh launch DEVICE [app args...]        e.g. -autorun YES -detector 0.6b -limit 5 -runTag smoke
#   ./device.sh console DEVICE [app args...]       same, but stream the app's stdout here (ends the app on Ctrl-C)
#   ./device.sh watch DEVICE LOG [app args...]     console + relaunch after a jetsam kill (resumes from the CSV)
#   ./device.sh pull DEVICE DEST                   copy Documents/runs from the phone to DEST
set -euo pipefail
cd "$(dirname "$0")"
BUNDLE_ID="${BUNDLE_ID:-org.scambridge.e1bench}"
SRC="${SRC:-$HOME/scambridge_ios_bundle}"
APP=build/dd/Build/Products/Release-iphoneos/ScamBridgeBench.app
cmd="${1:-}"; shift || true

case "$cmd" in
  build)
    ent=ScamBridgeBench.entitlements
    [[ "${ENTITLEMENTS:-}" == basic ]] && ent=ScamBridgeBench-basic.entitlements
    xcodebuild -project ScamBridgeBench.xcodeproj -scheme ScamBridgeBench -configuration Release \
      -destination 'generic/platform=iOS' -derivedDataPath build/dd -allowProvisioningUpdates -allowProvisioningDeviceRegistration \
      DEVELOPMENT_TEAM="${TEAM:?set TEAM to your development team id}" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" \
      CODE_SIGN_ENTITLEMENTS="$ent" build
    ;;
  install)
    xcrun devicectl device install app --device "$1" "$APP"
    ;;
  push)
    dev="$1"; which="${2:-0.6b}"; wt="${3:-bf16}"
    files=(prompts.json detector_answer.gbnf messages_729.jsonl "models/scambridge-explainer-0.6b-$wt.gguf")
    case "$which" in
      0.6b) files+=("models/scambridge-detector-0.6b-$wt.gguf") ;;
      1.7b) files+=("models/scambridge-detector-1.7b-$wt.gguf") ;;
      all)  files+=("models/scambridge-detector-0.6b-$wt.gguf" "models/scambridge-detector-1.7b-$wt.gguf") ;;
    esac
    for f in "${files[@]}"; do
      echo "-> Documents/bundle/$f"
      xcrun devicectl device copy to --device "$dev" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
        --source "$SRC/$f" --destination "Documents/bundle/$f" --timeout 3600
    done
    ;;
  launch)
    dev="$1"; shift
    xcrun devicectl device process launch --device "$dev" --terminate-existing "$BUNDLE_ID" -- "$@"
    ;;
  console)
    dev="$1"; shift
    xcrun devicectl device process launch --device "$dev" --terminate-existing --console "$BUNDLE_ID" -- "$@"
    ;;
  watch)
    # Run with automatic relaunch: if iOS kills the app (jetsam) the run resumes from the CSV. The first launch uses
    # WARMUP (default 3) warm-up messages, relaunches use 1. Output is appended to LOG. Do not pass -warmup yourself.
    # Only launches where the app started count; a locked phone or a lost connection is retried every 15 s.
    dev="$1"; log="$2"; shift 2
    w="${WARMUP:-3}"; attempt=0; tmp=$(mktemp)
    while [ "$attempt" -lt "${MAX_LAUNCHES:-40}" ]; do
      echo "=== launch $((attempt + 1)) $(date '+%F %T')" | tee -a "$log"
      xcrun devicectl device process launch --device "$dev" --terminate-existing --console "$BUNDLE_ID" -- \
        "$@" -warmup "$w" -exitWhenDone YES 2>&1 | tee "$tmp" | tee -a "$log" || true   # a jetsam kill makes devicectl fail
      if ! grep -q "Launched application" "$tmp"; then   # the app never started: not a launch attempt
        if grep -q "could not be, unlocked" "$tmp"; then
          echo "=== $(date '+%T') the phone is locked: unlock it (retrying every 15 s)" | tee -a "$log"
        else
          fails=$((${fails:-0} + 1))
          [ "$fails" -ge "${MAX_LAUNCH_ERRORS:-120}" ] && { echo "=== could not launch $fails times; giving up" | tee -a "$log"; exit 1; }
          echo "=== $(date '+%T') could not launch the app (cable, trust or device connection?); retrying in 15 s" | tee -a "$log"
        fi
        sleep 15; continue
      fi
      fails=0
      attempt=$((attempt + 1))
      grep -q "BENCH_EXIT ok" "$tmp" && { echo "=== done" | tee -a "$log"; exit 0; }
      grep -q "BENCH_EXIT error" "$tmp" && { echo "=== app reported an error; not relaunching" | tee -a "$log"; exit 1; }
      w=1
      sleep 20
    done
    echo "=== gave up after $attempt launches" | tee -a "$log"; exit 1
    ;;
  pull)
    xcrun devicectl device copy from --device "$1" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
      --source Documents/runs --destination "$2"
    ;;
  *)
    sed -n '2,14p' "$0"; exit 2 ;;
esac
