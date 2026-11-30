#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
app="$PWD"
catalog="$app/data/fretline-p1-v6.sqlite"
archive="$app/data/catalog-musical-instruments-v2.sqlite"
if [[ ! -f "$catalog" || ! -f "$archive" ]]; then
    printf '%s\n' 'Prepare data/fretline-p1-v6.sqlite and data/catalog-musical-instruments-v2.sqlite before running make test.' >&2
    exit 1
fi
run=$(mktemp -d "$app/data/p2-verification.XXXXXX")
export PYTHONDONTWRITEBYTECODE=1
backend/.venv/bin/python -m pytest -q tests | tee "$run/python-tests.log"
pid=''
stop_server() {
    if [[ -n "$pid" ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=''
    fi
}
trap stop_server EXIT
run_browser() {
    local mode="$1" url='' log="$run/server-$1.log"
    shift
    FRETLINE_CATALOG="$catalog" FRETLINE_ARCHIVE="$archive" FRETLINE_STATE="$run/state-$mode.sqlite" FRETLINE_ASSISTANT="$mode" \
        backend/.venv/bin/python -m uvicorn backend.store_api:demo --factory --host 127.0.0.1 --port 0 \
        >"$log" 2>&1 &
    pid=$!
    for _ in {1..80}; do
        url=$(grep -oE 'http://127\.0\.0\.1:[0-9]+' "$log" | head -n1 || true)
        if [[ -n "$url" ]]; then break; fi
        if ! kill -0 "$pid" 2>/dev/null; then break; fi
        sleep .15
    done
    if [[ -z "$url" ]]; then
        printf 'Demo did not start. See %s\n' "$log" >&2
        exit 1
    fi
    FRETLINE_TEST_URL="$url" npm --prefix frontend run test:browser -- --output="$run/browser-$mode" "$@" | tee "$run/browser-$mode-tests.log"
    stop_server
}
run_browser off browser-smoke.spec.js store-flow.spec.js account-flow.spec.js
run_browser local assistant-flow.spec.js
printf 'Verification logs and screenshots: %s\n' "$run"
