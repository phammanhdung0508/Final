#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
app="$PWD"
voc_python="${FRETLINE_VOC_PYTHON:-}"
if [[ -z "$voc_python" ]]; then
    if [[ -x "$app/../.venv/bin/python" ]]; then
        voc_python="$app/../.venv/bin/python"
    else
        voc_python="$app/backend/.venv/bin/python"
    fi
fi
data_dir="${FRETLINE_TEST_DATA_DIR:-$app/data}"
catalog="$data_dir/fretline-p1-v6.sqlite"
archive="$data_dir/catalog-musical-instruments-v2.sqlite"
voc_database="${FRETLINE_VOC_DATABASE:-$data_dir/voc.sqlite}"
graph_dir="${FRETLINE_VOC_GRAPH_DIR:-$app/data/voc-graph-mi-v8}"
if [[ ! -f "$catalog" || ! -f "$archive" || ! -f "$voc_database" ]]; then
    printf '%s\n' 'Prepare the P1 catalog, full review archive, and VOC database before running make test.' >&2
    exit 1
fi
run=$(mktemp -d "$app/data/p2-verification.XXXXXX")
export PYTHONDONTWRITEBYTECODE=1
backend/.venv/bin/python -m pytest -q tests | tee "$run/python-tests.log"
if [[ -n "${FRETLINE_VOC_GRAPH_SOURCE:-}" && -f "$FRETLINE_VOC_GRAPH_SOURCE" ]]; then
    backend/.venv/bin/python -B -m backend.voc.prepare_graph \
        --source "$FRETLINE_VOC_GRAPH_SOURCE" --output-dir "$graph_dir"
fi
voc_key="fretline-voc-browser-test-key-with-at-least-32-chars"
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
    local mode="$1" factory="$2" url='' log="$run/server-$1.log"
    shift 2
    FRETLINE_CATALOG="$catalog" FRETLINE_ARCHIVE="$archive" FRETLINE_STATE="$run/state-$mode.sqlite" \
        FRETLINE_VOC_DATABASE="$voc_database" FRETLINE_VOC_STAFF_KEY="$voc_key" \
        FRETLINE_VOC_GRAPH_FACTS="$graph_dir/graph-facts.parquet" \
        FRETLINE_BROWSE_ORDER="${FRETLINE_BROWSE_ORDER:-$data_dir/browse-order-kg-only-v1.sqlite}" \
        FRETLINE_HOME_PICKS="${FRETLINE_HOME_PICKS:-$data_dir/home-picks-v3.json}" \
        FRETLINE_PHOTO_DIR="$run/no-photos" FRETLINE_PHOTO_GALLERY="$run/no-photo-gallery.sqlite" \
        PYTHONPATH="$app/tests${PYTHONPATH:+:$PYTHONPATH}" "$voc_python" -B -m uvicorn "$factory" --factory --host 127.0.0.1 --port 0 \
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
    FRETLINE_TEST_URL="$url" FRETLINE_VOC_TEST_KEY="$voc_key" \
        npm --prefix frontend run test:browser -- --workers=1 --output="$run/browser-$mode" "$@" | tee "$run/browser-$mode-tests.log"
    stop_server
}
run_browser local backend.store_api:demo browser-smoke.spec.js store-flow.spec.js account-flow.spec.js
run_browser preview shopping_preview_demo:demo shopping-chat.spec.js
run_browser assistant voc_assistant_demo:demo voc-dashboard.spec.js voc-assistant.spec.js
printf 'Verification logs and screenshots: %s\n' "$run"
