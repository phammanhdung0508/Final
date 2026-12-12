.PHONY: build demo demo-voc demo-voc-preferences demo-voc-shoppers demo-voc-customers demo-shopping-preview demo-chatgpt test test-smoke
.DEFAULT_GOAL := demo-voc

# Reuse prepared artifacts from the main app checkout when running in a feature worktree.
VOC_DATA_DIR ?= $(if $(wildcard $(CURDIR)/data/voc.sqlite),$(CURDIR)/data,$(abspath $(CURDIR)/../../../../app/data))
VOC_SESSION_STATE ?= $(CURDIR)/data/voc-demo-session.sqlite
VOC_PREFERENCES_ARTIFACT ?= $(VOC_DATA_DIR)/recommendation-preferences-v1.json
VOC_CUSTOMER_PROFILES_ARTIFACT ?= $(VOC_DATA_DIR)/customer-profiles-v2.json
VOC_CUSTOMER_USER_MAP_ARTIFACT ?= $(VOC_DATA_DIR)/customer-profile-users-v1.json
VOC_MODEL_ROOT ?= $(if $(wildcard $(CURDIR)/../../../../data/raw/benchmark/5core/last_out/Musical_Instruments.train.csv),$(abspath $(CURDIR)/../../../../),$(abspath $(CURDIR)/..))
VOC_RATING_CHECKPOINT ?= $(VOC_MODEL_ROOT)/.worktrees/rating-lstm-experiment/Amazon4U/rating_lstm/results/runs/kaggle-20261211T031742Z-c77f6c6f/rating_lstm.pt
VOC_START_PAGE ?= login
VOC_PORT ?= 8765
VOC_GRAPH_SOURCE ?= $(if $(wildcard $(CURDIR)/../data/processed/kg-v3-graph-mi-v8/graph-facts.parquet),$(CURDIR)/../data/processed/kg-v3-graph-mi-v8/graph-facts.parquet,$(abspath $(CURDIR)/../../../../data/processed/kg-v3-graph-mi-v8/graph-facts.parquet))
VOC_GRAPH_DIR ?= $(CURDIR)/data/voc-graph-mi-v8
VOC_PYTHON ?= $(if $(wildcard $(CURDIR)/../.venv/bin/python),$(CURDIR)/../.venv/bin/python,$(if $(wildcard $(CURDIR)/../../../../.venv/bin/python),$(CURDIR)/../../../../.venv/bin/python,$(CURDIR)/backend/.venv/bin/python))

build:
	npm --prefix frontend run build

demo-shopping-preview: FRETLINE_STATE ?= $(CURDIR)/data/shopping-agent-review/preview.sqlite
demo-shopping-preview: build
	mkdir -p "$(dir $(FRETLINE_STATE))"
	FRETLINE_STATE="$(FRETLINE_STATE)" PYTHONPATH="$(CURDIR)/tests" backend/.venv/bin/python -B -m uvicorn shopping_preview_demo:demo --factory --host 127.0.0.1 --port 8766

demo demo-chatgpt: build
	backend/.venv/bin/python -B -m backend.operator_demo

demo-voc: build
	@if [ -f "$(VOC_GRAPH_SOURCE)" ]; then \
		$(VOC_PYTHON) -B -m backend.voc.prepare_graph --source "$(VOC_GRAPH_SOURCE)" --output-dir "$(VOC_GRAPH_DIR)"; \
	else printf '%s\n' 'Approved VOC product-graph artifact not found; Ask VOC graph facts will be unavailable.' >&2; fi
	@staff_key="$${FRETLINE_VOC_STAFF_KEY:-}"; \
	if [ -z "$$staff_key" ]; then \
		staff_key="$$($(VOC_PYTHON) -c 'import secrets; print(secrets.token_urlsafe(32))')"; \
	fi; \
	if [ "$${#staff_key}" -lt 32 ]; then \
		printf 'FRETLINE_VOC_STAFF_KEY must be at least 32 characters.\n' >&2; exit 2; \
	fi; \
	printf 'VOC staff key: %s\n' "$$staff_key"; \
	FRETLINE_CATALOG="$(if $(FRETLINE_CATALOG),$(FRETLINE_CATALOG),$(VOC_DATA_DIR)/fretline-p1-v6.sqlite)" \
	FRETLINE_ARCHIVE="$(if $(FRETLINE_ARCHIVE),$(FRETLINE_ARCHIVE),$(VOC_DATA_DIR)/catalog-musical-instruments-v2.sqlite)" \
	FRETLINE_PHOTO_DIR="$(if $(FRETLINE_PHOTO_DIR),$(FRETLINE_PHOTO_DIR),$(VOC_DATA_DIR)/photos)" \
	FRETLINE_PHOTO_GALLERY="$(if $(FRETLINE_PHOTO_GALLERY),$(FRETLINE_PHOTO_GALLERY),$(VOC_DATA_DIR)/archive-photo-gallery-v1.sqlite)" \
	FRETLINE_BROWSE_ORDER="$(FRETLINE_BROWSE_ORDER)" \
	FRETLINE_HOME_PICKS="$(if $(FRETLINE_HOME_PICKS),$(FRETLINE_HOME_PICKS),$(VOC_DATA_DIR)/home-picks-v3.json)" \
	FRETLINE_VOC_DATABASE="$(if $(FRETLINE_VOC_DATABASE),$(FRETLINE_VOC_DATABASE),$(VOC_DATA_DIR)/voc.sqlite)" \
	FRETLINE_VOC_PREFERENCES="$(VOC_PREFERENCES_ARTIFACT)" \
	FRETLINE_VOC_CUSTOMER_PROFILES="$(VOC_CUSTOMER_PROFILES_ARTIFACT)" \
	FRETLINE_VOC_CUSTOMER_USER_MAP="$(VOC_CUSTOMER_USER_MAP_ARTIFACT)" \
	FRETLINE_VOC_MODEL_ROOT="$(VOC_MODEL_ROOT)" \
	FRETLINE_VOC_RATING_CHECKPOINT="$(VOC_RATING_CHECKPOINT)" \
	FRETLINE_STATE="$(if $(FRETLINE_STATE),$(FRETLINE_STATE),$(VOC_SESSION_STATE))" \
	FRETLINE_VOC_STAFF_KEY="$$staff_key" \
	FRETLINE_VOC_GRAPH_FACTS="$(VOC_GRAPH_DIR)/graph-facts.parquet" \
	FRETLINE_VOC_PORT="$(VOC_PORT)" \
	FRETLINE_VOC_START_PAGE="$(VOC_START_PAGE)" \
	$(VOC_PYTHON) -B -m backend.operator_voc

demo-voc-preferences: VOC_START_PAGE := preferences
demo-voc-preferences: demo-voc

demo-voc-shoppers: VOC_START_PAGE := shoppers
demo-voc-shoppers: demo-voc

demo-voc-customers: VOC_START_PAGE := shoppers
demo-voc-customers: demo-voc

test: build
	FRETLINE_TEST_DATA_DIR="$(VOC_DATA_DIR)" FRETLINE_VOC_GRAPH_SOURCE="$(VOC_GRAPH_SOURCE)" \
	FRETLINE_VOC_GRAPH_DIR="$(VOC_GRAPH_DIR)" FRETLINE_VOC_PREFERENCES="$(VOC_PREFERENCES_ARTIFACT)" \
	FRETLINE_VOC_CUSTOMER_PROFILES="$(VOC_CUSTOMER_PROFILES_ARTIFACT)" \
	FRETLINE_VOC_CUSTOMER_USER_MAP="$(VOC_CUSTOMER_USER_MAP_ARTIFACT)" \
	FRETLINE_VOC_MODEL_ROOT="$(VOC_MODEL_ROOT)" \
	FRETLINE_VOC_RATING_CHECKPOINT="$(VOC_RATING_CHECKPOINT)" \
	FRETLINE_VOC_PYTHON="$(VOC_PYTHON)" bash tests/verify-store.sh

test-smoke:
	npm --prefix frontend run test:browser -- --grep 'launches the configured Chromium'

-include .env.make
-include .env

ifeq ($(strip $(FRETLINE_BROWSE_ORDER)),)
FRETLINE_BROWSE_ORDER := $(VOC_DATA_DIR)/browse-order-kg-only-v1.sqlite
endif

export LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST LANGFUSE_BASE_URL LANGFUSE_CAPTURE_CONTENT FRETLINE_RELEASE FRETLINE_BROWSE_ORDER FRETLINE_VOC_STAFF_KEY FRETLINE_CHATGPT_MODEL
