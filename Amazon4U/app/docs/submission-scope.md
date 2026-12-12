# Fretline source submission

This package includes the committed Fretline backend, frontend, dependency declarations, and tests. See [the app README](../README.md) for setup and architecture. The final essay and screenshots are in `../../docs/essay-draft/LaTeX/`.

This is a source submission, not a standalone demo. The runtime databases, archived reviews, saved recommendation artifacts, private customer mapping, model checkpoints, session state, and credentials are not included. The README describes the original local demo setup, which assumes separately prepared files. The storefront and some VOC views can require those files. The source for the rating LSTM is included at `Amazon4U/rating_lstm/`; however, on-demand Customers predictions also require the exact matching model checkpoints, training inputs, and graph/recommender artifacts, which are not included. No model training or external assistant service is necessary to build the essay.
