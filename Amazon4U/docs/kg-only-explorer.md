# Interactive KG-Only learning page

Status: unverified draft. The user requested a web page to interact with and
understand KG-Only. It is isolated from the research and training worktrees.

[Open the local HTML entry point](../.worktrees/kg-only-explorer-v1/Amazon4U/apps/kg-only-explorer/index.html).
Open that file in a modern browser. Its CSS and scripts are local; no server or
installation is needed. If the editor displays source, open the file with a browser.

The page lets the user edit a fictional interaction history, change ratings and
category/brand weights, switch feedback conditions, inspect ranked products and
see score contributions plus shared metadata. It shows popularity fallback and
history exclusions explicitly. No score is described as a percent match.

All products, brands and background counts are fictional. Names/icons are display-only.
This is an illustrative JavaScript calculator, not a validated replacement for the
registered Python scorer. No recommendation quality or real-data result is measured.
The real scorer, frozen protocol, training-mi worktree and paused LLM decision are
unchanged. No Neo4j, provider, network assets or new runtime packages are used.

[Design and scope](../.worktrees/kg-only-explorer-v1/Amazon4U/docs/kg-only-explorer.md).
[Usage and limitations](../.worktrees/kg-only-explorer-v1/Amazon4U/apps/kg-only-explorer/README.md).
[Verification record](../.worktrees/kg-only-explorer-v1/Amazon4U/data/reports/kg-only-explorer-v1/review.json).

Only source-level HTML asset/ID inventory checks have run. JavaScript syntax, model
tests, browser layout and interaction checks are pending. No browser/Playwright was
found in the checked paths. Existing verification allocations are consumed; the
new local model check and any browser setup need fresh approval. No new tests,
server, browser, training, data evaluation or provider calls have started.

Acceptance scope: NOT_ACCEPTED, educational web draft pending runtime verification.
Deployment decision: NOT_AUTHORIZED. Nothing was committed, pushed or integrated.
