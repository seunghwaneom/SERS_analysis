# Code graph (graphify)

A local knowledge graph of this repository, built with
[graphify](https://github.com/safishamsi/graphify) (PyPI package `graphifyy`).
It exists so that agents can orient with one scoped query instead of grepping
127k lines, and so that people can see the module structure before editing.

The graph is derived from the code. It is never the source of truth: when the
graph and the source disagree, the source wins and the graph needs a rebuild.

## What is in `graphify-out/`

| File | Audience | What it is |
|---|---|---|
| `graph.json` | agents, tooling | Full graph: one node per symbol/file, edges `calls`, `imports`, `contains`, `uses`, `inherits`, ... Each edge is tagged `EXTRACTED` (explicit in source) or `INFERRED`. |
| `GRAPH_REPORT.md` | people, agents | God nodes, community list with member symbols, surprising connections, import cycles, knowledge gaps. |
| `wiki/index.md` | agents, people | One markdown article per community and per god node. The cheapest way to read "what does area X contain". |
| `graph.html` | people | Interactive force-directed view. Above 5000 nodes it shows one bubble per community with cross-community edges. Click a bubble for members. |
| `GRAPH_TREE.html` | people | Collapsible directory tree (`sers_core`, `sers_local_gui`, `tests`, root scripts) with symbol counts and per-symbol edges in an inspector. |
| `cache/`, `manifest.json` | tooling | Incremental-build cache. Safe to delete; rebuild takes about 20 s. |

Open the HTML files directly in a browser (`file://`), or serve the folder with
`python -m http.server` if the browser blocks local files.

## Build and refresh

```bash
uv tool install graphifyy          # once per machine; installs the `graphify` CLI
graphify extract . --code-only     # full AST build, no LLM, ~20 s for this repo
graphify cluster-only . --no-label # regenerate GRAPH_REPORT.md and graph.html
graphify update .                  # incremental refresh after editing code (no LLM)
graphify tree --label SERS_analysis
graphify export wiki
```

`--code-only` indexes Python only and costs nothing. Community names
("Analysis Decision Controller", "Tk GUI Application Shell", ...) were produced
once by `graphify label . --backend claude-cli`; `update` keeps existing names.
If a large refactor changes the community structure, rerun `label`.

Notebooks, backups, data folders and images are excluded on purpose (see
`.graphifyignore`). `graphify update .` also adds markdown files structurally
(one node per heading, no LLM), which is why the node count grows by about 140
after the first update. Semantic extraction of `docs/*.md` (concepts and
rationale edges) needs an LLM pass and is a separate, opt-in step.

## How agents should use it

Run these before reading raw files when the question is about structure,
callers, or impact. They return a scoped subgraph, usually far smaller than the
files involved.

```bash
graphify query "how does the local GUI trigger fitting in sers_core" --budget 1500
graphify explain "sers_core/marimo_workflow.py::run_pipeline"   # path::symbol when the name is ambiguous
graphify path "SersGuiApp" "SpectralRecord"
graphify affected "build_analysis_plan_draft()" --depth 1          # reverse callers before changing a signature
graphify god-nodes --top 15
```

Rules of thumb:

- `explain` and `affected` need an exact node label. Functions carry `()`;
  ambiguous names are resolved with `<path>::<symbol>`.
- Treat `INFERRED` edges as hints. The report lists which god nodes carry many
  inferred edges (`SersGuiApp`, `SpectralRecord`); verify in source before
  relying on them.
- After editing code, run `graphify update .` so the next query is current.
  `GRAPH_REPORT.md` records the commit the graph was built from.

The project-scoped install in `.claude/` adds a `/graphify` skill and a
PreToolUse hook that reminds Claude Code to query the graph before reading or
grepping source. The hook only adds context; it never blocks a tool call. To
turn it off, remove the `hooks` block from `.claude/settings.json`.

## Reading the current graph (built 2026-09-16 from commit `babedd1f`)

- About 6800 nodes, 24700 edges and 180 communities after the first `update`
  (6630 code-only nodes before markdown headings were added). Roughly 2470
  symbols in `sers_core`, 580 in `sers_local_gui`, 2950 in `tests`, 73 in the
  root CLI. Exact counts are in the header of `wiki/index.md`.
- Core abstractions by degree: `SersGuiApp`, `SpectralRecord`,
  `build_analysis_plan_draft()`, `built_in_acquisition_profile()`,
  `ModelChoice`, `AnalysisResult`, `AnalysisConfig`, `AnalysisPlanDraft`.
- `SpectralRecord`, `sha256()` and `AnalysisResult` are the main
  cross-community bridges. Changing their shape touches most of the graph.
- No import cycles were detected.
- Two symbols have at most one connection: `NIRSpeedProfile`,
  `CandidateEvidenceCard`. They are candidates for removal or for wiring in.

## Not committed

`graphify-out/` is about 33 MB and is regenerated in under a minute, so it
should stay untracked (add it to `.gitignore` when committing). `.graphifyignore`
and this document are the parts intended to be tracked.
