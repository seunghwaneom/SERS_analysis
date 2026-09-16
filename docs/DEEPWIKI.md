# Local DeepWiki documentation

This guide records a verified workstation-local installation. Runtime files,
credentials, launchers, exports and evidence under `.omc` are intentionally not
included in the source repository; their links and commands require that local
installation. The documented Wiki uses a frozen working-tree snapshot,
including uncommitted source, and is not an assertion about the published
`main` tree.

## Current status

The local Wiki contains six source-grounded articles and 65 rendered Mermaid
diagrams. Dedicated ChatGPT OAuth generation, local embeddings, desktop/mobile
reading, source navigation, cited Q&A and both export formats are verified.

- `software_status`: PASS for the bounded local documentation runtime.
- `scientific_status`: NOT_EVALUATED; documentation is not scientific acceptance.
- `native_gui_status`: PASS_WEB at 1440x1000 and 390x844; Tk was not exercised.

Open <http://127.0.0.1:28730> and load the existing SERS Analysis project, or
paste the snapshot path below. `Refresh Wiki` regenerates content; it is not
needed simply to read the saved Wiki.

Saved exports:
[Markdown](../.omc/deepwiki-20260916/SERS_analysis-wiki.md) and
[JSON](../.omc/deepwiki-20260916/SERS_analysis-wiki.json).
They cover architecture, staged analysis, models/inference, validation,
reporting/export, and execution interfaces.

This setup does not run spectral analysis or validate scientific results.
The current holdout and prior validation roots remain outside the snapshot.

## Pinned components

| Component | Version or revision |
| --- | --- |
| [DeepWiki-Open](https://github.com/AsyncFuncAI/deepwiki-open) | `d92819a9c9f3b99416e3580ff235fc9d3adf8b89` |
| [openai-oauth](https://github.com/EvanZhouDev/openai-oauth) | npm `2.0.0` |
| Codex catalog client version | `0.154.0` |
| Verified generation model | `gpt-5.6-sol` |
| [Ollama](https://github.com/ollama/ollama/releases/tag/v0.34.1) | portable Windows AMD64 `0.34.1` |
| Local embedding model | `nomic-embed-text:latest`, 768 dimensions |
| Embedding manifest digest | `0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f` |

Runtime packages live under
`C:\Users\eomsh\AppData\Local\SERS_analysis`, outside Google Drive.
The Python environment and Node dependencies are private to the DeepWiki
checkout. Global PATH, agent permissions and existing MCP settings are not
changed.

One local upstream patch removes the custom `optimization.splitChunks`
override from `next.config.ts`. The original production build included a CSS
file as a script and raised a browser syntax error. The framework's default
chunking fixes that error without changing the UI. The local build stages
static assets for Next.js's supported standalone server.

The OpenAI streamer also uses the installed OpenAI SDK's Chat Completions API
directly. The pinned AdalFlow client otherwise ignores the configured base URL
and uses Responses API, which is incompatible with this proxy route. This
adapter was verified through a failing-first real streaming probe.

Wiki page requests pass their actual file lists separately from the writing
prompt. Explicit file questions and pages receive complete, line-numbered
originals from the validated source index. Context above 200,000 o200k tokens
fails rather than truncating; the new six-page outline uses 62,057 to 160,128
tokens per page. Unscoped questions retain ordinary semantic retrieval.
This corrects the initial Wiki's missing source context and an incorrect
answer about the CLI's conditional second pipeline call.

On mobile, the Wiki navigation is a collapsed disclosure rather than a
full-height sidebar. All page links remain reachable, and selection closes
the menu. The verified 390x844 article viewport is 577px high when collapsed.
Desktop keeps its side-by-side navigation.

Source-file links and line-range citations open the existing code viewer
inside the Wiki, with the cited lines highlighted. Its syntax colors retain
their matching dark background. Wide diagrams support the on-diagram zoom,
reset and pan controls; mobile zoom was exercised on the result-model diagram.

Local configuration uses the exact `nomic-embed-text:latest` tag, a batch size
of 100, and permits the three already-selected guides under `docs`. All 141
selected files produce 3,107 validated vectors and FAISS documents. Earlier
incomplete/subset indexes remain separate diagnostic evidence.

## Source boundary

Paste this Windows path into the repository field:

```text
C:\Users\eomsh\AppData\Local\SERS_analysis\deepwiki-snapshot-20260916\SERS_analysis
```

The snapshot contains 141 working-tree files, 3,240,874 bytes:
Python source under `sers_core` and `sers_local_gui`, both root analysis entry
points, and four workflow guides. It is not a clean-commit snapshot: existing
uncommitted source is included and each copied file has a recorded SHA-256.

Data, holdouts, fixtures, credentials, agent state, caches, backups and generated
outputs are excluded. Do not substitute the original repository root. The
missing `README.md` and `docs/MARIMO_WORKFLOW.md` were recorded, not fabricated.

The source manifest and receipt are in
`.omc/deepwiki-20260916/source-plan.json` and `snapshot-receipt.json`.
Future source updates need a new snapshot and fresh documentation; do not
silently overwrite this snapshot or treat its wiki as current after code edits.

## Authenticate once

From the repository root:

```powershell
node .omc/deepwiki-20260916/run.mjs oauth-login
```

Open the complete authorization URL printed by the command and complete the
official OpenAI login. `--no-open` avoids the proxy's Windows `cmd` URL-opening
problem. The bridge uses only
`C:\Users\eomsh\AppData\Local\SERS_analysis\deepwiki-auth\auth.json`.
Do not paste its contents into chat, commit it, or point the bridge at the
original Codex/OMO/Senpi credential stores. Login callbacks use loopback port
1455. An expired login attempt needs a fresh invocation.

## Start and stop

Run these commands in four separate terminals, from the repository root:

```powershell
node .omc/deepwiki-20260916/run.mjs ollama
node .omc/deepwiki-20260916/run.mjs oauth
node .omc/deepwiki-20260916/run.mjs api
node .omc/deepwiki-20260916/run.mjs web
```

Open <http://127.0.0.1:28730>. The backend uses port 28731, the OAuth proxy
10531 and Ollama 11434. Every service is bound to loopback. Stop each terminal
with Ctrl+C. No autostart or system service is installed.

The launcher sets process-local storage:

- Backend `APPDATA`: the task-owned path recorded in `processes.json`.
- Ollama `USERPROFILE`: `...\deepwiki-state\ollama-home`.
- Ollama models: `...\deepwiki-state\ollama-models`.
- Ollama cloud inference and web search: disabled with `OLLAMA_NO_CLOUD=1`.
- Proxy runtime state: `...\deepwiki-state\proxy`.

The OpenAI API key in the local process configuration is a non-secret
placeholder for the loopback proxy. It is not a paid OpenAI API key.
Model IDs must come from the authenticated proxy's `/v1/models` and pass a real
text-generation probe; README examples are not proof of account availability.

## Rebuild

Stop the web server, then run:

```powershell
node .omc/deepwiki-20260916/run.mjs build-web
node .omc/deepwiki-20260916/run.mjs web
```

The build embeds `NEXT_PUBLIC_WS_BASE_URL=ws://127.0.0.1:28731` for Q&A.
Changing that address requires a rebuild, not just a server restart.
Do not repull the mutable embedding tag while replaying this setup; preserve
the recorded local model digest.

The focused changes against the pinned checkout are preserved in
`.omc/deepwiki-20260916/runtime.patch`. Apply that patch only to a fresh clone
of the pinned revision before rebuilding; the current runtime already has it.

## Generation and review

All six articles were generated through the real DeepWiki UI. An independent
source audit checked all 762 citation ranges and all 62 page-selected source
entries. Three content issues and one invalid Mermaid sequence were corrected
with four outputs from the same actual OAuth-backed Ask UI. No replacement
article was hand-authored. `model-corrections.json` records exact originals,
model outputs and before/after hashes; rejected originals remain preserved.

A new generation still needs source and render review. The model can produce
incorrect wording or invalid diagrams; successful generation alone is not
documentation acceptance.

## Evidence and limitations

Evidence lives in `.omc/deepwiki-20260916/`:

- `oauth-bridge-audit.md`: authentication and streaming contract audit.
- `source-plan.json`, `snapshot-receipt.json`: boundary and copy integrity.
- `embedding-check.json`: two real, distinct, finite 768-dimensional vectors.
- `full-index-check.json`: every selected source file and all 3,107 vectors.
- `openai-stream-check.json`: the actual DeepWiki streamer through OAuth.
- `frontend-asset-debug.md`: failing-first asset regression and fix.
- `source-context-policy.md`: rejected selection approaches and final contract.
- `full-source-model-probe.json`: actual large-context OAuth generation.
- `wiki-full-source-context.json`: measured context for the new six pages.
- `qa-cli-full.json`: the unchanged CLI question now correctly traces both calls.
- `qa-unknown-final.json`: no invented calibration or publication acceptance.
- `model-corrections.json`, `final-review.md`: correction provenance and audit.
- `source-linked-wiki-browser.json`: all six final pages and 65 diagrams at both widths.
- `browser-source-viewer-readable-*.png`: real file loading and line highlighting.
- `browser-diagram-mobile-zoom.png`: usable mobile diagram enlargement.
- `preservation-final.json`: all 149 protected source/tool hashes unchanged.
- `mobile-layout-geometry.json`: responsive navigation and article measurements.
- `browser-*.png`: actual browser captures, not generated mockups.

The host Biome diagnostic baseline contains 103 pre-existing upstream
style/accessibility/hook findings. These were not suppressed. The production
build exits successfully, with a pre-existing ESLint `FlatCompat` warning;
this is not a claim that all upstream lint is clean. Host diagnostics still
report existing button/SVG accessibility and hook-dependency findings in the
upstream components. These findings were not suppressed.

Six focused source-context tests pass. Related upstream repository/file tests
have 11 passes and two setup errors because the private runtime lacks the
pytest-mock `mocker` fixture. Python helpers compile; host basedpyright is
unavailable. These limitations are recorded in `.omc/notepad.md`.

The final capture checked 130 rendered diagram instances with no render errors
or horizontal page overflow. Forty diagram/page comparison sheets and six
final page sheets were inspected. Exported page contents match the accepted
cache. See `acceptance.md` for the evidence map and retained-service cleanup.
