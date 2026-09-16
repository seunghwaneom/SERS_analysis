# GitNexus code intelligence

GitNexus supplements the existing [graphify map](CODE_GRAPH.md). Its graph is
derived evidence, not the source of truth: confirm important relationships in
source before editing. This setup does not replace graphify or its hooks.

## Local configuration

- `.gitnexusignore` admits the Python engine, desktop code, test code, scripts,
  documentation, and the two root Python entry points. Measurements, fixtures,
  notebooks, generated maps, and local agent state are excluded.
- `.gitnexusrc` makes analysis index-only, disables embeddings, and limits
  parsing to four workers. Existing `AGENTS.md`, `CLAUDE.md`, skills, and hooks
  are not rewritten by the documented command.
- `.omc/tools/gitnexus/` is a local directory junction to the pinned runtime at
  `%LOCALAPPDATA%/SERS_analysis/gitnexus-1.6.12`. This keeps dependency files
  outside Google Drive without changing project commands or Python dependencies.
- `.omc/gitnexus-home/` is the project-specific GitNexus registry.
- `.gitnexus/` holds the derived graph. It is locally ignored, not committed.
- `.mcp.json` contains this workstation's MCP executable and environment.
  It is excluded locally because it contains absolute paths. Its child-only
  `Path` includes the standalone OpenSSL runtime; the system PATH is unchanged.

## Windows installation

The verified runtime versions are Node 24.16.0, GitNexus 1.6.12, and LadybugDB
0.18.3. For a fresh checkout, install the runtime outside synchronized folders:

```powershell
$cache = Join-Path $env:LOCALAPPDATA "SERS_analysis/gitnexus-1.6.12"
npm install --prefix $cache --save-exact --omit=optional --no-audit --no-fund gitnexus@1.6.12 @ladybugdb/core-win32-x64@0.18.3
node "$cache/node_modules/@ladybugdb/core/install.js"
New-Item -ItemType Directory -Force .omc/tools
New-Item -ItemType Junction -Path .omc/tools/gitnexus -Target $cache
```

The explicit Windows prebuild is necessary because `--omit=optional` excludes
it as well as the unused embedding stack. npm 12 may skip lifecycle scripts;
the documented LadybugDB repair copies its shipped native binary without
changing npm trust policy. Run `node $gn doctor` after defining `$gn` below.

Do not overwrite an existing tooling directory with the junction command.
This checkout's original installation was replaced only after the cache's
unmodified analyzer identity check passed. Google Drive upload staging changed
file hard-link counts during the first installation's identity calculation;
installing outside Drive resolved that observed failure.

### Full-text search runtime

Windows FTS also needs OpenSSL 3 and the Microsoft VC++ runtime. This machine
already had the VC++ DLLs. A standalone conda-forge OpenSSL 3.5.8 runtime is at
`%LOCALAPPDATA%/SERS_analysis/openssl-3.5.8`, with distribution provenance and
license metadata retained there. It is not borrowed from another application.

For a fresh installation:

```powershell
$ssl = Join-Path $env:LOCALAPPDATA "SERS_analysis/openssl-3.5.8"
New-Item -ItemType Directory -Force $ssl
curl.exe --fail --location --output "$ssl/openssl.conda" https://conda.anaconda.org/conda-forge/win-64/openssl-3.5.8-hf411b9b_0.conda
if ((Get-FileHash "$ssl/openssl.conda" -Algorithm SHA256).Hash -ne "778f55e8fe29ec1bef0e30027ef19c38afb49c5d9d7c22019ea350e56def0279") { throw "OpenSSL checksum mismatch" }
tar -xf "$ssl/openssl.conda" -C $ssl
tar -xf "$ssl/pkg-openssl-3.5.8-hf411b9b_0.tar.zst" -C $ssl
tar -xf "$ssl/info-openssl-3.5.8-hf411b9b_0.tar.zst" -C $ssl
Remove-Item "$ssl/openssl.conda", "$ssl/pkg-openssl-3.5.8-hf411b9b_0.tar.zst", "$ssl/info-openssl-3.5.8-hf411b9b_0.tar.zst"
```

Set the process-local environment below before running the CLI. If an existing
index was created without FTS, run `node $gn analyze --repair-fts` afterward.
`doctor` must report **Full-text search: available**; a successful graph build
alone does not prove keyword search works. Embeddings remain disabled.

## CLI

In PowerShell, from the repository root:

```powershell
$env:GITNEXUS_HOME = Join-Path (Get-Location) ".omc/gitnexus-home"
$env:GITNEXUS_NO_UPDATE_NOTIFIER = "1"
$env:Path = (Join-Path $env:LOCALAPPDATA "SERS_analysis/openssl-3.5.8/Library/bin") + ";" + $env:Path
$gn = ".omc/tools/gitnexus/node_modules/gitnexus/dist/cli/index.js"

node $gn status
node $gn query "build_analysis_plan_draft" --repo sers-analysis
node $gn context build_analysis_plan_draft --repo sers-analysis
node $gn impact build_analysis_plan_draft --repo sers-analysis --direction upstream --depth 2 --limit 10
```

Refresh after changing source:

```powershell
node $gn analyze . --index-only --name sers-analysis --workers 4
```

Use `--file sers_core/config.py` to disambiguate symbols with duplicate names.
An upstream impact is a static dependency estimate, not proof that every
runtime dispatch or scientific consequence was captured.

Execution-flow extraction is bounded. The first verified build reported 939
flows and explicitly warned that entrypoint, branching, depth, and process
limits omitted other flows. An absent flow is not proof that a code path does
not exist. Keep graphify and source/reference checks alongside GitNexus.

## MCP

The project-local `.mcp.json` runs `node <absolute-installed-cli-path> mcp`
with `GITNEXUS_HOME` pointing at this repository's local registry. A
compatible client must load that project configuration; an already-running
agent does not gain tools merely because the file exists.

Start by calling `list_repos`, then select the explicit repository name:

```json
{"name": "build_analysis_plan_draft", "repo": "sers-analysis"}
```

Use that payload with `context`. For `impact`:

```json
{
  "target": "build_analysis_plan_draft",
  "repo": "sers-analysis",
  "direction": "upstream",
  "maxDepth": 2,
  "limit": 10
}
```

Do not run `gitnexus setup` for this project-local arrangement: it configures
global editor integrations. No Serena, DeepWiki, remote embedding service,
or LLM wiki generation is part of this increment.

## Verification record

Local acceptance evidence and exact installation receipts are kept in
`.omc/gitnexus-20260916/`. Software/tooling acceptance is distinct from SERS
scientific validation and native Tk acceptance; neither is performed by
indexing source.
