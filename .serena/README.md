# Serena for SERS_analysis

Serena supplies live Python symbol retrieval, references and symbolic editing.
GitNexus remains the repository graph and impact-analysis layer.

This guide describes the verified local workstation. The repository publishes
the project filters and usage notes, not the private runtime, locally ignored
`.mcp.json`, caches or `.omc` evidence. Those local references are not files
provided by a fresh source checkout.

## Installed setup

- Official Serena v1.7.0, pinned to
  `949a27ef1e5fda1a6e7b561e777bcece345c6ffd`.
- Private runtime: `%LOCALAPPDATA%/SERS_analysis/serena-1.7.0`,
  using the existing Python 3.12.4 interpreter.
- Project-only home: `%LOCALAPPDATA%/SERS_analysis/serena-home-sers-analysis`.
  The installed version uses `SERENA_HOME`, not `SERENA_HOME_DIR`.
- `.mcp.json` adds Serena alongside the unchanged GitNexus entry. Load this
  project configuration in a compatible MCP client; it is not automatically
  activated in an already-running agent.
- The `ide` context exposes semantic tools for this single project.
  Dashboard, browser and GUI-log startup are disabled.
- Default Python backend: Pyright 1.1.403, managed by Serena through uvx.
  Its helper environment is separate from the project's analysis interpreter.
  No global LSP or agent configuration was changed.

## Source boundaries

`project.yml` limits Serena tool/index paths. `../pyrightconfig.json` separately
limits the Python server's initial workspace scan to source, test code, scripts
and the two root Python entry points. Both layers are required: Serena's filter
alone did not prevent Pyright from scanning old local task code.

The verified Python source inventory is 306 files. Data, fixtures, notebooks,
holdouts, generated maps and local agent state are excluded. Pyright may still
follow imports from admitted source; these are analysis-scope settings, not
diagnostic suppression rules.

Caches and Serena memories are local and ignored. Onboarding/memory generation
was not performed as part of the integration.

## Using the tools

Read `initial_instructions` once when beginning a Serena session. Then:

```json
{
  "name_path_pattern": "build_analysis_plan_draft",
  "relative_path": "sers_core/config.py",
  "include_body": true,
  "max_matches": 1
}
```

Send that to `find_symbol`. To find references:

```json
{
  "name_path": "build_analysis_plan_draft",
  "relative_path": "sers_core/config.py",
  "max_answer_chars": 300000
}
```

Send that to `find_referencing_symbols`. In this version, references are
grouped by file path and symbol kind, not returned as a flat array. A reference
can identify an inner variable or a file-level import. Serena locations are
zero-based; add one when reporting conventional source line numbers.

Before editing, combine GitNexus `impact` with Serena's current references.
`replace_symbol_body` accepts `name_path`, `relative_path`, and the complete
replacement definition, including its signature. Run affected behavior checks
after editing.

Serena uses its configured line-ending policy when writing a file. The isolated
Windows probe normalized LF to CRLF; this repository uses `* -text`, so inspect
the resulting diff rather than assuming surrounding bytes cannot change.
No product source was edited during this integration.

## Verified behavior

Actual project MCP calls found the target function and references in 53 files,
including the root CLI and an assignment inside
`build_explorer_gui/replace_controller_plan`. A nonexistent symbol returned an
empty result.

In a separate temporary project, an assertion failed with value 8, Serena
replaced only the requested function definition, and the same assertion passed
with value 13. The sibling function body was preserved and its file diagnostics
were empty. The temporary project was not a scientific workload.

Evidence and cleanup receipts: `.omc/serena-20260916/`.
Official source: https://github.com/oraios/serena/tree/v1.7.0
