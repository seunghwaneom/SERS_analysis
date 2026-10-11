# SERS analysis

Staged analysis tooling for SERS/NIR spectra, with an isolated UV/Vis path
alongside it. The project takes raw
acquisition folders, keeps source and QC metadata attached to every record,
summarizes spots, and then fits peaks on the native spectra rather than on a
resampled display grid.

The same analysis core is reachable from three separate surfaces: a command-line
entry point, a Tk desktop application, and a Panel browser console. They share
`sers_core` and the same scientific contracts. The opt-in potential-response
task is a separate raw-source review/run/export path, not a staged-NIR or
calibrated-CC alias.

Code-navigation guides: [GitNexus](docs/GITNEXUS.md),
[DeepWiki](docs/DEEPWIKI.md), and [Serena](.serena/README.md).

## What the workflow does

1. **Load and keep provenance.** Source spectra are read with their source, QC,
   and acquisition metadata intact. For a SPOT summary you choose an acquisition
   folder and the contributing spectra; repeated spectra are averaged within a
   SPOT and condition, and SPOT means then carry equal weight
   ([`docs/SCIENTIFIC_SPOT_REVIEW.md`](docs/SCIENTIFIC_SPOT_REVIEW.md)).
2. **Choose display processing and export the descriptive summary.** Native-grid
   interpolation exists for display only. It never replaces the inputs that
   fitting consumes.
3. **Discover, select, assess, confirm.** Candidate peaks are discovered, peaks
   are selected, a padded region is prepared, models are assessed, and a model
   must be explicitly confirmed before the normal staged final analysis runs
   against the native records. The independent CPA comparison and automatic
   rejected-global fallback are separate paths described below.
4. **Recover a weak region, once.** An eligible region can request a single
   same-range retry. It leaves bounds, candidates, records, normalization, ROI,
   and baseline untouched and only raises the optimization ceiling from 3 rounds
   to 6. It does not accept a model and does not move thresholds
   ([`docs/ITERATIVE_FIT_RECOVERY.md`](docs/ITERATIVE_FIT_RECOVERY.md)).
5. **Compare CC behavior.** A dedicated comparison workflow covers task
   selection, an original spot, calibration, review, and export
   ([`docs/CC_WORKFLOW_UI.md`](docs/CC_WORKFLOW_UI.md)).
6. **Compare the CPA band.** Use the dedicated CPA comparison or the automatic
   global-assessment fallback. Fits are independent per native spectrum, so
   eligibility and sensitivity evidence should be reviewed before the numbers are
   interpreted ([`docs/CPA_BAND_COMPARISON.md`](docs/CPA_BAND_COMPARISON.md)).

7. **Analyze potential response (opt-in).** Joint native-grid observed profiles
   compare CC redistribution, center and width response, and an explicitly
   reviewed 2176 role. Instrument calibration is not fabricated, and detection,
   uncertainty, and mechanism identification remain separate
   ([`docs/POTENTIAL_RESPONSE.md`](docs/POTENTIAL_RESPONSE.md)).

Fit policy, calibration rules, eligibility thresholds, and the exact review
criteria live in those guides. They're deliberately not restated here, because
the guides are the versioned source of truth for them.

## Source layout

| Path | Contents |
| --- | --- |
| `sers_core/` | Analysis core: I/O, models, fitters, baseline and normalization, CC and CPA workflows, publication and export modules. |
| `sers_local_gui/` | Tk desktop application layer. |
| `scripts/` | Standalone validation runners. |
| `tests/` | Test suite and fixtures. |
| `docs/` | Feature and tooling guides linked throughout this file. |
| [`SERS data analysis local.py`](SERS%20data%20analysis%20local.py) | Root CLI and Tk entry point. |
| `sers_panel/` | Panel browser console layer. |
| [`SERS data analysis panel.py`](SERS%20data%20analysis%20panel.py) | Panel browser console entry point. |
| [`SERS panel.cmd`](SERS%20panel.cmd) | Windows launcher for the browser console. |

Local directories such as `.omc/` and `.gitnexus/` hold workstation state,
caches, and derived graphs. They aren't shipped documentation and aren't part of
a fresh checkout.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

[`requirements.txt`](requirements.txt) declares the ordinary requirements with
version ranges for numpy, scipy, matplotlib, ipywidgets, jupyterlab_widgets, and
nbformat, plus an exact `pybaselines==1.2.1`.
[`requirements-lock.txt`](requirements-lock.txt) pins those same **direct**
dependencies exactly. It is not a full transitive lock file: pip still resolves
the transitive dependencies itself. Pick the lock file when you want reproducible
direct pins, and the plain requirements file when you want room to move.

The commands above use Windows paths and a Windows venv interpreter. Calling
`.\.venv\Scripts\python.exe` explicitly, rather than relying on an activated
shell, keeps it unambiguous which environment is running.

## Running it

After setup, use the same interpreter you installed into:

```powershell
.\.venv\Scripts\python.exe "SERS data analysis local.py" --help
.\.venv\Scripts\python.exe "SERS data analysis local.py" --gui
```

`--help` lists the staged options, including `--base-dir`, `--data-root`,
`--analysis-type`, `--analysis-plan` and `--write-analysis-plan`,
`--report-output`, `--frozen-protocol`, `--discover-only`, `--normalization`,
and `--gui`. By default `--normalization none` preserves native detector counts.
`--gui` opens the Tk desktop application; `--discover-only` stops after candidate
discovery, which pairs well with `--write-analysis-plan` when you want to inspect
a plan before committing to a full run.

CPA analysis is also available as a Python API call,
`run_cpa_band_analysis(records, output_dir)`. That one is an API surface, not a
CLI flag.

## Optional: Panel browser console

The browser console is optional UI tooling on top of the base requirements, and
it lives in its own separately named environment so an existing Tk or Jupyter
runtime stays untouched:

```powershell
python -m venv --system-site-packages .venv-panel
.\.venv-panel\Scripts\python.exe -m pip install -r requirements-panel-lock.txt
& "./SERS panel.cmd"
```

[`requirements-panel.txt`](requirements-panel.txt) includes
[`requirements.txt`](requirements.txt) and adds Panel and HoloViews;
[`requirements-panel-lock.txt`](requirements-panel-lock.txt) pins those direct
dependencies exactly. The stack installs on Python 3.11 as well as 3.12. You can
drop `--system-site-packages` if you'd rather the environment share nothing.

The console speaks English by default. Start it with `--lang ko` (for example
`& "./SERS panel.cmd" --port 5006 --lang ko`) or set `SERS_UI_LANGUAGE=ko` for
the Korean interface; only display text changes, never identities, results or
exported files.
Setup details, the enabling conditions for each stage, and the design contract
are in [`docs/PANEL.md`](docs/PANEL.md).

A marimo notebook occupied this place until it was replaced by the console; the
reasoning, including the case for removing it without a replacement, is in
[`docs/PANEL_MIGRATION_PLAN.md`](docs/PANEL_MIGRATION_PLAN.md).

## Navigating the code

| Guide | Use it for |
| --- | --- |
| [`docs/GITNEXUS.md`](docs/GITNEXUS.md) | Code intelligence over a derived graph: symbol queries, static impact estimates, bounded flow extraction, MCP usage. It supplements source reading; it isn't source truth. |
| [`docs/DEEPWIKI.md`](docs/DEEPWIKI.md) | The local Wiki runtime: snapshot-based navigation, cited Q&A, generated articles and diagrams, and how its exports are bounded. |
| [`.serena/README.md`](.serena/README.md) | Live Python symbol retrieval, reference lookup, and symbolic editing, plus the scope filters that shape it. |

The local Wiki runtime, its working-tree snapshot, its generated exports, and the
derived graph under `.gitnexus/` are produced on a workstation, not shipped with
the source checkout. The accepted Wiki describes a frozen snapshot that includes
uncommitted source; it is not a live view of the current Git tree. Source updates
need a new snapshot and fresh documentation review. Preserve the prior snapshot
and evidence rather than treating them as disposable caches.

## Feature guides

- [`docs/USER_WORKFLOW.md`](docs/USER_WORKFLOW.md) - researcher-facing console
  workspaces A/B/C: peak analysis, SPOT summary and observed potential response,
  guided review and saving.
- [`docs/SCIENTIFIC_SPOT_REVIEW.md`](docs/SCIENTIFIC_SPOT_REVIEW.md) - SPOT
  summary construction, weighting, display processing, and the staged fit path.
- [`docs/ITERATIVE_FIT_RECOVERY.md`](docs/ITERATIVE_FIT_RECOVERY.md) - the
  single same-range retry and exactly what it does and doesn't change.
- [`docs/CC_WORKFLOW_UI.md`](docs/CC_WORKFLOW_UI.md) - CC comparison workflow and
  export.
- [`docs/CPA_BAND_COMPARISON.md`](docs/CPA_BAND_COMPARISON.md) - CPA band
  comparison, eligibility, and sensitivity evidence.
- [`docs/POTENTIAL_RESPONSE.md`](docs/POTENTIAL_RESPONSE.md) - opt-in joint
  potential response, raw provenance, uncertainty, and scientific limitations.
- [`BACKGROUND_NORMALIZATION.md`](BACKGROUND_NORMALIZATION.md) - background and
  normalization behavior.
- [`DESIGN.md`](DESIGN.md) - design notes.
- [`docs/FRONTEND_TECH_SURVEY.md`](docs/FRONTEND_TECH_SURVEY.md) - dated survey
  of frontend options, agent skills, MCP servers, and spectroscopy open source.
  It records options and their evidence; it is not an adopted decision, and its
  version and license facts are a 2026-09-17 snapshot.
- [`docs/TK_WORKFLOW_REVIEW.md`](docs/TK_WORKFLOW_REVIEW.md) - measured review of
  the Tk staged workflow: what was changed, and what still needs a decision.
- [`docs/PANEL_MIGRATION_PLAN.md`](docs/PANEL_MIGRATION_PLAN.md) - the design
  study behind that replacement, including the counter-case for removing the
  notebook without a replacement. Kept as the record of why, now carried out.
- [`docs/PANEL.md`](docs/PANEL.md) - setup, stage gates, and design contract for
  the Panel browser console.
- [`docs/VERIFY_PANEL_OUTPUT.md`](docs/VERIFY_PANEL_OUTPUT.md) - how to check the
  console's exports against an archived result on real acquisitions.
- [`GUI_TROUBLESHOOTING.md`](GUI_TROUBLESHOOTING.md) - when the desktop
  application misbehaves.
- [`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt) - third-party notices.

## Scope of the results

This project performs screening and model comparison. It does not prove
reproducibility and it does not identify mechanisms.

- Recovery produces screening evidence, not scientific acceptance, and it never
  widens a validated support envelope.
- Publication-quality figures establish neither reproducibility nor peer-review
  acceptance.
- CC scores don't identify a molecular mechanism; coupling and profile evidence
  stay conditional on the assumptions you declared.
- CPA components and branches are empirical. They don't establish molecular or
  adsorption-site assignments.

Read the outputs as comparisons under stated assumptions, and keep the
assumptions visible in whatever you report.
