# Multi-cohort comparison

The Run path fits each requested cohort once, independently, through the
existing analysis workflow. After selected-region bounds are known, the runner
freezes the shared bounds for each literal molecule and reprojects C/A
descriptors and their dependent relative-A values and C slopes from the native
corrected observations retained from those fits. This descriptor-only
reprojection does not fit again. By contrast, loading or rendering a saved
comparison is source-free: it validates and reads stored summaries and arrays
without opening raw ASC files or fitting. Comparison output is descriptive; it
is not reviewed evidence or a publication package.

## Comparison units and windows

A cohort is one experiment identified by date, literal metal-folder label, and
literal molecule label from the filename. Molecule labels are not merged:
`PhCN EG` and `AgPhCN EG`, for example, are separate groups. Metal is an
unconfirmed folder label. `Au2` and a missing metal folder remain their own
groups; Ag and Au are displayed separately.

For a literal molecule, region-window C/A uses the intersection of the selected
region bounds across participating comparison items. The lower bound is the
maximum of their lower bounds; the upper bound is the minimum of their upper
bounds. The window is grouped by molecule, even across metal-folder labels, but
figures remain separated by metal. Unresolved items are excluded as
participants and reported in the audit. An in-cohort reference does not add a
second copy of its cohort's window; a standalone reference set in the request
participates in the window calculation.

An empty intersection or unmatched multiple selected regions leaves the
affected group's C/A descriptors unavailable with a reason. Items without
usable native descriptor inputs are recorded as excluded. Region IDs are not
matched across cohorts, and fitted results are not changed. Projection uses
only retained, masked native corrected observations from the fits; it does not
interpolate, refit, or reconstruct values from display means. New stores include
a hash-bound `comparison-window.json` audit with original bounds, the actual
intersection, contributors, exclusions, and input identities. Legacy stores
without this audit retain their `cohort_selected_region` policy; conflicting
stored windows remain incompatible and are not silently relabelled as
intersection results.

## The four quantities

1. **Region-window C slope (Q1):** calculate region-window centroid from masked
   native corrected points. Estimate noise using the existing first-difference
   MAD over the original fit mask. Regress C against applied potential by OLS
   within each SPOT. With fewer than three distinct potentials, slope
   uncertainty is unavailable. The WLS result remains a separate stored field.
2. **Model-centre slope (Q2):** display the existing `spot_slopes` results
   without refitting. Show every fitted component K separately, ranked by
   median fitted centre rather than by component ID.
3. **Relative region-window A(V) (Q3):** divide each applied record's A by its
   SPOT denominator. First average replicate A values within each potential,
   then average those per-potential means (`replicate_first`). A zero,
   non-positive, or non-finite denominator is unavailable.
4. **Within-SPOT mean shape (Q4):** average replicate curves within potential,
   divide by the existing within-SPOT scale, then average across potentials.
   Preserve the native grid; do not interpolate mismatched grids. Do not compare
   absolute intensity between SPOTs.

Cohort summaries show the median, minimum-to-maximum range, and valid/total
SPOT counts. These summaries are descriptive, with no pooling, weighting,
cross-cohort estimator, or significance test.

## Absolute and relative wavenumber overlays

The comparison overview and response panels calculate relative wavenumber as
`ν(V) − ν(0 V)` independently for each selected dataset and peak. The baseline
uses measured applied 0 V records: average repeats within each SPOT, then
average the SPOT means equally. Each dataset/peak's 0 V mean is exactly zero
on the relative plot. OCV and near-zero potentials are not substitutes for
measured 0 V. An unavailable baseline is reported rather than borrowed from
another dataset or peak. Error bars retain between-SPOT sample SD conditional
on the fixed baseline; baseline uncertainty is not propagated.

The additional comparison selector offers separate absolute and relative
Au/Ag overlays, each with all measured potentials or exact common measured
potentials. Absolute overlays show original fitted wavenumbers and remain
available without a 0 V measurement. Both use independent equal-SPOT means
and sample SD, with descriptive free-intercept OLS on the displayed means
when at least three distinct potentials exist. Display changes do not refit
spectra or alter stored analysis results.

## Reference rows

OCV rows use the label `OCV`; non-electrochemical rows use `no potential
recorded`. Both serialize `potential_v` as `null`. They never appear on an
applied-potential axis or enter potential means. References appear separately in
the C reference strip and as dashed, native self-normalized curves in the shape
view. Reference C/A uses the audited comparison window for its molecule.

## Build a request, run it, and render figures

The following PowerShell example runs from the repository root. `--set D`
selects the fixed demo cohort set. A custom request JSON must follow the same
request contract and use its corresponding profile plan. Request files,
comparison stores, and figure output directories must be new; these commands do
not replace existing outputs.

```powershell
$W = ".omc/state/multidata-20261015/waves"
$PY = ".venv/Scripts/python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:MPLBACKEND = "Agg"

& $PY scripts/build_multicohort_request.py `
  --r1 "$W/p1/r1-cohorts.json" --set D `
  --output "$W/p2/my-D/request.json"

& $PY scripts/run_multicohort_comparison.py `
  --request "$W/p2/my-D/request.json" `
  --output "$W/p2/my-D/comparison" --workers 2

& $PY scripts/render_multicohort_figures.py `
  --comparison "$W/p2/my-D/comparison" `
  --output "$W/p2/my-D/figures"
```

The request builder also writes `request.json.profile-plan.json`; the runner
discovers this companion automatically. For a manually prepared request without
that companion, pass `--profile-plan PATH` to
`run_multicohort_comparison.py`. `--workers N` applies to cohort work; results
are stored in request order. The runner prints item states, unresolved analyst
decisions, and window compatibility.

The renderer reads a saved store and writes Q1-Q4 figures plus molecule-specific
side-by-side figures for each metal group. `figures.json` contains the series
ledger. Rendering does not refit.

## Start in Panel

In step 1, choose **Multiple datasets**. Add folders by typed path (**Add
folder**) or from the **Browse server folders** card (**Add selected
folders**), tick the items under **Cohorts and references to compare**, and
press **Confirm comparison membership**. Panel builds the request internally;
no request JSON is written by hand. Each confirmed cohort gets its own review
tab in steps 2-4.

- Step 2: **Apply to all cohorts** submits the **Shared settings for all
  cohorts** through every cohort's own form. **Per-cohort override** changes
  one cohort.
- Step 3: **Find candidates in all cohorts**, build regions in one tab, then
  **Copy regions to other cohorts of the same molecule**. Each copied range
  is built from the target cohort's own candidates inside it; a range with
  no candidate inside is skipped. Copies never replace or overlap existing
  regions. **Align overlapping regions to the wider bounds** expands matching
  actual fitting regions to the minimum lower and maximum upper bound, within
  each literal molecule. The before/after bounds are shown above the tabs.
  Matching requires a shared interval and exactly one region per cohort;
  ambiguous neighbor matches and expansions outside available coverage are
  refused. Changes keep local region IDs and local candidate evidence, clear
  old assessments/model decisions/results, and record the prior plan and
  matched intervals in the plan's alignment history. Reassess and refit the
  changed cohorts; saved comparison packages remain immutable.
- Step 4: **Assess models in all cohorts** evaluates cohorts in separate
  processes. **Align overlapping same-molecule regions before batch assessment**
  is enabled by default and applies the same expansion before evaluation.
  Disable it to assess intentionally different domains. **Concurrent assessment
  datasets** defaults to **Automatic (up
  to 4)**, bounded by available CPUs and cohort count; choose 1, 2, 4 or 8
  to limit concurrent work and memory use. The submitted limit applies to
  that assessment batch. Cohorts keep their own model candidates, screening
  budgets, random seeds and fitting options. Progress and cancellation stay
  available per cohort; cancelled or failed assessments never replace its
  published draft. Then **Accept recommended models
  where unambiguous**. Only recommendations with no auto-confirm blocking code
  are accepted; the rest wait in **Needs your decision** for an explicit
  analyst choice. **New comparison output folder** is prefilled with a new
  `output/comparisons/comparison-YYYYMMDD-HHMMSS` path. Press **Fit reviewed
  cohorts independently**. **Concurrent fitting datasets** defaults to
  **Automatic (up to 4)**: one process per cohort, bounded by available CPUs
  and the number of cohorts. Select **1 (sequential)** or an explicit limit
  of 2, 4 or 8 to control concurrency and memory use. This setting is captured
  when starting the run; changing it does not refit anything. The running
  status shows the submitted limit. Each cohort retains its reviewed model,
  fitting settings and random seed; standalone references still run sequentially.
- Step 5: **Comparison results** opens when the run finishes.
- Step 6 isn't used. Joint fitting and reviewed publication stay in
  single-dataset mode.

Editing membership or unapplied settings blocks the run until the matching
review is current.

At run time each item lists its source folder again and stops as
`membership_mismatch` if a file of its molecule was added or removed. Only the
folders its own members came from count, sibling `SPOT…` folders included; a
nested folder that step 1 listed as its own item, such as `OCV/` under a
cohort folder, is not a membership change.

Panel requests explicitly set `reviewed_per_cohort_profiles=true`: every applied
cohort must supply a hash-bound decided plan, and that plan supplies its own
reviewed preprocessing profile. The request profile still controls automatic
standalone references. Ordinary requests omit this option and retain strict
profile matching; legacy request bytes and stored hashes are unchanged.

## Load and compare results in Panel

In multiple-dataset mode, enter a folder in step 1's **Saved comparison folder**
and choose **Load saved comparison**; Panel then opens step 5, **Comparison
results**. Replay validates the hash-bound stored JSON and arrays; it doesn't
open raw data or fit. The five figure tabs are **C slopes**, **Model-centre
slopes**, **Relative A(V)**, **Mean shape**, and **Side by side**. Select the
metal group and literal molecule to inspect cohort status and reasons,
references, and any comparison window audit. A running comparison stops with
**Cancel comparison** in step 4 or the header **Cancel**.

```powershell
.\.venv-panel\Scripts\python.exe "SERS data analysis panel.py" --no-show --port 5010
```

Single-dataset mode keeps its step-4 **Current cohort** and **Compare cohorts**
tabs. Loading or running a comparison there doesn't replace the current cohort
analysis, result review, or save approvals.
