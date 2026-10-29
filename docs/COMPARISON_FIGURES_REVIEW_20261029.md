# Comparison figures review - 2026-10-29

Trigger: an `Ag | Q1` comparison figure for one `PhCN SAM` cohort (20261027)
showed ten raw Windows paths over the forest, title, x-label and footer, Hangul
path segments as empty boxes, and a reference strip with a dummy ±0.06 scale.
Scope: `sers_core/comparison_plotting.py` (Q1-Q4 and side-by-side) and the
membership check that produced the reason. No estimator, value, window or
ledger field changed; figures still never refit.

## Root cause (E1)

Step 1 groups files by folder, so `PhCN/` (49 applied records) and
`PhCN/OCV/` (10 OCV records) become two items. At run time
`multicohort._admit` walked `PhCN/` recursively and counted the OCV files as
`unexpected`, so the cohort stopped as `membership_mismatch` and was never fit.
Admission now counts only files in the folders the item's own members came
from (`spot_summary.navigational_folder`, the same rule as step 1). New files
in those folders or in a sibling `SPOT…` folder are still refused.

## Figure fixes

| ID | Defect | Fix |
| --- | --- | --- |
| P1 | Unavailable reason printed verbatim: `missing=[...]; unexpected=[...]` with full paths, 40+ lines | State plus a path-free summary, e.g. `source files changed: 10 unexpected files`; at most 2-3 lines; full reason stays in the table and `figures.json` |
| P2 | Note centred on its row escaped the axes into title, x-label and footer | Line cap; a test keeps every note inside its axes |
| P3 | Analyst-decision reason dropped `region-1:ambiguous`, kept `assessed` | Shows `region 1 ambiguous`; lifecycle only when no region status exists |
| P4 | Reference strip with no value kept a dummy ±0.06 C scale | No x ticks without a value, as the forest already did |
| P5 | `no references` shown when references were requested but unresolved | Strip states the reference set's state; ledger gets an `unavailable` reference row |
| P6 | Empty forest still drew a zero line and grid on the dummy scale | Drawn only when a slope exists |
| P7 | Footer `1 cohort / 0 region-SPOTs / 49 source records` hid that nothing resolved | `1 cohort (0 resolved)` when any cohort is unresolved |
| P8 | Q3/Q4 cell title `0 SPOTs` for an unresolved cohort | `no resolved SPOT` / `no applied cohort` |
| P9 | Legend `SPOT SPOT A`; hollow (no-SE) marker unexplained | Prefix only when missing; `open: no SE` legend entry |
| P10 | One-SPOT median diamond hid that SPOT's marker | Median and range drawn from two SPOTs; ledger unchanged |
| P11 | Hangul drew as empty boxes | Installed CJK fonts (Malgun Gothic, NanumGothic, Noto Sans CJK KR, ...) appended as glyph fallbacks |
| P12 | Five or more SPOTs: legend ran into the forest title | Title padded above every legend row |
| P13 | Long compound labels left the canvas (row labels, strip and cell titles) | Wrapped at their ` | ` fields |
| P14 | Tall forests: suptitle drifted into the header; ~3 in empty band above the footer | Header, footer and suptitle placed in inches |
| P15 | Side-by-side legend overlapped the bottom x-label | Moved between x-label and footer |
| P16 | A two-region cohort repeated its n/a note in Q3 | One note per cohort; more than four become `+k more` |

## Verification

- `tests/test_comparison_plotting.py`: the screenshot case for all five
  figures, and a no-overlap/no-off-canvas check over normal, crowded
  (7 cohorts, long labels, 5 SPOTs x 2 regions) and mismatch scenarios.
  18 of the new cases fail on the previous code.
- `tests/test_multicohort.py::test_admission_scope_matches_intake_folders`
  fails on the previous `_admit` and passes now.

## Not changed

- `test_two_worker_capsules_equal_serial_without_second_fit` fails on Linux
  before and after this change: the monkeypatched `_process_item` is inherited
  by the forked worker and recurses into itself. This looks specific to the
  fork start method; it was not checked on Windows.
- Unit text keeps the module's ASCII style (`cm-1`, `+/-1 SE`).
