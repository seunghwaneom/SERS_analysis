# SERS Lab Console Design System

> **Surface Status:** The Panel browser console (`sers_panel`, launched via
> `SERS data analysis panel.py` or `SERS data analysis local.py --gui`) is the
> sole active interactive UI. The Tk desktop surface (`sers_local_gui`, opt-in
> via `--gui --legacy-tk`) and ipywidgets notebook explorer (`explorer_redesign.py`)
> are frozen legacy compatibility surfaces retained for historical parity.

## 1. Atmosphere & Identity

The console is a calm scientific workbench: warm paper-like surfaces keep long
review sessions comfortable, deep teal frames the analytical context, and amber
signals the single next action. Its signature is **evidence in place** — each
workflow stage keeps the governing spectra, regions, or model comparison beside
the controls that act on it.

## 2. Color

### Palette

| Role | Token | Value | Usage |
|---|---|---:|---|
| Canvas | `canvas` | `#F2F0E9` | Window background |
| Surface | `surface` | `#FBFAF6` | Primary cards and plot background |
| Surface alternate | `surface_alt` | `#E9EEE9` | Evidence wells, disabled controls |
| Ink | `ink` | `#173034` | Primary text and plot labels |
| Muted | `muted` | `#647477` | Secondary text and inactive stages |
| Border | `border` | `#C8D0C8` | Card, field, and plot boundaries |
| Header | `header` | `#123638` | Header and footer bands |
| Header muted | `header_muted` | `#B9CECB` | Supporting text on dark bands |
| Accent | `accent` | `#087F78` | Primary actions, selected evidence |
| Accent dark | `accent_dark` | `#075F5B` | Active text and hover state |
| Accent soft | `accent_soft` | `#D6EAE6` | Selected rows and region bands |
| Signal | `signal` | `#E4A13A` | Current stage and recommendation |
| Danger | `danger` | `#A9473F` | Errors and destructive actions |
| Danger soft | `danger_soft` | `#F4DEDA` | Destructive control surface |
| Danger hover | `danger_hover` | `#E9C7C1` | Active destructive control |
| White | `white` | `#FFFFFF` | Input fields and maximum contrast |
| Disabled | `disabled` | `#A6AFAC` | Locked or unavailable controls |
| Header accent | `header_accent` | `#7ED7CF` | Header overline |
| Trace grid | `trace_grid` | `#2B5556` | Header spectrum baseline |
| Trace grid dark | `trace_grid_dark` | `#20494A` | Header spectrum guide |
| Trace line | `trace_line` | `#65D7CE` | Header spectrum trace |
| Trace muted | `trace_muted` | `#8BB2AF` | Header trace metadata |

### Rules

- Teal communicates selection, progress, or an actionable primary control.
- Amber is reserved for the current workflow step and recommended model.
- Danger colors never decorate neutral content.
- Charts use the same semantic palette; they do not introduce a second visual
  language.
- Add a color to this table before using it in reusable UI code.

### Chart Series Palette

| Series | Hex | Key | Usage |
|---|---:|---|---|
| Gold substrate | `#B8860B` | `au` | Au cohort series and markers |
| Silver substrate | `#858C94` | `ag` | Ag cohort series and markers |
| Okabe-Ito Blue | `#0072B2` | `blue` | Series / component P1 |
| Okabe-Ito Vermilion | `#D55E00` | `vermilion` | Series / component P2 |
| Okabe-Ito Bluish Green | `#009E73` | `bluish_green` | Series / component P3 |
| Okabe-Ito Orange | `#E69F00` | `orange` | Series / component P5 |
| Okabe-Ito Sky Blue | `#56B4E9` | `sky_blue` | Series / component P6 |
| Okabe-Ito Reddish Purple | `#CC79A7` | `reddish_purple` | Series / component P4 |
| Dark Slate | `#2B3A4A` | `dark_slate` | 7th series / high-contrast accent |

## 3. Typography

### Scale

| Level | Tk specification | Usage |
|---|---|---|
| Display | Georgia 23 bold | Product title |
| Section title | Georgia 14 bold | Analysis canvas and card titles |
| Body | Bahnschrift 10 regular | Controls and explanatory copy |
| Label | Bahnschrift 9 bold | Field and section labels |
| Supporting | Bahnschrift 9 regular | Hints and empty states |
| Data | Cascadia Mono 8–9 | Status, values, model names, axis annotations |
| Micro | Cascadia Mono 7 bold | Stage states and compact metadata |

### Font Stack

- Display: `Georgia`, falling back to Tk's serif default.
- UI: `Bahnschrift`, falling back to Tk's sans-serif default.
- Data: `Cascadia Mono`, falling back to Tk's monospace default.

Three families are retained because the existing console assigns distinct jobs
to editorial identity, operational controls, and tabular scientific evidence.
Plot labels follow the UI/data roles rather than Matplotlib defaults.

## 4. Spacing & Layout

### Base Unit

All spacing derives from 4 px.

| Token | Value | Usage |
|---|---:|---|
| `space-1` | 4 px | Tight inline separation |
| `space-2` | 8 px | Control groups and compact rows |
| `space-3` | 12 px | Card-to-card gaps |
| `space-4` | 16 px | Window inset and standard card padding |
| `space-5` | 20 px | Comfortable panel padding |
| `space-6` | 24 px | Major workspace separation |

### Desktop Grid

- Minimum supported window: 1040 × 900 px.
- Default window: 1160 × 900 px.
- Header, workflow rail, source selector, and footer remain full width.
- The analysis workspace uses a compact control column and a wider evidence
  column. The evidence column owns plot growth.
- Long evidence belongs inside its own bounded region; it must not push the
  footer out of view.
- Tk grid weights determine growth; the control column has a readable minimum.
- In CC comparison, the task switch and action strip are outside every scrolling
  canvas. The normal confirmed-peaks setup fits at 1040 x 900 without scrolling.
- The compact CC pane reserves 460 px; the evidence column receives growth.
  Long audit identities belong in bounded details, not the normal setup form.

## 5. Components

### CC Task Workspace

- **Structure**: a fixed task switch, compact original-spot selector, confirmed
  peak summary with `Edit peaks`, three role selectors, two calibration fields,
  and a fixed action strip beside the existing embedded CC evidence notebook.
- **Normal state**: original spot, all roles, both calibrations, readiness and
  Run/Export/Cancel are simultaneously visible at 1040 x 900. The full candidate
  editor and raw spot combination controls do not occupy this state.
- **Peak editor**: `Edit peaks` replaces the compact CC body with the existing
  candidate/group controls; `Return to CC setup` restores the compact body.
  Editing never invents or silently confirms peak bounds.
- **Identity**: role choices show discovery-order P numbers and centers, while
  existing candidate IDs remain the only request/provenance identities. Full
  IDs and paths remain available in Audit/details.
- **Errors**: original-input, role and calibration errors appear under their
  owning group. The fixed readiness line names the first incomplete group;
  invalid Run remains disabled. Editing itself does not raise a modal.
- **Advanced policy**: Guided hides the existing JSON policy without changing
  its value. Advanced exposes a collapsed-by-default policy editor. Both sigma
  calibrations remain explicit, finite positive input in every control level.
- **Continuity**: Peak/CC and Guided/Advanced switches preserve entered values,
  both result objects and the current input revision. Source/profile changes,
  role/calibration edits and existing stale/cancel guards remain authoritative.
- **Actions**: Discover, Confirm peaks, Run CC, Export and Cancel retain their
  existing handlers. Roles and calibration are workflow states, not disabled
  buttons. Cancel stays visible, enabled only during an uncancelled operation.
- **Scroll ownership**: only the expanded peak editor, explicitly expanded
  advanced policy and bounded evidence views may scroll. Normal setup, current
  action, task switch, source row and footer do not depend on scrolling.
- **Accessibility**: keyboard order follows source -> roles -> calibrations ->
  Run/Export/Cancel; every action has a visible verb, and task switching offers
  an explicit return to peak analysis. Existing palette/fonts/spacing apply.
- **Motion**: none; layout and state changes are immediate and deterministic.

### Workflow Rail

- **Structure**: five numbered stages plus a full-width contextual hint.
- **States**: completed (teal), current (amber), busy (amber + running), locked
  (muted), failed (danger in global status).
- **Accessibility**: stage number, title, and state remain visible text; color is
  never the only indicator.
- **Motion**: none; workflow changes are immediate and deterministic.
- **Layout**: full-width cluster above the workspace.

### Panel Console Shell

- **Structure**: a full-width `header` band (title and overline, one session
  line naming the applied cohort, the status pill, `Cancel` and `Reset…`), an
  error/discard notice strip beneath it, then a wrapping two-column body: the
  step list (`flex: 1 1 240px`, at most 320 px) and the current step
  (`flex: 999 1 640px`). The current step shows `Step N of 6`, its title in the
  display face, a one-sentence purpose, the step's controls, its collapsed
  `Advanced settings` card and a footer with previous/next buttons.
- **Step list states**: done (teal marker with a check), current (amber
  2 px border, amber marker, `aria-current="step"`), open (teal outline
  marker), locked (dashed border, muted text, "Locked · after step N"). A
  finished step's note summarizes published state (records and SPOTs, the
  baseline method and non-converged count, candidates and regions).
- **Navigation**: choosing a step only changes the view. A locked step can
  still be chosen and shows why it is locked instead of disabled controls. The
  footer names the next step and, when it is locked, says what opens it.
- **Advanced settings**: one collapsed card per step whose title counts the
  values changed from their defaults (`Advanced settings · 2 changed from
  default`); each row keeps its default, unit and changed marker.
- **Language**: English by default; `--lang ko` or `SERS_UI_LANGUAGE=ko`
  selects Korean. Only display text changes; identities, machine codes and
  exported files do not depend on the language.
- **Accessibility**: the status pill is the single polite live region; the step
  list is a `<nav>` of real buttons; every state is named in words; touch
  targets are at least 40 px high.
- **Motion**: none.

### Region Builder (Panel step 3)

- **Structure**: the candidate table, then a wrapping row of the builder
  (`flex: 1.3 1 460px`, white with a 2 px `signal` border because it holds the
  step's next action) and the region list (`flex: 1 1 300px`). The builder
  shows what is selected, one "how" choice, only the inputs that choice uses,
  a preview, one create button and its recovery buttons.
- **Modes**: add as new regions (existing regions stay), add one wide region
  (selected peaks + margin), add a manual range (no candidates), start over
  (replace all regions). The margin input appears only for the wide region and
  the bounds only for the manual range; grouping applies to add and start over.
- **Preview**: computed by `SessionWorkflow.preview_region_proposal`, the same
  materialization and guards as the selection, publishing nothing. Allowed:
  "Will create:" with each region's name (R1 …), range and candidates, plus
  "No overlap with the existing regions". Blocked: `danger_soft` box naming the
  reason; the create button is disabled with its reason as visible text.
- **Recovery**: a self-overlapping selection offers "Group the selected
  candidates into one region and create"; an overlap with an existing region
  offers "Merge into one region" before any refusal. Recovery buttons are the
  primary action while the plain create is blocked.
- **Confirmation**: starting over with existing regions asks once in place
  ("This removes R1 … press again"); changing the selection, mode or regions
  forgets the first press.
- **Region list**: one card per region with its name, range, kind
  (single-peak, multi-peak, manual range), members and stable region ID.
- **Motion**: none.

### Model Review (Panel step 4)

- **Progress**: a four-part strip above the step (4.1 assess, 4.2 confirm a
  model per region, 4.3 run the final analysis, 4.4 approve the result and
  evidence review). Each part says Done, Now or Waiting in words; Now carries
  `aria-current="step"` and a `signal` top border, Done an `accent` one,
  Waiting a dashed `border` one. 4.2 adds "n of m confirmed". It reads
  published state only.
- **Region cards**: one card per selected region, in region order. The header
  gives the name chip (R1 …), range and candidate count, and a status pill in
  words: "Needs a confirmed model" (white, `signal` border), "Confirmed ·
  model" (`accent_soft`, `accent_dark` text) or "No finite fit"
  (`danger_soft`). The body is that region's compact comparison table and,
  directly under it, the model select and "Confirm model · R1". The first
  undecided card is white with a 2 px `signal` border; the others are
  `surface` with a 1 px `border`.
- **Model options**: model name and component count, then "· recommended" and
  "· n warning types" when they apply. The types are the table's warning
  categories (`assessment_warning_categories`), so both always agree; the table
  carries every warning in full.
- **Folding**: a confirmed card folds to its header and one line (accepted the
  recommendation, or chosen instead of it) with "Change model · R1". Reopening
  is presentation only and changes no decision.
- **Gates**: "Assess models" is enabled only while regions await assessment,
  which is the only state the core accepts. "Run final analysis" has its
  reason as visible text under it:
  regions still to select, which regions still need a model (by name), the
  running operation, or the scope it will fit. The result and evidence review
  states its next action (run the final analysis, prepare the evidence, check
  and approve, approved).
- **Motion**: none.

### Potential Summary and Joint Fit (Panel step 5)

- **Summary first**: "Summary by potential" opens with a facts row (raw
  records, potentials, regions, component rows as `surface` chips with the
  number in the data font), a read-only note, the first region's figure (the
  region select defaults to it; changing it is presentation only), then the
  per-record component table. A figure that cannot be drawn says why in an
  error box instead of breaking the step.
- **Optional card**: the joint fit lives in its own white card with a 1 px
  `border`, a sentence on what it does and does not do, a default-colour start
  button (the footer's "Next" stays the primary action) and its gate as
  visible text.
- **Progress**: once started, a 5.1–5.5 strip (review raw data and
  candidates, confirm roles and apply settings, approve the inputs, run the
  joint fit, approve result and evidence review) using the step 4 strip
  markup; 5.2 adds "n of m roles complete".
- **Parts**: numbered `h4` headings group the lane. Hashes, raw tables, the
  per-model table and audits sit in collapsed folds; each result figure family
  is its own `<details>` fold with only the first open.
- **Role cards**: one `surface` card per role, titled "R1 · Component 1" in an
  `accent` chip, an origin pill ("Reviewed candidate" in `accent_soft`, "Manual
  role" in `surface_alt`) and the role ID in the data font. Every field stays
  visible whatever the origin, so no hidden value reaches the payload.
- **Role check**: a box above "Apply" runs the same builder as the apply (no
  side effects) and lists what still stops it: missing reviewers or manual
  rationales by role, then a settings refusal in plain words (the CC window
  outside the observed window). Ready shows `accent_soft`; not ready a 2 px
  `signal` border. It also says when the values are applied, or changed since.
- **Emphasis**: only the button of the current part is primary.
- **Motion**: none.

### Approve and Save (Panel step 6)

- **Lanes**: the A result lane is shown by default. A segmented `A result` /
  `Joint fit` switch appears only when a linked joint result exists; without
  one, a line says so. Each lane keeps its own approvals.
- **Progress**: a 6.1-6.3 strip (prepare figure and CSV, final approval with
  a new folder, save the approved package) with the lane's next action as a
  status line under it.
- **Two columns**: the left column (`flex: 1.3 1 460px`) holds the three
  numbered parts; the right (`flex: 1 1 320px`) holds the prepared figure at
  its own aspect, the prepared files (figure ID, files, CSV rows) with the
  exact-CSV download, and "If you change something, where do you restart?".
- **Folding**: a prepared, current 6.1 folds to one line (figure, region,
  components, records, size; files) with a quiet "Edit figure or size";
  reopening changes nothing.
- **Approval**: 6.2 states the folder rule (new, outside the input folder,
  never overwritten) and lists what the approval binds. Disabled approve and
  save buttons carry their reason as text beneath them.
- **Emphasis**: only the current part's button is primary. Ordinary and
  sensitivity exports sit in "Other save options", folded.
- **Footer**: the last step says the status bar shows where the package went.
- **Motion**: none.

### Card

- **Structure**: `ttk.LabelFrame` with a concise overline label and grouped
  contents.
- **Variants**: setup, candidates, decision, guided actions, analysis canvas.
- **States**: normal, disabled children, empty content, inline error.
- **Accessibility**: section names are visible; tab order follows task order.
- **Motion**: none.

### Button

- **Variants**: primary, secondary, quiet, danger.
- **States**: default, active, focus, disabled.
- **Accessibility**: visible focus color, explicit verb labels, no icon-only
  actions.
- **Motion**: native Tk pressed state only.

### Evidence List

- **Structure**: scrollable list with monospace values and adjacent action hint.
- **States**: empty, available, selected, included, excluded, merged, disabled.
- **Accessibility**: selection is encoded by text (`[IN]`) in addition to color.
- **Layout**: list owns its vertical scroll.

### Intake Controls

- **Structure**: a `Quiet.TButton` pair (`Load profile…`, `Load plan…`) beside the
  profile chip, plus a `Chip.TLabel` that names the loaded plan.
- **Variants**: profile import and analysis-plan import.
- **States**:
  - hidden — Guided control level hides both buttons through `grid_remove`;
    every entered value and the loaded-plan chip survive the switch;
  - available — Advanced control level, no operation running;
  - disabled — an analysis operation is running;
  - loaded — the plan chip shows `Plan <first 12 hash characters> · <file name>`;
  - none — the plan chip reads `Plan: none loaded`.
- **Accessibility**: explicit verb labels, keyboard order directly after the
  control-level radio group, and file identity carried as visible text.
- **Semantics**: a profile import invalidates the draft and clears stale results;
  a plan import restores the saved lifecycle, regions, assessments, decisions and
  preprocessing provenance instead of resetting them. A rejected file changes no
  state and reports the parser's own reason in the footer error text.
- **Motion**: none.

### Numeric Preprocessing Fields

- **Structure**: `space-2` label/entry rows inside the existing
  `Before peak search and fitting` card, below the two retained checkboxes.
- **Fields**: spike threshold, spike passes, spike max width `cm⁻¹`, and endpoint
  fraction.
- **States**: hidden (Guided), editable (Advanced), rejected (inline error plus
  restoration of the last accepted value), and committed (draft invalidated once).
- **Defaults**: both checkboxes stay on; the entries show the current effective
  values and never silently disagree with the recorded provenance.
- **Accessibility**: each entry keeps a visible label with its unit; commits are
  bound to `Return` and focus loss so no value is applied without the analyst
  leaving the field.
- **Motion**: none; a committed value clears stale evidence immediately.

### Source & QC

- **Structure**: a third `Evidence.TNotebook` tab holding a retained admission
  ledger, the seven acquisition-condition fields, and conflicting/missing rows.
- **States**:
  - empty — no admission has been attempted; the panel names Discover as the
    next action;
  - retained — every discovered file is listed once with `[ADMITTED]` or
    `[SKIPPED]`, its short source digest, and, when excluded, the exact loader
    reason. The ledger survives the excluded-source acknowledgement modal;
  - digest unavailable — a discovered file whose bytes could not be read shows
    `digest unavailable`; a digest is never invented;
  - not recorded — a condition field with no evidence shows `not recorded` in
    `muted`; no instrument value is inferred;
  - conflicting — a field with disagreeing evidence shows every distinct value in
    `danger` and is repeated in the conflicting row;
  - stale-cleared — source, profile, preprocessing, and restart changes clear the
    panel before the next operation begins.
- **Accessibility**: admission state is carried by the `[ADMITTED]`/`[SKIPPED]`
  text prefix as well as color; every condition keeps its field label and unit;
  the ledger owns its vertical and horizontal scroll and is keyboard focusable.
- **Layout**: the ledger owns list scrolling on both axes, so a long exclusion
  reason stays readable at the smallest supported width instead of being clipped;
  condition rows stay in a two-column grid so long reasons never push the footer
  out of view.
- **Motion**: none; the panel is redrawn only after main-thread state publication.

### Analysis Canvas

- **Structure**: title, stage summary, Matplotlib canvas, compact legend/evidence
  footer.
- **Variants**:
  - empty guidance;
  - discovered spectra with candidate markers;
  - selected spectra with region bands;
  - assessed model comparison using AICc as the primary complexity-aware
    signal, requiring a meaningful margin and BIC agreement; reduced
    chi-square remains descriptive adequacy evidence only;
  - final observed/fit/residual evidence.
- **States**: empty, loading, populated, error, stale-cleared, closed.
- **Accessibility**: every chart has a visible title and plain-language summary;
  model eligibility and recommendation use labels and color; toolbar-free
  keyboard operation does not trap focus.
- **Motion**: no animated transitions. Redraws occur only after published state
  changes.
- **Layout**: the evidence column owns canvas expansion. Plot labels remain
  inside their axes at the default window size.

### Status Footer

- **Structure**: text status, semantic color dot, error text, provenance phrase.
- **States**: ready, busy, cancelling, cancelled, failed.
- **Accessibility**: text duplicates every color state.

### Publication Review

- **Panel approval flow**: keep result/evidence acknowledgement, prepared
  figure/data inspection, and final destination approval as separate actions.
  A result acknowledgement never certifies convergence or scientific validity.
  The primary save action publishes the approved PDF, 600 dpi PNG, plotted CSV
  and bound manifest without fitting, bootstrapping or rendering again.
- **Panel controls**: use the existing card, button and evidence primitives.
  Figure identity, record identity, component and physical page dimensions stay
  visible. Submit captures an immutable selection; equal-voltage records remain
  distinct. C observed-profile quantities retain their uncalibrated labels.
- **Panel state changes**: editing geometry or selection requires preparation
  again; editing the destination requires final approval again but preserves
  prepared bytes. Neither edit discards a valid result acknowledgement. Source
  or numerical-result changes retire the affected domain's downstream approvals.
  Busy work shows only the last published state, never a worker snapshot.
- **Panel evidence**: contain the full prepared image at its natural aspect
  ratio, show numeric row count and asset identities, and offer the exact CSV
  for inspection. Final approval and save have visible disabled reasons.
  Existing ordinary reports and sensitivity analysis remain clearly labelled
  separate, optional actions rather than the primary reviewed-save path.
- **Structure**: a resizable retained-evidence list beside five exact figure
  groups, with a fixed header and export/status footer.
- **Viewports**: 1180 x 820 px by default; 1040 x 700 px minimum for this review
  window, independently of the main analysis window.
- **Layout**: the evidence pane starts at 320 px and can be resized. Its list
  owns row scrolling; each figure canvas owns preview scrolling.
- **Evidence**: Identity and Publication stay visible in the compact list.
  A bounded, read-only detail area below it shows the selected identity, level,
  publication state, and every recorded reason. Details wrap and own their
  vertical scroll so long identifiers never hide scientific status.
- **Preview**: fit the complete image width to the available canvas, preserving
  aspect ratio. Tall figures use vertical scrolling. Turning off "Fit preview
  width" restores original pixels for close inspection. Resizing never changes
  scientific figures or exported assets.
- **States**: loading, fitted preview, original-size preview, unavailable,
  source failure, exporting, and closed. A failure clears all healthy images.
- **Reference**: adapt the list/detail and aspect-ratio containment principles
  from [StyleGallery list-detail](https://github.com/changeroa/StyleGallery/blob/main/patterns/split-sidebar/list-detail.md)
  and [frame](https://github.com/changeroa/StyleGallery/blob/main/patterns/media-fit/frame.md).
  Scientific images are contained, never cropped to fill a decorative frame.

## 6. Motion & Interaction

- The desktop tool uses no decorative animation.
- Selection, stage, and analysis updates redraw immediately after main-thread
  state publication.
- Busy work preserves the last published view and labels it through status; a
  partial worker result is never rendered.
- Source, modality, control-level, profile, and restart changes clear stale
  evidence before another operation begins.
- Keyboard order follows the analysis task: source → mode → candidate actions →
  guided actions → decision controls.

## 7. Depth & Surface

### Strategy: borders plus tonal shift

- Canvas, primary cards, evidence wells, and dark bands form four tonal levels.
- Cards use a single 1 px `border` outline; reusable cards do not add shadows.
- Selected regions use `accent_soft`; disabled wells use `surface_alt`.
- The analysis canvas uses a `surface` figure face and subtle gridlines derived
  from `border`, keeping data marks visually dominant.

## 8. Accessibility Constraints & Accepted Debt

### Constraints

- Target WCAG 2.2 AA contrast: 4.5:1 for body text and 3:1 for large text and
  non-text controls.
- Every interactive control has a visible focus state and reachable tab order.
- Color is never the sole carrier of stage, selection, recommendation,
  eligibility, error, or completion.
- Scientific values retain readable units and full model-family names.
- Empty, loading, error, and no-candidate states provide a concrete next action.
- Plot labels must remain legible at 1040 × 900 and 1160 × 900.

### Accepted Debt

| Item | Location | Why accepted | Owner / Exit |
|---|---|---|---|
| Platform font metrics vary | Tk and Matplotlib text | Bahnschrift and Cascadia Mono may fall back on non-Windows hosts | Recheck captures when another desktop platform becomes supported |
| Native Tk accessibility tree is shallow on Windows | Whole desktop surface | Current provider exposes panes more reliably than control names | Keep visible labels complete; revisit if Tk/UIA support improves |
| No small-screen/mobile layout | Tk desktop app | Scientific review requires a desktop canvas and keyboard workflow | The Panel console reflows down to 390 px since 2026-10-16 (step list collapses below 900 px); Tk keeps the desktop minimum |
