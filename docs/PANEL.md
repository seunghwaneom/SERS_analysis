# SERS Panel 콘솔

SERS Panel은 현재 이 프로젝트의 유일한 활성 대화형 UI이며, 여섯 단계를 한 번에 하나씩 보여 주는 페이지에서 native ASC 자료를
검토하고 저장하는 브라우저 표면이다. (`sers_local_gui` Tk 앱 및 `explorer_redesign.py` 노트북 위젯은 하위 호환용 동결 레거시로 유지된다.) 분석 상태와 수치 규칙은
`sers_core.session_workflow.SessionWorkflow`가 소유하며, Panel은 공개된 상태를
표시하고 모든 동작을 그 워크플로에 위임한다.

연구자용 순서는 [USER_WORKFLOW.md](USER_WORKFLOW.md)에 정리되어 있다.

## 실행

저장소 루트에서 다음 중 하나를 실행한다(`"SERS data analysis local.py" --gui`도 기본적으로 Panel을 실행한다).

```powershell
.\.venv-panel\Scripts\python.exe "SERS data analysis panel.py"
```

또는 `SERS panel.cmd`를 사용한다. 기본 주소는 `http://127.0.0.1:5006`이다.
포트는 `--port 5010`처럼 지정할 수 있다.

### 여러 창에서 병렬 분석

상단 **New analysis window / 새 분석 창**을 누르면 독립된 분석 세션을 연다.
브라우저 설정에 따라 새 탭 또는 창으로 열리며, 탭을 밖으로 끌어 별도 창으로
나란히 놓을 수도 있다. 같은 주소를 다른 창에서 열거나 `SERS panel.cmd`를
다시 실행해도 새 세션을 연다. 실행 중인 서버와 기존 분석은 계속 유지된다.

각 창은 입력 자료, 설정, 모델 검토, 결과와 취소 상태를 따로 보관한다.
단일 자료 분석과 여러 자료 비교 모두 창마다 독립적으로 실행할 수 있다.
분석 작업은 동시에 진행하며, 그림 생성은 Matplotlib 잠금에 따라 순서를 기다릴
수 있다. 저장할 때는 분석마다 서로 다른 새 출력 폴더를 지정한다.

브라우저의 새로고침(F5)은 새 세션을 만들므로, 결과를 보존하려면 먼저 저장한다. 창을 닫은 뒤
서버가 해당 세션을 정리하면 그 창의 작업만 취소하고 자원을 해제한다.

### 단일 피팅 저장 후 여러 저장 데이터 비교

4단계에서 피팅을 끝내고 **피팅 데이터 저장 / Save fitted data**를 누른다.
새 폴더에 모델 결정, 피크 이름, 곡선, 파라미터와 불확도, 전위·SPOT 정보,
경고를 저장한다. 기존 폴더에는 덮어쓰지 않는다. 그림·보고서 승인과 별개의
플롯용 저장이며, 기본 위치는 데이터 기본 폴더의 `output/fitted-results`이다.

나중에 새 분석 창의 1단계 **저장 데이터로 다시 그리기·비교**에서 저장
폴더를 한 줄에 하나씩 넣고 **저장 데이터 비교 / Compare saved data**를
누르면 여러 데이터셋 모드의 5단계 비교 플롯이 열린다. 하나만 불러와 다시
그리거나, 단일 피팅 저장본과 여러 데이터셋이 들어 있는 기존 비교 저장본을
함께 불러올 수 있다. `comparison.json`이 들어 있는 폴더 또는 그 파일 경로를
사용한다. 표시할 데이터셋과 참조를 선택해 비교한다. 원본 ASC 파일이나 재피팅 없이 영역·피크·전위·SPOT·그림을
선택하고 기존 비교 그림 다운로드를 사용한다. 각 저장 폴더 전체를 보관한다.

저장본별 참조 연결, 실패·미완료 상태, 원래 공통 창 기록을 유지한다. 전체 피팅
곡선이 없는 이전 비교 저장본도 저장된 요약으로 비교할 수 있지만, 개별 피팅
갤러리는 해당 저장본에 곡선이 남아 있어야 볼 수 있다.

현재 단일 분석과 검토 상태는 유지된다. 피팅 영역이 다른 결과에는 기존 C/A
비교 제한을 적용하며, 자동 영역 정렬이나 재계산은 하지 않는다. 같은 원본
스펙트럼이 중복된 저장본은 독립 데이터 비교로 넣을 수 없다.

### 분석을 유지하며 화면 업데이트

상단 **Update / refresh / 업데이트 · 새로고침**은 디스크에 반영된 화면·그래프
코드를 읽어 현재 창을 다시 그린다. 단일 분석과 여러 자료 비교의 결과, 저장 전
결과, 확정한 검토 상태를 그대로 유지하며 피팅·저장·초기화를 실행하지 않는다.
현재 단계와 유효한 입력·그래프 선택도 복원한다. 다른 분석 창은 각각 버튼을
누르기 전까지 현재 화면을 유지한다.

자료 읽기·분석·저장 중에는 버튼이 비활성화된다. 적용이 끝나면 완료 시각과 결과
유지 안내가 나타난다. 새 코드의 문법 오류나 화면 생성 오류가 있으면 이유를
표시하고 기존 화면을 유지하므로, 패치를 고친 뒤 다시 누를 수 있다.

지원 범위는 `sers_panel/live_update.py`의 화면·그림 모듈 목록이다. 분석 엔진,
자료 불러오기·코호트 검토 컨트롤러, 저장 규칙, 의존성 변경은 서버를 다시 실행해야
한다. 버튼이 없는 구버전 서버에도 최초 한 번은 새 버전 실행이 필요하다.
기존 분석을 유지하려면 종료하지 말고 `--port 5010` 등 다른 포트에서 실행한다.
이 버튼은 로컬 패치를 반영하며 원격 저장소에서 코드를 내려받지는 않는다.

### 화면 언어

화면의 기본 언어는 영어다. 한국어 화면은 `--lang ko`로 실행하거나
`SERS_UI_LANGUAGE=ko` 환경변수를 지정한다. `--lang`이 환경변수보다 우선한다.

```powershell
.\.venv-panel\Scripts\python.exe "SERS data analysis panel.py" --lang ko
& "./SERS panel.cmd" --port 5006 --lang ko
```

언어는 서버 프로세스 단위로 정해지며, 화면에 보이는 문구만 바뀐다. 기록 ID,
기계 코드, 수치 결과와 저장되는 파일(그림, CSV, manifest)은 언어와 무관하다. 공백이 있는 루트 실행 파일은
`panel serve`에 넘기지 말고 위의 직접 실행 경로를 사용한다.

### uv로 실행·배포

`pyproject.toml`이 Panel 콘솔을 `sers-analysis` 패키지로 정의하고, 의존성은
`requirements-lock.txt`와 `requirements-panel-lock.txt`의 고정 버전을 따른다.

```powershell
uv sync                      # 저장소 체크아웃에서 환경 준비 (uv.lock 사용)
uv run sers-panel            # http://127.0.0.1:5006
uv run sers-panel --no-show --port 5010

uv build --wheel             # dist\sers_analysis-<버전>-py3-none-any.whl
uv tool install dist\sers_analysis-0.1.0-py3-none-any.whl
sers-panel                   # 설치본 실행
```

기본 자료 폴더는 `G:\내 드라이브\KAIST\_CCM\SERS\NIR`이며,
결과 저장 폴더는 이 기본 폴더 아래의 `output`을 쓴다.
자료 위치는 `SERS_DATA_ROOT`로 바꿀 수 있다. `uv sync`는 lock에 없는 패키지를
지우므로 기존 `.venv`를 그대로 두려면 `UV_PROJECT_ENVIRONMENT`로 다른 폴더를
지정한다.

Step 1 also supports a saved default through **Default folder**. A valid saved
path takes precedence over `SERS_DATA_ROOT` for new sessions. On Windows it is
stored in `%LOCALAPPDATA%/SERS_analysis/default-folder.txt`; elsewhere it uses
`~/.config/SERS_analysis/default-folder.txt`. `SERS_PANEL_PREFERENCES` can select
an isolated preference file for testing or a separate installation. A missing
or unavailable saved folder falls back to the configured source path.

## 화면 구성과 단계 전환

- **머리 띠**: 제목, 적용된 코호트와 기록 수를 알려 주는 한 줄, 상태 표시
  (`Nothing running`/`Busy`/`Error` 단어와 점), `Update / refresh`, `Cancel`, `Reset…`이 항상 보인다. 계산
  오류와 거부된 동작은 머리 띠 바로 아래에 상세와 함께 표시된다.
- **왼쪽 단계 목록**: 여섯 단계를 완료(✓), 현재(주황 테두리), 열림, 잠김
  ("Locked · after step N")으로 표시하고, 위의 `N of 6 steps done`이 마친 단계
  수를 센다. 상태 단어는 범위가 모호한 `Open`/`Done`/`Ready` 대신 무엇이 어떤
  상태인지 적는다. 열려 있지만 아직 끝나지 않은 단계는 할 수 있는 일을
  (`Ready to load data`, `Ready to check background`, `Ready to find candidates`,
  `Ready to review models`, `Ready to review the summary`,
  `Ready to approve and save`), 끝난 단계는 끝난 일과 공개된 상태의 요약을
  (`Data loaded · 기록·SPOT 수`, `Background done · 보정 방식과 미수렴 수`,
  `Regions chosen · 후보·영역 수`, `Final analysis done`,
  `Summary available · 전위 수`, `Saved to <폴더>`) 적는다. 현재 단계에는
  `Current step`이 붙는다. 여러 자료 모드의 2–4단계는 `N of M cohorts done`을,
  끝나면 `All M cohorts done`(1단계는 `Members confirmed`, 4단계는
  `Comparison fitted`, 5단계는 `Result ready to review`)을 적는다.
- **현재 단계**: `Step N of 6`, 단계 제목과 목적 한 문장, 그 단계의 제어,
  접혀 있는 `Advanced settings` 카드(기본값에서 바뀐 항목 수를 제목에 표시),
  아래쪽 이전/다음 버튼이 차례로 놓인다. 다음 단계가 잠겨 있으면 버튼 옆에
  무엇을 마쳐야 열리는지 적는다.
- **버튼 강조와 글꼴**: 한 단계에서 채워진(primary) 버튼은 지금 할 일 하나뿐이다.
  보조 동작(예: `Use this folder`, 코호트 한 개에만 적용하는 버튼, 실행 뒤의
  다시 실행)은 기본 모양이고, 꺼진 버튼은 색을 잃고 이유가 글로 붙는다. 상태는
  색만으로 구분하지 않고 항상 글을 함께 둔다. 본문은 산세리프 14–16 px이고,
  고정폭 글꼴은 경로·ID(R1, 4.1)·정확한 수치와 근거 상자에만 쓴다.

단계 목록이나 이전/다음 버튼으로 화면을 바꾸는 일은 보기 전환일 뿐이며 설정,
탐색, 피팅, 승인 또는 저장을 실행하지 않는다. 전환해도 입력한 값은 그대로 남는다.

- 앞 단계가 아직 공개되지 않은 단계를 고르면 비활성 제어 대신 먼저 마쳐야 할
  단계를 한 줄로 알려 준다.
- 코호트를 적용하면 2단계로, A 결과·근거 검토를 승인하면 5단계로 화면이
  넘어간다. 영역 지정처럼 여러 번 조작하는 단계와 자동으로 끝나는 2단계는
  다음 단계 버튼으로 넘어간다.
- 초기화나 상위 입력 변경으로 보고 있던 단계가 다시 잠기면, 열려 있는 가장
  가까운 앞 단계로 돌아간다.

| 단계 | 화면의 제어와 결과 |
| --- | --- |
| 1 · 자료·코호트 | 서버 로컬 ASC 파일/폴더 경로 또는 파일 브라우저를 사용한다. 브라우저에서 현재 열린 폴더는 `이 폴더 사용`으로 경로 칸에 넣는다. 설정을 적용해 admission ledger를 확인하고, 필요하면 제외 ledger를 인정한 뒤 하나의 cohort를 적용한다. |
| 2 · 배경 제거·SPOT 평균 | cohort가 적용되면 후보 탐색 전에도 같은 배경 보정 결과의 개별 기록과 선택 SPOT 평균을 본다. 원 강도와 끝점 표시 방식은 표시 전용이다. SPOT 선택, 평균 그림, PNG/PDF/SVG/CSV/처리기록 아카이브 다운로드를 제공한다. 후보가 탐색된 뒤에는 같은 보정 그림에 후보 표지가 추가된다. |
| 3 · 후보·영역 | 후보 탐색을 실행하고 후보 표에서 후보를 체크한 뒤, 영역 만들기 상자에서 방법(새 영역으로 추가, 넓은 영역 하나로 추가, 직접 범위로 추가, 처음부터 다시)을 고른다. 미리보기가 만들어질 영역(R1 …)과 범위, 기존 영역과의 겹침을 만들기 전에 보여 주며, 이는 워크플로의 읽기 전용 검사(`preview_region_proposal`)라 실제 선택과 같은 규칙을 쓴다. 겹치면 만들기 버튼이 꺼지고 `선택 후보를 한 영역으로 묶어 만들기` 또는 `한 영역으로 묶기`가 그 자리에 나타난다. 처음부터 다시는 기존 영역을 지우기 전에 한 번 더 누르게 한다. 이미 영역에 포함된 후보는 다시 선택할 수 없다. |
| 4 · 모델 피팅·결과 검토 | 단계 위의 4.1–4.4 진행 표시(모델 평가, 영역별 모델 확정, 최종 분석, 결과·근거 검토 승인)가 지금 할 일을 말로 보여 준다. 모델 평가 후 영역마다 카드 하나에 이름(R1 …)·범위·상태, 그 영역의 모델 비교표, 모델 선택과 `Confirm model · R1` 버튼이 함께 놓인다. 선택지는 모델 이름에 `· recommended`와 `· n warning types`만 붙이고 경고 전체는 표에 남긴다. 확정한 카드는 `Recommended model`·`Analyst decision` 두 줄로 접히며 `Change decision · R1`로 다시 연다(표시만 바뀜). 단계 맨 위에는 영역 수와 `model decisions k/n done` 요약이 있다. 최종 분석 버튼 아래에는 실행할 수 없는 이유(예: `Confirm a model for R2 first.`) 또는 실행 범위(`Ready to fit: …`)가, 결과·근거 검토에는 다음 행동이 글로 표시된다. 갤러리, 기록별 성분 결과, 실패 ledger 및 A 결과·근거 검토를 확인한다. |
| 5 · 전위별 정리 (+ 선택 joint 피팅) | `Summary by potential`이 기록·전위·영역·성분 행 수와 첫 영역의 전위별 그림을 바로 보여 주고 그 아래에 기록별 성분 표를 둔다. 이 기본 화면은 다시 피팅하거나 C 작업을 시작하지 않는다. joint 피팅은 별도 선택 카드에서만 시작하며(버튼은 강조하지 않음), 시작하면 5.1–5.5 진행 표시와 다섯 부분(원자료와 후보, 성분 역할, 승인과 실행, joint 결과, 결과·근거 검토)이 열린다. 역할은 `R1 · Component 1` 같은 카드로 단계 안에 있고, 점검 상자가 적용 경로와 같은 검사(검토자·근거 누락, CC 창 등)로 적용 전에 남은 일을 알려 준다. 지금 할 일의 버튼만 primary로 강조된다. |
| 6 · 그림·데이터 승인·저장 | 6.1–6.3 진행 표시 아래에 6.1 그림·CSV 준비, 6.2 새 폴더와 함께 최종 승인, 6.3 저장이 순서대로 있고 오른쪽에 준비된 그림, 준비된 파일(그림 ID, 파일, CSV 행 수), '바꾸면 어디부터 다시 하나요?' 안내가 있다. 준비가 끝나면 6.1은 한 줄 요약과 `Edit figure or size`로 접힌다. 6.2에서는 새 저장 폴더 칸보다 먼저 이 승인에 묶이는 것(준비된 그림, 정확한 CSV, 저장될 파일 목록, 새 폴더)과 '다른 저장 방식'의 출력이 이 패키지가 아니라는 설명이 적혀 있고, 꺼진 버튼 아래에는 이유가 글로 나온다. 지금 할 일의 버튼만 primary다. joint 결과가 있을 때만 `A result` / `Joint fit` 전환이 나타나 C lane을 따로 보여 준다. 일반 결과 저장과 민감도 분석은 '다른 저장 방식' 접기에 있다. |

### Multiple datasets

Choose **Multiple datasets** under **Analysis mode** in step 1. Every confirmed
cohort gets its own independent review state and its own tab in steps 2-4,
titled `date | metal | molecule | folder`. Cohorts are never pooled, and the
comparison request is built internally, not typed as JSON.

| Step | Multiple-dataset controls |
| --- | --- |
| 1 | Type a path in **Dataset folder (server-local)** and press **Add folder**, or tick folders in the **Browse server folders** card and press **Add selected folders**. Folders load one at a time; one that overlaps an added folder is refused with its reason. **Cohorts and references to compare** lists one row per item (`date · metal (unconfirmed) · molecule · N records · cohort/reference`) with the full folder and raw ID under **Folder and ID**. Tick the items and press **Confirm comparison membership**. A saved comparison opens here too: **Saved comparison folder** plus **Load saved comparison**. |
| 2 | A **Preprocessing settings · all cohorts** box holds the shared settings, and **Apply to all cohorts** submits the same values through each cohort's own settings form, so the usual busy and unsaved-result gates apply. Nothing changes while any cohort is busy. **Range** is an explicit **Auto** / **Manual** choice: Auto hides the bounds and lists each cohort's applied search range and observed range read-only; Manual shows the editable **Candidate search start/end**, which are not the observed range or the step-5 common window. Each cohort tab splits into **Preprocessing settings · this cohort** (with a collapsed **Per-cohort override** card) and **Spectrum preview · this cohort**; the SPOT selection there only changes the displayed mean. |
| 3 | **Find candidates in all cohorts** skips cohorts that already have candidates. After building regions in one tab, **Copy regions to other cohorts of the same molecule** adds matching regions to cohorts with the same literal molecule: each copied range is built from that cohort's own candidates inside the range, and only a range with no candidate inside is added as exact manual bounds (bounds-only regions have no starting peaks). A target with an overlapping region, assessed regions or no candidates is skipped with its reason; existing regions are never replaced. |
| 4 | Opens after step 3. **Assess models in all cohorts**, then **Accept recommended models where unambiguous**: a cohort is accepted only when every undecided region has a recommended model and no auto-confirm blocking code. Anything else stays in **Needs your decision** with `Not automatic:` and its codes, for the analyst to confirm in that cohort's tab. Under **Per-cohort model decisions**, **New comparison output folder** is prefilled with a new `output/comparisons/comparison-YYYYMMDD-HHMMSS` path; then press **Fit reviewed cohorts independently**. Before either click the page states its scope: the accept button says how many cohorts it would accept, how many need your decision and how many are not ready; a readiness summary above the run counts the cohorts ready to fit, those needing a decision or an earlier step, running ones, ones with an error or unapplied settings, and the references handled separately. Nothing is fitted before the run. A cohort's cancel reads **Cancel this cohort's operation only**. |
| 5 | **Comparison results**. Opens once a run finishes or a saved comparison loads. |
| 6 | Not used. Joint fitting and reviewed publication stay in single-dataset mode. |

Steps 2-4 each start with a **cohort selector bar**: the current cohort
(molecule · metal · date), `k of n`, its status in that step and how many cohorts
need a decision; **Previous cohort** / **Next cohort**; a selector listing every
confirmed cohort with its status; and **Next cohort needing a decision**, which
wraps and skips done or running cohorts. The bar and the cohort tabs move
together, and the bar itself starts no work.

Batch buttons report one line per cohort: `Applied`, `Started`, `Copied`,
`Accepted`, `Skipped` or `Failed`, with the reason. In this mode the header hides
`Reset…`; **Cancel** stops the comparison run and every cohort operation, and
never the single-dataset session. **Cancel comparison** in step 4 also stops a
run. Run and load refusals show in the header as **Comparison error**. Load
validates the stored JSON, arrays and hash bindings; it doesn't read raw ASC
files or fit.

Step 5 reads top to bottom: a summary (independent analysis per cohort, no pooled
estimate; counts of cohorts with results shown, without results, and reference
rows), the comparison overview and its display controls, folded detail figures, the cohort table (label with raw
ID on hover, literal molecule, date, unconfirmed metal-folder label, member/SPOT
counts, plan source, state and reason), the reference rows (`No reference data`
when there are none), a per-molecule common-window summary (applied window,
participating items, exclusions with reasons, C/A-unavailable reasons), and two
folded cards: the per-item window detail and the full record. **Metal folder
group**, above the detail tabs, picks the group for those detailed figures and never changes
cohorts or common windows. The tabs are **C slopes (region-window C)**,
**Model-centre slopes (fitted centres)**, **Mean shape** and
**Side by side · one molecule**; only the last one has the literal-molecule select
(inside its tab), and the other three draw every molecule of the group. Reference
rows stay separate from applied potential. A new comparison store's window audit
shows the actual common bounds and participating or excluded items. A legacy store without an audit retains
its cohort-selected-region policy; it is not represented as a new intersection
result.

The overview has Position, Shift and Shape cards and a matching composed PNG
download. Open **Region / peak correspondence and Au baseline** and explicitly
select a local Region/candidate/component for each member, within a metal or
across Au/Ag. Names and the range of saved record centres at 0 mV aid reading;
the full local IDs remain in the options. No chemical correspondence is inferred.
An unselected or stale member has an explicit unavailable reason.

Choose **Shared Au 0 mV spectral baseline** separately, including its cohort,
Region and full peak identity. Repeats at exact applied 0.0 V are averaged within
each Au SPOT, then SPOT means receive equal weights. That one scalar is subtracted
from all selected members. Hiding Au never changes it. Missing or ambiguous
baselines withhold shifts; OCV is never substituted. SD is descriptive
between-SPOT spread conditional on the fixed baseline, without propagated
baseline uncertainty. This spectral reference does not establish an electrode
reference; electrode-reference metadata remains unconfirmed.

Shape uses separate native-grid selected-Region facets with actual y limits
0..1. Observed solid and fitted dashed curves each use their own min-max
transform. Observed SD uses the same affine scale and is clipped to 0..1 only
when drawn; unavailable or constant curves remain explicit. The colour domain
comes from every loaded comparison result before visibility filtering and is
also passed to compared single-folder observed/fitted spectra. Equal voltages
therefore retain their colours across folders. Labels use mV and one-decimal
wavenumbers; stored values retain full precision in V and cm-1. Display choices
and widgets persist across ordinary refreshes. The overview has no Area card
or Area download, and the separate Relative A(V) detail tab is removed.

The Run action fits each requested cohort once, independently. After
selected-region bounds are known, descriptor-only reprojection recalculates
region-window C/A and dependent values from the retained native corrected
observations without refitting. Load and figure rendering from a saved store
are source-free replay.
See [MULTICOHORT.md](MULTICOHORT.md) for request creation, CLI commands, and
definitions of the four quantities. In single-dataset mode, step 4 still has the
**Current cohort** and **Compare cohorts** tabs; comparing there doesn't open or
replace the current cohort analysis, result/evidence review, figure/CSV
approval, or publication save gate.

4단계 경고의 의미와 선택 재분석 방법은 [FIT_WARNINGS.md](FIT_WARNINGS.md)에 정리되어 있다.

A 결과 또는 source/cohort/region/model 같은 상위 입력이 바뀌면 그 입력에
의존하는 결과와 승인 상태는 워크플로가 폐기한다. 저장은 기존 폴더를 덮어쓰지
않으며, 현재 승인된 준비 바이트만 쓴다.

## 구조

| 경로 | 역할 |
| --- | --- |
| `sers_panel/app.py` | 콘솔 셸(머리 띠, 단계 목록, 단계 머리말·바닥), 여섯 단계 조립 |
| `sers_core/ui_text.py` | 화면 언어 선택과 `tr(영어, 한국어)` |
| `sers_panel/state.py` | `SessionWorkflow` 하나와 공개 상태 폴링 |
| `sers_panel/sections/source.py` | 자료 경로, ledger, cohort, 후보 탐색 |
| `sers_panel/sections/summary.py` | 배경 제거 미리보기와 SPOT 평균 |
| `sers_panel/sections/candidates.py` | 후보 및 피팅 영역 선택 |
| `sers_panel/sections/models.py` | 모델 비교와 명시적 확정 |
| `sers_panel/sections/results.py` | A 최종 결과, 검토, 그림과 저장 |
| `sers_panel/sections/potential.py` | 전위별 A 정리와 선택 joint C lane |
| `sers_panel/comparison_state.py` | Independent comparison workflow polling, saved-store loading, and snapshots |
| `sers_panel/sections/comparison_intake.py` | Multiple-dataset folder intake, membership, per-cohort reviews and batch actions |
| `sers_panel/sections/comparison.py` | Comparison run controls (step 4), saved-comparison load (step 1), results tables and figure tabs (step 5) |

Panel은 워커의 private snapshot을 읽지 않는다. 워커 결과는
`SessionWorkflow.poll()`을 거쳐 공개된 뒤에만 화면에 반영된다.

Comparison runs through a separate `MultiCohortWorkflow`; `ComparisonState.refresh()`
publishes its completed snapshot. The UI submits request/output paths, replays
saved results, and displays published figures. The Panel presentation layer
does not own numerical rules or the fit lifecycle.

## 검증

2026-10-11 UX 개편의 검증 결과와 확인이 필요한 점, 남은 과제는 [PANEL_UX_REVIEW_20261011.md](PANEL_UX_REVIEW_20261011.md)에 있다.

```powershell
.\.venv-panel\Scripts\python.exe -m pytest -q tests/test_panel_workspaces.py tests/test_panel_app.py tests/test_panel_human_ux.py
uvx ruff check sers_panel/app.py docs/PANEL.md docs/USER_WORKFLOW.md tests/test_panel_workspaces.py tests/test_panel_app.py
```
