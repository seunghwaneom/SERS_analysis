# SERS Panel 콘솔

브라우저에서 도는 분석 표면이다. 연구자용 작업 공간 셋을 담는다.

| 작업 공간 | 입력과 목적 | 완료 |
| --- | --- | --- |
| A · 피크 분석 | native ASC 기록; 후보·영역·적격 모델을 명시적으로 선택 | 최종 피팅, 전위 기울기, 진단 그림, 결과 저장 |
| B · SPOT 요약 | 하나의 획득 코호트; 기여할 물리적 SPOT 선택 | 기술 통계 평균·비교 그림과 다운로드 아카이브 |
| C · 관측 전위 응답 | 검토된 원 counts; 명시적 후보 역할과 모델 설정 | 보정되지 않은 observed-profile 결과와 불변 보고서 |

A와 B는 자료 불러오기와 코호트 선택을 공유한다. 작업 공간 전환은 표시 동작이며
입력·결과·승인을 바꾸지 않는다. 이 콘솔이 이전의 노트북 표면을 대체했고, Tk
데스크톱은 그대로 동작한다. 연구자용 안내는 [`USER_WORKFLOW.md`](USER_WORKFLOW.md)에
있다.

전환의 배경과 남은 단계는 [`PANEL_MIGRATION_PLAN.md`](PANEL_MIGRATION_PLAN.md)에
있다.

## 설치와 실행

대체된 노트북 표면과 같은 방식으로 자체 환경을 쓴다. 기존 Tk/Jupyter 런타임의 패키지를
바꾸지 않는다.

```powershell
python -m venv --system-site-packages .venv-panel
.\.venv-panel\Scripts\python.exe -m pip install -r requirements-panel-lock.txt
& "./SERS panel.cmd"
```

브라우저가 `http://127.0.0.1:5006`에서 열린다. 창을 닫거나 Ctrl+C로 종료한다.
포트를 바꾸려면 `& "./SERS panel.cmd" --port 5010`처럼 넘긴다.

`requirements-panel.txt`는 범위를 두고, `requirements-panel-lock.txt`는 직접
의존성을 정확히 고정한다. `requirements-lock.txt`와 같은 철학이며 전이 의존성은
pip가 해석한다.

## Python 버전

**3.11에서 동작한다.** Panel 1.9.4가 `requires-python >= 3.10`이고 `bokeh`를
`<3.10.0`으로 고정하므로, Python 3.12를 요구하는 bokeh 3.10은 해석 대상이 되지
않는다. 이 저장소 환경의 3.11.15에서 실제 해석한 결과는 panel 1.9.4 ·
bokeh 3.9.2 · holoviews 1.23.2 · param 2.4.2 · pandas 3.0.6이다. 3.12를 요구하는
것은 Panel의 다음 메이저이며 아직 출시되지 않았다.

새로 들어오는 의존성 중 둘은 짚어둘 만하다. `panel-material-ui`는 Panel 1.9에서
선택이 아니라 필수이고, `pandas`는 이 프로젝트가 기존에 선언하지 않던 패키지다.

## `panel serve`를 쓰지 않는 이유

`SERS data analysis panel.py`를 `panel serve`에 넘기면 안 된다. Bokeh는 라우트를
파일 이름에서 만드는데, 이 저장소의 루트 진입점 이름에는 공백이 있어 브라우저가
도달할 수 없는 라우트가 생긴다. `%20`, `+`, 밑줄 어느 인코딩으로도 404다.

그래서 런처는 스크립트를 직접 실행하고, 스크립트가 `pn.serve(build_app, ...)`로
앱 객체를 서비스한다. 콘솔은 `/`에 놓이고 파일 이름 규칙도 유지된다.

패키지 모듈을 가리키면 `panel serve`도 정상 동작한다.

```powershell
.\.venv-panel\Scripts\python.exe -m panel serve sers_panel/app.py
```

## 구조

| 경로 | 역할 |
| --- | --- |
| `sers_panel/theme.py` | `DESIGN.md`의 22개 색 토큰, 3단 폰트, 4px 스페이싱을 CSS로 옮긴 것 |
| `sers_panel/state.py` | `SessionWorkflow` 하나와 1초 폴링 틱 |
| `sers_panel/app.py` | 콘솔 셸: 머리말, 상태줄, 취소·리셋, 오류 알림, A/B/C 선택과 단계 표시 |
| `sers_panel/sections/source.py` | 1단계(A·B 공통): 자료 경로·탐색 범위 폼, admission ledger, 코호트 선택; A 전용 후보 탐색과 원본 미리보기 |
| `sers_panel/sections/candidates.py` | 2단계: 후보 표, 영역 지정, 여유 범위, 수동 영역 |
| `sers_panel/sections/models.py` | 3단계: 적격성 평가, 영역별 확정·반복 피팅·범위 확장 |
| `sers_panel/sections/results.py` | 4·5단계: 최종 분석, 결과 그림, 내보내기 |
| `sers_panel/sections/summary.py` | B: SPOT 선택, 표시 전용 처리, 기술 통계 평균 그림과 아카이브 |
| `sers_panel/sections/potential.py` | C: 원자료 불러오기·실험 선택·원자료 검토, 안내형 역할 행, 설정 적용, 명시적 승인, 실행·부트스트랩·내보내기 |
| `SERS data analysis panel.py` | 루트 진입점 |
| `SERS panel.cmd` | Windows 런처 |

분석 상태는 이 표면이 소유하지 않는다. 모든 호출은
`sers_core/session_workflow.py`의 `SessionWorkflow`를 지나고, 백그라운드 결과를
공개하는 통로는 `poll()` 하나뿐이다. `state.py`의 틱은 그 `poll()`만 호출한다.

서버는 단일 스레드로 돈다(`pn.config.nthreads = 0`). 워크플로가 자기 워커
스레드를 이미 소유하고, `sers_core/plotting.py`의 `MATPLOTLIB_LOCK`이 동시 렌더에
안전하지 않기 때문이다.

## 배선에서 지킨 계약 둘

**폼은 제출해야 값이 넘어간다.** `SubmitForm`은 제출 전까지 `value`가 `None`이고,
제출 순간의 스냅숏을 들고 있다. 제출 뒤에 위젯을 만져도 스냅숏은 바뀌지 않는다.
탐색 범위와 배경 보정 선택은 분석 기록의 일부이므로, 버튼을 누른 순간 위젯에
들어 있던 값이 아니라 **검토하고 제출한 값**으로 실행되어야 한다. 액션 핸들러는
`form.value`를 읽고 `widget.value`를 읽지 않는다.

**표 선택은 행 번호가 아니라 id로 기억한다.** 표는 상태가 공개될 때마다 다시
그려지고, 위치 기반 선택은 그때 그 자리를 차지한 다른 후보를 가리키게 된다.
Tk 표면이 같은 결함을 갖고 있다가 고쳤다([`TK_WORKFLOW_REVIEW.md`](TK_WORKFLOW_REVIEW.md) §1).
`SelectionTracker`가 선택을 candidate id로 보관하고 재생성 뒤 위치를 다시
구하므로, 사라진 후보의 선택이 옆 후보로 옮겨가지 않는다.

## 단계별 활성화 조건

노트북과 같은 조건을 그대로 옮겼다. 모든 조건에 `workflow.busy`가 함께 걸린다.

| 동작 | 활성화 조건 |
| --- | --- |
| 설정 적용 · 자료 불러오기 | 폼 제출. admission ledger만 만들고 후보를 탐색하지 않는다 |
| 선택한 코호트 적용 | ledger가 있고 코호트를 골랐을 것. 여러 실험 폴더는 자동으로 합치지 않는다 |
| 1 · 선택 코호트에서 후보 탐색 | ledger가 있고 코호트를 적용했을 것 (A 전용) |
| 선택한 SPOT 평균 그림 만들기 | 코호트를 적용했고 SPOT을 하나 이상 체크했을 것 (B). 피팅이 아니다 |
| 2 · 선택 후보로 영역 지정 | 후보를 하나 이상 선택했을 것 |
| 선택 피크 + 여유 범위 | 후보를 하나 이상 선택했을 것 |
| 수동 영역 적용 | 수동 범위를 제출했고 draft가 있을 것 |
| 3 · 모델 적격성 평가 | 피팅 영역이 하나 이상 있을 것 |
| 모델 확정 · {영역} | 적격 모델 목록이 비어 있지 않을 것 |
| 반복 피팅 · {영역} | `can_iterative_refit_region` |
| 범위 확장 후 재평가 · {영역} | `can_widen_no_eligible_region` |
| 권장 모델 모두 수락 | `can_accept_recommended_decisions` |
| 4 · 최종 분석 실행 | 모든 선택 영역의 결정이 확정되었을 것 |
| 분석 결과 저장 / 출판 패키지 저장 | 결과가 있고, plan이 있고, draft가 없을 것 |

마지막 줄이 중요하다. 결과에 draft가 남아 있다는 것은 그 뒤의 편집이 결과를
낡게 만들었다는 뜻이므로 내보내면 안 된다.

계산 중에는 원본 미리보기와 결과 그림 미리보기를 모두 쉰다. 부분적인 워커 결과는
절대 렌더링하지 않는다.

## Normal A reviewed publication

After the resolved A result is published, prepare and review its separate
result/evidence references. Approve the current pair, then submit a native
fit/residual, potential position/height, or ROI area/FWHM selection with explicit
region, record/component IDs and page dimensions. Review the prepared PNG and
exact CSV before approving a fresh destination and saving the package.
The saved PDF/600 DPI PNG/CSV bytes are the prepared bytes, not a new fit or
render. Figure edits retire final approval; destination edits retain the
prepared bytes but require new approval. Optional full-report and sensitivity
actions remain separate. Independent CPA is not adopted by this normal-A path.

Both supported Panel entries use `pn.config.nthreads = None`: zero enables an
automatically sized Panel callback executor rather than disabling it. Keeping
callbacks on the document thread preserves workflow-owned review authority;
the workflow's own numerical worker remains separate.

## 선택 경로 · potential-response

staged NIR 분석과 분리된 경로이며 원 native counts를 쓴다. 관측 profile은
보정되지 않고 2176 정체성은 후보 확인으로 확정되지 않는다. 콘솔에서 맨 마지막에
놓았고, 워커 수명만 공유할 뿐 기록·검토·결과·내보내기를 staged 경로와 섞지
않는다.

**폼 제출은 설정 경계다.** 그리고 **작업 중 제출은 설정을 바꾸지 않는다.**
실행 중인 피팅은 분석자가 지금 바꾼 값이 아니라 그 이전 값으로 시작되었으므로,
그대로 두면 화면과 맞지 않는 결과가 남는다. 그래서 작업 중 제출은 그 generation을
폐기하고 증거를 지운 뒤 재제출을 요구한다. 폐기 이후에는 검토·실행·검증·저장이
모두 잠긴다.

**승인은 워크플로가 현재 검토본에 묶어 보관한다.** 폼에는 승인 체크박스가 없다.
원자료 검토가 먼저이고, 역할·설정을 검토본에 적용한 뒤에야 승인 버튼이 열리며,
승인은 현재 source·review·설정·메타데이터 정체성에 묶인다. 관련 입력이 바뀌면
승인이 지워지고, 동일한 재적용은 승인을 유지한다. 실행은 승인이 유효할 때만
`run_approved_potential_response`를 지난다.

**Stage 2 result review is explicit and no-refit.** After an approved result is
published, the result-review control prepares the current `result_ref` and
`evidence_ref` through `SessionWorkflow.prepare_potential_result_review`.
Preparation runs in the existing worker path and is visible only after the
normal `SessionWorkflow.poll()` publication boundary. It does not run
discovery, parse a new source, solve again, or start bootstrap validation.
The separate approval control runs on the workflow owner thread and delegates
to `SessionWorkflow.approve_potential_result_review`. The pane displays the
two current SHA-256 references independently and the workflow-owned
`potential_result_review` receipt. Busy or form-blocked state, a missing
published result, or missing current pre-run approval disables both controls.
Core checks source currentness on preparation and approval and retires stale
evidence. Rendering the pane is not a fresh source-currentness attestation.

This Stage 2 receipt acknowledges the published result/evidence snapshot only.
It is not approval for final figures, a report destination, or a publication
package; those require the separate final approval described below.

**선택 그림 snapshot 준비도 별도 no-refit 단계다.** `figure_type_select`에서
`native_fit_residual`, `counterfactual_shapley`, `area_widths`,
`voltage_trajectories`, or the stored `component_metrics` view can be selected.
For single-record views use
`figure_group_select` → `figure_model_select` → `figure_record_select` 순서로
published stored result의 ID를 명시한다. 이 선택기는 첫 행을 자동 선택하지 않으며,
producer 순서와 `record_id`를 유지하므로 같은 전위의 다른 기록도 합치지 않는다.
그림 종류·group·model·record를 모두 고른 뒤 `figure_width_input`과
`figure_height_input`에 양의 mm 값을 직접 입력한다. 폭은 `figure_width_preset`의
85 mm/180 mm를 사용할 수 있지만 높이는 임의 기본값이 없다. Trajectories require
explicit ordered record IDs and a component role/candidate; the area/width view
also requires a component. `figure_dpi_input`은
600으로 고정되어 읽기 전용이고 PDF·PNG는 항상 생성되며 `figure_svg_checkbox`로
SVG companion만 추가할 수 있다.

`prepare_figure_button`은 현재 live Stage 2 receipt, current pre-run approval,
유효한 submitted source/review/settings, idle workflow가 모두 있을 때만 열린다.
클릭할 때 위 위젯 값의 immutable selection/spec snapshot을 먼저 만들고
`SessionWorkflow.start` → `prepare_potential_figure` → `poll` 경계로 전달한다.
private worker 결과는 pane에 붙지 않으며, 성공한 뒤에만 `prepared_figure_pane`가
published PNG bytes와 그 실제 `selection`, fixed-page `spec`, result/evidence
reference SHA-256, asset SHA-256, `prepared_sha256`를 표시한다. 새 draft를
편집하거나 준비가 실패해도 이전의 유효한 preview는 당시의 metadata와 함께
그대로 남고, 현재성 오류로 근거가 retire될 때만 제거된다. 현재 unsent width/height
또는 path로 이전 bytes를 다시 표시하지 않는다. 이 preview와 preparation은
최종 figure/package 승인도 destination 저장도 아니며, ordinary potential-response
report export는 별도의 동작으로 선택한 prepared snapshot을 저장하지 않는다.
이미 게시된 ordinary result 그림은 published result identity에 캐시되므로
이 no-refit preparation의 busy/poll/path/draft redraw가 ordinary figure builder를
다시 호출하지 않는다. 같은 result가 busy이면 builder 없이 계산 중 placeholder를
표시하고, poll 뒤 idle이 되면 저장한 ordinary figure HTML을 builder 없이 복원한다.
새 result identity만 ordinary result 그림을 무효화한다.

**Final reviewed save.** Download the exact prepared CSV, enter a fresh
destination outside protected A/C input and ancillary locations, then approve
the current figure/data/destination. The final save action consumes that live
workflow-owned receipt and atomically publishes a new PDF/600 DPI PNG/CSV
package, optional SVG and a hash-bound manifest. It cannot overwrite, refit or
rerender. Geometry/selection edits retire final approval; a destination edit
requires reapproval without discarding the prepared bytes. Full diagnostics
and optional bootstrap remain under their separate collapsed actions.

**Stored C audit presentation.** The model table and collapsed details display
the published `workflow.potential_result.to_payload()` without recalculation.
Scores retain native record order, declared window, model/profile/background,
sample and parameter counts, and the producer's information-criterion scope.
Final noise state and measured optimizer status/counts remain separate.
`declared_max_nfev` and `declared_noise_max_iterations` explicitly identify
settings-level limits, not measured per-model work. Missing evidence remains
unavailable/not recorded, never zero or inferred convergence.

`starts`, `continuations`, `final_start_solutions` and `noise.history` retain
their separate producer ordering. Attempt rows show the recorded `start`,
`optimizer_message`, `nfev`, `noise_iteration`, `noise_rho`, `noise_sigma` and
`final_noise_pass`; raw details preserve the remaining producer evidence.
A noise iteration is not a solve count, and `final_consistency_check_*` entries
are checks, not independent starts. The pane neither ranks across noise states
nor recomputes objectives, RSS, likelihood, criteria or residual diagnostics.
Raw residual, whitened residual and native-index context remain distinct;
absent lag/pair diagnostics remain unavailable. This is stored C presentation,
not completion of A retained-start audit or all W3 requirements.

**역할은 안내형 행으로 들어간다.** 후보 ID·중심·bounds·검토자를 행마다 입력하고,
탐색이 찾지 못한 밴드는 `origin=manual` + 고유 `manual candidate_id` + bounds +
rationale로 지정한다. 모든 행은 무손실 폼 어댑터를 지나 핵심 `BandRole` /
`PotentialResponseSettings` 검증기로 간다. 이 표면은 수치 규칙을 복제하지 않고
이웃 후보를 대신 배정하지 않는다.

**부트스트랩 모델은 교집합으로 제시한다.** 한 group에만 적합된 모델은 전체
집합에 대해 부트스트랩할 수 없으므로, 모든 group에 적합된 모델만 고른 뒤 설정에
선언된 모델로 다시 좁힌다. 양의 정수 replicate 수와 그 목록 안의 모델이 있어야
검증 버튼이 열린다.

| 동작 | 활성화 조건 |
| --- | --- |
| C · 원자료 불러오기 | 폼을 제출했고 source가 있을 것 |
| 선택한 실험 적용 | 원자료를 불러왔고 실험을 골랐을 것 |
| C · 원자료·후보 검토 | source와 선택 실험이 있을 것. 피팅하지 않는다 |
| 역할·설정 적용 / 설정 JSON 적용 | 검토본이 있을 것 |
| 현재 source·review·역할/설정 승인 | 검토본과 적용된 설정이 있을 것 |
| 승인된 설정으로 실행 | 위 조건에 더해 현재 승인이 유효할 것 |
| Prepare result review reference (no refit) | A current pre-run approval and stored result must be published; busy or form-blocked state disables it |
| Approve result review | The current result/evidence reference pair must be published in addition to the preparation conditions |
| 선택 그림 snapshot 준비 (no refit) | 위 Stage 2 receipt와 pre-run approval, 명시적 figure/group/model/record ID, 양의 폭·높이가 모두 필요 |
| Final figure/data/destination approval | Current submitted preparation, data and a fresh protected-input-safe destination |
| Reviewed package save | Current workflow-owned final approval for the exact prepared bytes and destination |
| Optional bootstrap validation | 결과가 있고, 양의 replicate 수와 적합된 모델일 것 |
| report 저장 (no refit) | 결과가 있고 저장 폴더가 비어 있지 않을 것 |

모든 조건에 `workflow.busy`와 `workflow.potential_form_blocked`가 함께 걸린다.

## 디자인 계약

[`DESIGN.md`](../DESIGN.md)가 여전히 유일한 계약이고, 이 표면과
`sers_local_gui/frames.py`가 그 두 구현이다. `tests/test_design_palette.py`가
DESIGN.md 표를 파싱해 두 구현과 대조하므로, 어느 쪽이 어긋나면 테스트가 깨진다.

Panel을 쓰면서 확인된 사항 셋을 기록한다.

**애니메이션은 설정 항목이 아니다.** bootstrap/material/fast 기본 CSS에
transition과 `@keyframes`가 있다. 그래서 억제 CSS를 명시적으로 넣고, Panel이
컴포넌트를 shadow DOM에 렌더링하므로 문서 수준과 컴포넌트 수준 양쪽에 건다.
내장 디자인 중 transition이 없는 `panel.theme.Native`를 쓴다.
`prefers-reduced-motion`도 함께 존중한다.

**인라인 style에 폰트 스택을 넣으면 안 된다.** data 폰트 스택에 큰따옴표가 있어
`style="..."` 속성을 조기 종료시키고, 그 뒤 선언이 조용히 사라진다. 실제로
머리말 부제가 이 방식으로 색을 잃었다. 모든 스타일은 의미 있는 클래스를 거친다.
`tests/test_panel_app.py`가 이 실패 양식을 막는다.

**공유 미리보기의 팔레트 이탈을 고쳤다.** `sers_core/preview_views.py`가 쓰던
`#147d92`와 `#bd6b28`은 DESIGN.md 표에 없는 색이었다. 각각 `accent`와 `signal`로
바꿨고 `tests/test_design_palette.py`가 이 파일의 색을 표와 대조한다. 출판 그림은
`sers_core/plotting.py`의 Okabe–Ito 성분 색과 `publication_rc_context`에서 오므로
영향받지 않는다.

**팔레트에서 대비 부족 두 건을 발견했다.** 브라우저에서 실제 픽셀로 측정했다.

| 조합 | 측정값 | DESIGN.md 목표 | 처리 |
| --- | ---: | ---: | --- |
| `muted` on `canvas` | 4.28:1 | 4.5:1 (본문) | 상태 단어는 `ink`로 바꿨다. 이 조합은 본문 크기 글자에 쓰지 않는다 |
| `signal` on `canvas` | 1.95:1 | 3:1 (비텍스트) | 상태 점은 장식이며 `aria-hidden`이다. 상태는 옆의 단어가 전달한다. 형태가 보이도록 테두리를 줬다 |

두 건 모두 `tests/test_panel_contrast.py`에 이유와 함께 고정해 두었다. 토큰이
바뀌면 테스트가 실패하므로 예외가 조용히 굳지 않는다. **`muted` on `canvas`는
Tk 표면에도 존재하는 조합이므로 별도 검토가 필요하다.**

## 접근성

- 상태줄은 이 표면의 **유일한** polite live region이다(`aria-live="polite"`,
  `aria-atomic="true"`). 여러 영역이 경쟁하면 안내가 서로를 덮는다.
- 오류는 `role="alert"`로 알린다. 색만으로 표시하지 않고, 잘라내지 않는다.
- 색은 상태를 혼자 전달하지 않는다. 점 옆에 `READY` / `BUSY` / `FAILED` 단어가
  항상 함께 있다.
- 비활성 컨트롤은 이유를 툴팁으로 말한다. 취소는 작업 중에만 활성이고, 리셋은
  작업 중에 비활성이다.
- 모든 조작 컨트롤에 보이는 포커스 링이 있다.

## 검증

```powershell
.\.venv-panel\Scripts\python.exe -m pytest tests/test_panel_staged.py tests/test_panel_workspaces.py tests/test_panel_potential.py tests/test_panel_potential_guided.py tests/test_panel_app.py tests/test_panel_contrast.py tests/test_design_palette.py
```

모든 파일이 브라우저 없이 돈다. `test_panel_potential_guided.py`는
`reports/marimo-ux-20260917/synthetic`의 합성 C 자료로 검토→역할→승인→실행을
실제로 지난다. 셸을 실제 `SessionWorkflow`에 붙여 만들고,
서비스 중인 세션과 같은 갱신 경로로 구동한다. 대비는 토큰 값에서 계산하므로
어디서든 실행된다.
