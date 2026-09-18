# Tk 분석 워크플로우 검토

이 문서는 Tk 데스크톱 콘솔을 주 화면으로 놓고 staged 분석 워크플로우의 마찰
지점을 측정한 기록이다. 수치는 모두 이 저장소의 코드를 읽거나, Xvfb 위에서
실제 Tk 창을 띄워 위젯 지오메트리를 측정해 얻었다. 측정 환경은 Linux/Xvfb,
Python 3.12, 창 크기 1160x900이다. Windows에서는 폰트 메트릭이 달라 픽셀 값이
달라질 수 있으므로, 절대값보다 비율과 순서를 근거로 읽어야 한다.

## 왜 Tk가 기준인가

세 UI 표면의 규모는 다음과 같다.

이 절의 수치는 2026-09-18 측정 시점의 것이다. 그때 노트북 표면은 아직
존재했고, 이후 [`PANEL.md`](PANEL.md)의 브라우저 콘솔로 대체되었다. 아래 비교는
당시 상태의 기록으로 남긴다.

| 표면 | 코드 | 전용 테스트 |
| --- | ---: | ---: |
| Tk 데스크톱 (`sers_local_gui/`) | 14,321줄 | 12개 파일 |
| 노트북 표면 + 어댑터 (당시) | 1,931줄 | 4개 파일 |
| ipywidgets 레거시 (`sers_core/gui.py`) | 346줄 | 10개 파일 |

[`DESIGN.md`](../DESIGN.md)는 당시 Tk 전용 계약이었다. Tk/ttk를 9회 명시하고
노트북 표면은 한 번도 언급하지 않으며, 폰트를 "Tk specification"으로, 레이아웃을
`ttk.LabelFrame`과 Tk grid weight로 규정한다. `sers_local_gui/frames.py`의
`COLORS`는 그 22개 토큰과 정확히 1:1로 일치한다. 양쪽 어느 한쪽에만 있는 색은
없다.

당시 공유 미리보기가 쓰던 `#147d92`와 `#bd6b28`은 둘 다 팔레트에 없었다. **이후
두 색은 `accent`와 `signal`로 교정되었고**, 브라우저 콘솔이 같은 22개 토큰을
구현하며 `tests/test_design_palette.py`가 DESIGN.md 표와 두 구현을 대조한다.
따라서 Tk는 더 이상 디자인 시스템의 유일한 구현이 아니다.

## 해결한 것

### 1. 반복 작업마다 사라지던 선택

`_refresh_workflow_controls`는 후보 목록을 `delete(0, END)` 후 다시 채운다.
Include, Exclude, Group, Undo가 모두 이 함수를 호출하므로, **행동 하나마다
분석자가 고른 행 강조가 사라졌다.** 세 개를 골라 Include한 뒤 같은 세 개를
묶으려면 다시 세 번 골라야 했다.

수정은 행 번호가 아니라 candidate id로 강조를 기억한다. 목록에서 사라진 후보는
복원하지 않으므로, 병합으로 없어진 피크의 강조가 옆 피크로 옮겨가지 않는다.
`exportselection=False`가 이미 설정되어 있던 것으로 보아 선택 보존은 원래
의도였고, 재그리기에서 빠진 것으로 보인다.

포함 상태(`[IN]` 표시)와 커서 선택은 계속 별개다. 기존 테스트
`test_tk_committed_candidate_has_persistent_visual_marker_not_cursor_selection`이
그 구분을 지킨다.

### 2. 첫 행으로 되돌아가던 병합 그룹 선택

같은 함수가 재그리기마다 `merged_listbox.selection_set(0)`을 호출했다. 두 번째
그룹을 선택해 두어도 다음 갱신에서 첫 그룹으로 돌아갔고, Undo는 선택된 그룹을
대상으로 하므로 **의도하지 않은 그룹을 되돌릴 위험**이 있었다. 이제 유효한 이전
선택을 유지하고, 없을 때만 기존대로 첫 행을 고른다.

### 3. 조용히 아무 일도 하지 않던 Include/Exclude

행을 고르지 않고 Include를 누르면 "0 candidate(s) included"를 표시하고 끝났다.
이제 무엇을 해야 하는지 알린다. Undo가 이미 빈 선택에 오류를 내던 것과 동작을
맞춘 것이다. `DESIGN.md`가 "Editing itself does not raise a modal"이라고 규정하므로
모달 대신 상태 표시줄을 쓴다.

### 4. 제어 칼럼을 독점하던 보조 작업

측정값이 문제를 그대로 보여준다. 1160x900 창에서 제어 칼럼은 **376px 뷰포트**를
가지는데, 내용은 **1083px**를 요구했다. 즉 제어 칼럼의 35%만 한 번에 보였다.

내용의 구성은 다음과 같았다.

| 카드 | 높이 | 비중 |
| --- | ---: | ---: |
| `RAW SPOT COMBINATION` | 618px | 57% |
| 후보·결정 영역 | 313px | 29% |
| `ANALYSIS SETUP` | 140px | 13% |

**보조 작업인 raw spot combination 하나가 제어 칼럼의 57%를 항상 차지했다.** 그
안의 spot 목록은 5행인데, 피크 큐레이션의 핵심인 후보 목록은 3행(병합 그룹이
있으면 2행)이었다. 이것이 후보 목록이 좁은 진짜 원인이며, 목록 높이를 키우는
수정은 이미 3배 넘친 칼럼을 더 넘치게 했을 것이다.

이 카드는 이제 접힌 상태로 시작하고 버튼으로 연다. 앱에 이미 있는 관용구
(`analysis_visualization.py`의 Details 토글, `app.py`의 CC numerical policy 토글)를
그대로 따랐다. 컨트롤과 핸들러는 하나도 제거하지 않았다.

| | 이전 | 이후 |
| --- | ---: | ---: |
| 제어 칼럼 내용 높이 | 1083px | 556px |
| 뷰포트 | 376px | 376px |
| 넘치는 양 | 707px | 180px |

커밋된 조합은 분석 입력이므로 상태 줄은 접기 대상에서 제외해 카드에 남겼다.
`DESIGN.md`의 "evidence in place" 원칙에 맞추기 위한 것이고, 위 556px에 그 21px가
포함되어 있다.

## 남은 것 — 판단이 필요한 항목

### A. 영역 확정 후에는 후보를 되돌릴 수 없다 (가장 큰 마찰)

`AnalysisController._require_candidate_selection_editable`은 draft lifecycle이
`discovered`가 아니면 후보 선택 변경을 거부하고, 되돌리는 유일한 경로는
`restart_discovery()`다. 그런데 이 함수는 `_reset_draft()`를 호출해 lifecycle을
`needs_discovery`로 되돌린다. **후보, 영역, 평가, 결정이 전부 사라진다.**

lifecycle은 `needs_baseline_review → needs_discovery → discovered →
regions_selected → assessed → awaiting_decisions` 순이다. 분석자가 모델 평가
결과를 보고 "피크 하나를 더 넣어야겠다"고 판단하는 시점은 `assessed` 이후이고,
그 판단은 피크 피팅에서 정상적인 과학적 루프다. 지금은 그 대가가 평가 전체의
폐기다.

이 잠금은 프로버넌스 보호 장치이므로 그냥 푸는 것은 옳지 않다. 결정이 필요한
선택지는 다음과 같다.

1. **그대로 둔다.** 대신 확정 버튼에 "확정하면 후보는 잠깁니다"를 미리 알려
   분석자가 되돌릴 수 없는 지점을 알고 넘어가게 한다. 가장 싸고 안전하다.
2. **재시작을 싸게 만든다.** 확정 시점의 analysis plan을 자동 저장해 두고,
   재시작 후 한 번에 복원한다. 저장소에 이미 plan 저장·불러오기
   (`--write-analysis-plan`, `Load plan…`)가 있으므로 새 계약이 필요 없다.
3. **부분 무효화를 도입한다.** 후보를 바꾸면 영향받는 영역의 평가만 버린다.
   가장 좋은 경험이지만 무효화 규칙을 새로 정의해야 하고 프로버넌스 위험이
   가장 크다.

CC 비교 화면에는 이미 `Edit peaks` / `Return to CC setup`로 되돌아가는 길이 있다
(`docs/CC_WORKFLOW_UI.md`). staged 경로에만 그 길이 없다.

권고는 1번을 먼저 하고, 2번을 다음 단계로 두는 것이다. 3번은 무효화 규칙에 대한
합의 없이는 착수하지 않는 편이 좋다.

### B. 후보 목록 높이

접기 이후 제어 칼럼에 여유가 생겼으므로 후보 목록을 3행에서 늘릴 수 있다.
다만 아직 180px가 넘치므로, 늘리기 전에 1040x900에서 푸터가 밀리지 않는지
확인해야 한다. 이번에는 손대지 않았다.

## 확인한 사실 — 코드 해시는 UI와 무관하다

출판 익스포터의 코드 해시는 명시적으로 열거된 엔진 모듈만 대상으로 한다.

- `sers_core/general_sers_support.py`의 `_source_identities()` — `io`,
  `preprocess`, `candidate_discovery`, `config`, `pipeline`, `fitters`, `models`,
  `nir_publication_recovery` 계열 4개, 그리고 자기 자신.
- `sers_core/potential_response.py`의 `code_files` — `potential_response.py`,
  `potential_response_types.py`, `spectral_projection.py`, `models.py`,
  `cc_mechanism.py`, `potential_response_observables.py`,
  `potential_response_inputs.py`.

`sers_local_gui/`도 문서도 어느 목록에도 없다. **UI 계층 변경은 해시를 움직이지
않는다.** 반대로 저 19개 파일은 UI 편의를 위해서라도 수정하면 안 된다. 이번
변경은 전부 `sers_local_gui/`와 `tests/`에만 있다.

## 테스트 환경 메모

Linux/Xvfb에서 사전에 존재하던 실패 두 건을 확인했다. 이번 변경과 무관하며
수정하지 않았다.

- `tests/test_tk_quality_ui.py::test_real_tk_source_qc_exposes_the_whole_skip_reason_horizontally`
  — 가로 스크롤바가 매핑되지 않아 실패한다. Bahnschrift/Cascadia Mono가 Linux에서
  대체 폰트로 떨어져 텍스트가 가로로 넘치지 않기 때문으로 보인다.
  `DESIGN.md`의 Accepted Debt "Platform font metrics vary"가 테스트로 드러난
  형태다. Windows에서는 통과할 것으로 예상하나 확인하지 않았다.
- `tests/test_publication_review.py` — Linux/Xvfb에서 세그폴트로 죽는다.
- `tests/test_nir_benchmark_driver_evidence.py` — 존재하지 않는
  `nir_benchmark_evidence` 모듈을 import해 수집 단계에서 실패한다. 최초 커밋부터
  그러하다.
