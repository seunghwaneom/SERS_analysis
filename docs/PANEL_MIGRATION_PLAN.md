# marimo 제거와 Panel 도입 구상

이 문서는 marimo 노트북 표면을 HoloViz Panel 애플리케이션으로 교체하기 위한
설계 구상이다. 저장소 주장에는 `파일:행` 근거를 달았고, Panel 능력에 대한
주장은 2026-09-18에 1차 출처를 확인하거나 이 저장소 환경에서 직접 실행해
확인했다. 확인하지 못한 것은 그렇게 표시했다.

## 결론

**정직한 작업 범위는 "애플리케이션 마이그레이션"이 아니라 "뷰 코드 944줄 교체"다.**
marimo를 import하는 파일은 `SERS data analysis marimo.py` 하나뿐이다. 컨트롤러
`sers_core/marimo_workflow.py` 941줄은 marimo 의존이 전혀 없고, 모듈 docstring이
`sers_core/marimo_workflow.py:5`에서 그 사실을 명시한다. 이 컨트롤러를 시험하는
테스트 4개 파일 55개 테스트도 marimo를 import하지 않는다. 즉 비싼 절반은 이미
만들어져 있고 이미 검증되어 있다.

**그러나 Panel로 바꾸는 것만으로는 상호작용이 생기지 않는다.** 지금 화면이 죽어
보이는 원인은 프레임워크가 아니라 `FigureCanvasAgg → print_png → mo.image`
경로(`sers_core/marimo_views.py:29-32`)와 1초 폴링이다. 상호작용을 얻으려면
플로팅 경로를 HoloViews/Bokeh로 새로 쓰는 별도 작업이 필요하고, 거기서 "같은
데이터에 두 개의 그림 소스"라는 재현성 위험이 생긴다. **상호작용을 범위에서
빼면 이 전환이 버는 것은 상태 표시줄 정도다.**

**어느 쪽을 택하든 Phase 0(이름 변경)은 지금 해야 한다.** 아래 §3에서 보듯 이
오명은 이미 해시되는 과학 프로버넌스로 새고 있다.

## 확인된 사실 — Python 3.11은 문제가 아니다

이 저장소의 이전 조사 문서 [`FRONTEND_TECH_SURVEY.md`](FRONTEND_TECH_SURVEY.md)는
"Panel로 갈 것인가는 3.12로 올릴 것인가와 같은 질문"이라고 적었다. **그 판단은
틀렸다.** Panel `main` 브랜치(미출시)와 현행 릴리스를 혼동한 것이다.

이 컨테이너의 Python 3.11.15에서 직접 해석한 결과는 다음과 같다.

| 패키지 | 해석된 버전 | requires_python |
| --- | --- | --- |
| panel | 1.9.4 | >=3.10 |
| bokeh | 3.9.2 | >=3.10 |
| holoviews | 1.23.2 | >=3.10 |
| param | 2.4.2 | >=3.10 |
| panel-material-ui | 0.14.2 | >=3.10 |
| pandas | 3.0.6 | >=3.11 |

Panel 1.9.4가 `bokeh >=3.7.0,<3.10.0`을 핀하므로 3.12를 요구하는 bokeh 3.10.0은
애초에 해석 대상이 아니다. 3.12 요구는 Panel의 다음 메이저(미출시)에서 시작된다.
**현행 최신 Panel이 곧 3.11을 지원하는 마지막 버전이므로, 3.11에 머물러도 잃는
기능이 없다.** 여섯 패키지 모두 BSD-3-Clause다.

새로 들어오는 의존성은 주의할 값이 있다. `panel-material-ui`는 Panel 1.9에서
선택이 아니라 필수이고, `pandas 3.0.6`은 이 프로젝트가 현재 선언하지 않는
패키지다.

## 확인된 사실 — 선 스펙트럼 구간 드래그는 실제로 된다

전환의 주된 이득이 여기 걸려 있었다. HoloViews는 산점도가 아니라 `hv.Curve`에
대해 바로 이 동작을 하는 레퍼런스 노트북을 제공한다.

```python
curve = hv.Curve((wavenumbers, intensities)).opts(tools=['xbox_select'])
stream = hv.streams.BoundsX(source=curve)
stream.add_subscriber(lambda boundsx: ...)   # boundsx == (x_min, x_max)
```

`BoundsXCallback`의 docstring은 "Returns the bounds of a xbox_select tool"이며
Bokeh의 `selectiongeometry`에서 발화하고, `skip_events`가 중간 이벤트를 걸러
마우스를 뗄 때 한 번만 온다. 주의할 점 두 가지가 실행으로 확인되었다. 첫째,
**도구를 명시적으로 붙여야 한다.** 스트림을 연결하는 것만으로는 선택 도구가
생기지 않는다. 둘째, `RangeX`는 다른 제스처다. pan/zoom의 `rangesupdate`에서
발화하므로 드래그 선택에는 맞지 않는다.

Plotly 경로는 `selected_data`/`relayout_data`가 watchable 파라미터로 존재하지만
선 트레이스에서의 payload 형태를 Panel 문서가 규정하지 않아 **미확인**이다.

## 확인된 사실 — DESIGN.md의 두 조항이 Panel과 충돌한다

`DESIGN.md`는 Tk 전용 계약이고 그 22개 토큰은 `sers_local_gui/frames.py:17-40`과
정확히 일치한다. Panel로 확장할 때 두 조항이 그냥 넘어가지 않는다.

**"no animation"은 설정 항목이 아니다.** bootstrap/material/fast 기본 CSS에
transition과 `@keyframes`가 있고, `Progress(active=True)`와 `LoadingSpinner`는
정의상 움직인다. 패키지 전체에서 `prefers-reduced-motion` 검색 결과는 1건뿐이다.
컴포넌트가 shadow DOM으로 렌더링되므로 억제 CSS를 전역과 컴포넌트 양쪽에 걸어야
한다. 내장 디자인 중 transition이 없는 것은 `panel.theme.Native` 하나다.

**WCAG 2.2 AA 목표는 Bokeh 캔버스에서 성립하지 않는다.** 셸에 실린
`bokeh.min.js`를 훑으면 `createElement("canvas")`가 9회, `aria-label`이 1회,
`role="img"`이 0회다. 그리고 **Panel 문서에는 접근성 가이드 자체가 없다.**
이 프로젝트가 감당 가능한 이유는 따로 있다. 모든 과학적 판단이 이미 텍스트로도
제공된다 — `sers_core/explorer_redesign.py:994`의
`build_staged_assessment_table_html`이 적격성·AICc·BIC·거부 사유를 HTML 표로
렌더링하고, `sers_core/rejection_catalog.py:5-7`이 "같은 라벨·설명·권고 행동을
어디서나" 보장하기 위해 존재한다. **따라서 규칙은 "캔버스는 보조 근거이며 어떤
결정도 캔버스를 읽어야만 내릴 수 있어서는 안 된다"가 되어야 한다.**

토큰 이식도 부분적이다. `--design-*` 변수는 여덟 개(primary/secondary/
background/surface + text)뿐이라 이 프로젝트의 `border`·`signal`·`danger`·
`accent_soft`를 덮지 못한다. 커스텀 `Design` 서브클래싱은 공개 API지만 how-to
문서가 없어 소스를 보고 작업해야 한다.

## 해소된 항목 — 과학 해시 안의 표면 이름 (2026-09-18 정리 완료)

이것이 이번 조사에서 가장 중요한 발견이었고, **지금은 정리되었다.** 두 문자열이
`AnalysisPlanDraft`를 거쳐 `analysis_plan_content_sha256`
(`sers_core/config.py:476-486`)에 해시되고 있었다.

| 위치 | 이전 값 | 현재 값 |
| --- | --- | --- |
| `sers_core/session_workflow.py` | provenance 키 `"marimo_candidate_window"` | `"candidate_window"` |
| `sers_core/session_workflow.py` | `override_reason="Marimo analyst explicitly selected …"` | `"Analyst explicitly selected …"` |
| `sers_panel/refit_audit.py` | 감사 스키마 `"sers-marimo-iterative-refit-audit/v1"` | `"sers-iterative-refit-audit/v1"` |

### 해시 불연속 기록

**2026-09-18 이후의 신규 실행은 동일 자료에 대해서도 이전과 다른 plan
`content_sha256`을 만든다.** 실측으로 확인했다. 같은 profile과 같은 scope로
키 이름만 바꾼 draft의 digest는 다음과 같다.

```
marimo_candidate_window : edfd0033f571680a34dac514f43b3ab69c7f6c96e8c01e4cf7f50f2ba4a8c206
candidate_window        : 5401ef4ad1672beb02a066e082230b60c457a462f18d282fdffb5f3565f8d75b
```

따라서 **이 날짜를 사이에 둔 두 산출물의 plan 해시를 바이트 비교하면 다르다.**
자료나 분석이 달라져서가 아니라 provenance 키의 철자가 달라졌기 때문이다. 이
사실을 모르고 비교하면 재현 실패로 오독할 수 있다.

**보관된 산출물은 영향받지 않는다.** 로더는 저장된 `content_sha256`을 다시
계산하지 않고 그대로 싣고(`sers_core/scenarios.py`), 파이프라인은 기대 키의
존재만 확인하며 추가 키를 거부하지 않는다(`sers_core/pipeline.py:215-224`).
`tests/test_provenance_key_rename.py`가 이 두 가지를 모두 고정한다. 옛 키를 가진
plan이 그대로 불러와지는 것, 저장된 digest가 재계산되지 않는 것, 그리고 신규
실행의 digest가 실제로 달라진다는 것까지 함께 검사한다.

감사 스키마는 어떤 해시에도 들어가지 않으므로 이름만 바뀌었다. 버전은 v1 그대로
두었다. 기록의 구조가 바뀐 것이 아니라 식별자 안의 표면 이름만 사라졌기
때문이다. 2026-09-18 이전에 저장된 감사 파일은 옛 이름을 달고 있으며 내용 구조는
동일하다.

## 이름 변경 방안

`sers_core/marimo_workflow.py` → `sers_core/session_workflow.py`,
클래스 `MarimoWorkflow` → `SessionWorkflow`.

`panel_workflow.py`는 지금 고치려는 실수를 그대로 반복한다. 이 모듈은 앞으로도
Panel을 import해서는 안 되며, 프레임워크 이름을 붙이면 다음 전환 때 또 바꿔야
한다. `staged_workflow.py`도 틀리다. 이 클래스는 두 과업을 담고 그 분리가 하드
계약이다 — `_WorkerTask = Literal["staged", "potential_response"]`
(`sers_core/marimo_workflow.py:69`)이고 `_mark_worker_task`(`:182-189`)가
"One worker operation cannot mix staged and potential-response tasks."로 막는다.
`session_workflow.py`는 형제 모듈 `potential_response_workflow.py`의 명명 규칙과
맞고, 클래스 docstring이 이미 "One analyst session"(`:73`)이라고 자칭한다.

**호환 alias는 두지 않는다.** importer가 5개뿐이고 그중 비테스트는 이번에
삭제되는 노트북 하나다. `pyproject.toml`도 `setup.py`도 없어 패키지가 배포되지
않으므로 외부에서 import할 주체가 없고, 126개 모듈 어디에도 deprecation shim
전례가 없다. `git mv`를 써서 `git log --follow`가 이력을 따라가게 한다.

`sers_core/marimo_views.py`는 **삭제하지 않는다.** marimo 의존이 없는 46줄짜리
공유 PNG 어댑터이므로 `sers_core/preview_views.py`로 옮기고, `pn.pane.Matplotlib`이
살아 있는 `Figure`를 요구하므로 figure 반환 함수와 bytes 반환 함수로 쪼갠다.
기존 bytes API의 시그니처를 그대로 두면 리팩터가 동작 보존임을 증명하기 쉽다.

옮기는 김에 팔레트 이탈도 고친다. `:18`과 `:27`의 `#147d92`, `:25`의 `#bd6b28`은
DESIGN.md에 없는 색이다. `accent` `#087F78`과 `signal` `#E4A13A`로 바꾼다. 이는
미리보기 전용 그림이라 안전하다. 출판 그림은 `sers_core/plotting.py:59`의
Okabe–Ito `COMPONENT_COLORS`와 `sers_core/visuals.py`의 `publication_rc_context`에서
오며 둘 다 건드리지 않는다.

`MATPLOTLIB_LOCK`(`sers_core/plotting.py:57`)은 "native canvases, notebook
rendering, and the Agg worker"가 공유하는 단일 락이고 `marimo_views.py:15,38`에서
잡는다. **Panel 쪽의 모든 그림 생성도 반드시 이 경로를 통과해야 한다.**

## 단계

| 단계 | 내용 | 완료 판정 |
| --- | --- | --- |
| **0** | 이름 변경만. Panel 없음. `git mv` 3건, importer 5곳, monkeypatch 문자열 2곳, 테스트 함수명 7개, `pyrightconfig.json`, `.serena/project.yml:66`. `preview_views` 분리와 재색칠 포함 | 148개 스위트 통과, marimo 노트북은 여전히 discover→assess 동작 |
| **0b** | 프로버넌스 문자열 결정. 별도 커밋 | 해시 불연속을 문서에 기록 |
| **1** | Panel 골격: 테마, 폴링 루프, 상태·취소·리셋 스트립. 분석 배선 없음 | 127.0.0.1에서 서비스, 빈 워크플로에서 취소·리셋 동작 |
| **2** | staged NIR 경로 전체 | `docs/MARIMO.md`가 기록한 코호트로 discover→export 완주, 매니페스트 일치 |
| **3** | potential-response 경로. 폼 의미가 가장 위험하므로 마지막 | 기존 16개 테스트 유지 |
| **4** | 컷오버. marimo 4개 파일 삭제, AST 테스트 2개 같은 커밋에서 교체 | `git grep -il marimo`이 의도적 이력 주석 외에 결과 없음 |

marimo와 Panel은 1~3단계 동안만 공존하고 4단계에서 한 번에 지운다. 공존이 가능한
이유는 두 표면이 `sers_core` 말고는 아무것도 공유하지 않고 marimo가 자체 venv를
쓰기 때문이다(`SERS marimo.cmd:4`). 공존이 필요한 이유는 노트북에 종단 자동
테스트가 없어 두 표면의 동등성을 사람이 같은 폴더로 확인하는 수밖에 없기
때문이다. 공존이 짧아야 하는 이유는 프로버넌스 민감 프로젝트에서 "이 산출물은
어느 표면이 만들었나"라는 모호성이 바로 여기서 들어오기 때문이다.

## 가장 위험한 두 가지

**폼 제출 의미.** `mo.ui.batch(...).form()`에는 Panel 등가물이 없는데 과학적 게이트
셋이 여기 걸려 있다. Panel 위젯은 실시간이다. 순진하게 옮기면 potential-response의
밴드 승인이 "지금 체크박스가 무엇이든"이 되고, 이는
`sers_core/marimo_workflow.py:292-302`의 `block_form_submission_while_busy`가 막는
바로 그 실패다. 1단계에서 `SubmitForm` 헬퍼를 하나 만들어 세 폼이 모두 쓰고,
"액션 핸들러는 `form.value`를 읽지 `widget.value`를 읽지 않는다"를 코드 규칙으로
둔다. 이것은 선택이 아니다.

**Tabulator는 인덱스 기반, 후보 정체성은 id 기반.** 노트북은 `candidate_id`를 숨은
열로 넘기고 선택된 행에서 되읽지만 Tabulator는 위치 인덱스를 돌려준다. 폴링 틱에
표가 재생성되면 인덱스가 다른 후보를 가리킨다. **이것은 Tk에서 방금 고친 것과
정확히 같은 종류의 버그다**(커밋 `5758290`,
[`TK_WORKFLOW_REVIEW.md`](TK_WORKFLOW_REVIEW.md) §1). 선택을 id로 변환해 보관하고
재생성 뒤 id에서 인덱스를 다시 구하는 변환기를 두고, 선택 유지 중 표를 재생성하는
전용 테스트를 붙인다. 이 교훈은 이미 한 번 값을 치렀다.

## 반대 논거 — 정직하게

**대체 없이 삭제하는 선택지가 실재하고, 저장소의 숫자가 그것을 지지한다.**
Tk 데스크톱 14,321줄에 테스트 12개 파일, marimo 1,931줄에 4개 파일이다. Tk가 7배
크고 선언된 주 표면이다. 노트북이 Tk보다 제공하는 기능은 문서상 **단 하나**다.
`docs/ITERATIVE_FIT_RECOVERY.md:126`이 정확히 적었다 — "marimo provides 반복 피팅
이력 JSON 저장. Tk retains the same audit in its recovery snapshot and plan/report
provenance; it does not have that download button." Tk에 저장 대화상자 하나를
붙이면 격차가 닫힌다. **하루 대 2~3주다.**

**노트북 편집 능력은 실제로 잃는다.** `docs/MARIMO.md`는
`marimo edit "SERS data analysis marimo.py"`로 분석자가 셀을 열어 고치는 흐름을
지원 기능으로 문서화한다. Panel에는 그런 모드가 없다. 다만 이 저장소에는
`SERS data analysis local.ipynb`, `SERS data analysis.ipynb`, 그리고 아직 배선된
ipywidgets explorer(`sers_core/gui.py:339`)가 있어 임시 경로가 이미 존재한다.

**시점도 껄끄럽다.** Tk 앱이 바로 이 브랜치에서 개선되었고
`TK_WORKFLOW_REVIEW.md`가 오늘 날짜다. 한 유지보수자가 두 UI 작업을 동시에 띄우는
것은 디자인 시스템이 구현 셋에 강제 하나로 끝나는 전형적인 경로다.

## 먼저 답해야 할 질문

1. **목표가 더 나은 표면인가, 다른 표면인가.** 후자뿐이라면 노트북을 지우고 Tk에
   감사 저장 버튼을 붙이고 멈추는 편이 낫다.
2. **전자라면 상호작용 플로팅 작업을 범위에 명시적으로 포함시키고**, "작업용 뷰는
   HoloViews/Bokeh, 출판 그림은 `sers_core/plotting.py` PNG, 앱은 둘을 혼동하게
   해서는 안 된다"를 미리 규칙으로 못박아야 한다.
3. **어느 쪽이든 Phase 0은 지금 한다.** 컨트롤러는 오늘 이미 잘못된 이름이고 그
   오명이 해시되는 프로버넌스로 샌다. 이 계획에서 하방이 없는 유일한 부분이다.
