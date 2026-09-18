[KST 2026-09-18 14:20]

# 코어는 지키고 프론트엔드만 단계적으로 교체하라

이 문서의 모든 버전·릴리스 날짜·라이선스 사실은 **2026-09-17(UTC)** 시점에 PyPI JSON API, npm 레지스트리 JSON, GitHub API, 그리고 code.claude.com 공식 문서에서 직접 읽은 값이다. 조사 환경에서 다수의 벤더 문서 사이트(panel.holoviz.org, docs.marimo.io, plotly.com, tauri.app, ui.shadcn.com, react.dev, help.figma.com, dash.plotly.com, readthedocs.io 등)가 프록시에 의해 차단되었으므로, 그 경우 동일 문서의 GitHub 원본 파일이나 검색 결과 요약을 사용했고 본문에 그 사실을 명시했다.

> **현재 상태(2026-09-18).** 이 문서가 검토 대상으로 삼은 marimo 노트북 표면은
> 이후 [`PANEL.md`](PANEL.md)의 브라우저 콘솔로 대체되어 저장소에 더 이상
> 존재하지 않는다. 아래 본문은 그 결정을 내리던 시점의 기록이므로 marimo를
> 현행 표면처럼 읽지 말 것. 결정의 근거와 경과는
> [`PANEL_MIGRATION_PLAN.md`](PANEL_MIGRATION_PLAN.md)에 있다.

**표기 규칙** — (사실) 1차 출처에서 직접 확인. (추론) 확인된 사실로부터 도출한 판단. (가정) 검증하지 않은 전제. (미확인) 조사에서 확인에 실패했거나 2차 출처(검색 스니펫)뿐인 항목. 표 안에서는 `※` 뒤에 반론·검증 위험을 적었다. 라이선스 표기는 원문 그대로 보존한다(BSD-3-Clause, MIT, GPL-2.0, GPL-3.0, LGPL-3.0, Apache-2.0, PolyForm-Noncommercial-1.0.0, CeCILL-B, CC BY 4.0, CC-BY-NC-SA-4.0).

---

## 결론

**첫째, 과학 코어(`sers_core/`, 130여 모듈, 83,000줄)를 건드리지 않고 지금 당장 해결 가능한 통증이 세 가지 있다.** marimo의 정적 PNG(`FigureCanvasAgg → print_png → mo.image`), 1초 `mo.ui.refresh` 폴링, 그리고 취소 가능한 워커 스레드의 진행률 표시다. 세 가지 모두 marimo 자체 API로 해결된다. `mo.mpl.interactive(fig)`는 "pan, zoom, and see plot coordinates on mouse hover"를 **기존 matplotlib Figure 객체 그대로** 제공하고([_mpl.py](https://github.com/marimo-team/marimo/blob/main/marimo/_plugins/stateless/mpl/_mpl.py)), `mo.ui.plotly`의 `ranges`는 "The selection of the plot; this may be an interval along the name of an axis"로 파수 구간 드래그를 그대로 돌려주며([plotly.py](https://github.com/marimo-team/marimo/blob/main/marimo/_plugins/ui/_impl/plotly.py)), `mo.Thread`는 셀이 무효화되면 `should_exit`가 True가 되어 "it is the developer's responsibility to clean up their thread"라는 협조적 취소 모델을 제공한다([threads.py](https://github.com/marimo-team/marimo/blob/main/marimo/_runtime/threads.py), [faq.md](https://github.com/marimo-team/marimo/blob/main/docs/faq.md)). 저장소가 핀한 marimo 0.24.0에서 현행 0.24.2(2026-09-11, Apache-2.0)까지의 변경은 export·파일 패널·데이터 소스 기능이지 런타임 변경이 아니다([marimo PyPI](https://pypi.org/project/marimo/), [releases](https://github.com/marimo-team/marimo/releases)). **즉 이 프로젝트의 가장 큰 프론트엔드 불만은 프레임워크 교체 없이 2주 안에 제거할 수 있다.**

**둘째, 새 분석 프론트엔드가 필요하다면 1순위는 Shiny for Python 1.8.0(MIT), 2순위는 HoloViz Panel 1.9.4(BSD-3)다.** Shiny는 조사한 아홉 개 웹 프레임워크 중 **유일하게 기존 matplotlib Figure 자체가 구간 선택기가 되는** 프레임워크다 — `ui.output_plot(id, brush=True)`가 `input.<id>_brush()`를 통해 데이터 좌표의 `xmin/xmax/ymin/ymax`를 돌려준다([plot-matplotlib 문서](https://github.com/posit-dev/py-shiny-site/blob/main/components/outputs/plot-matplotlib/index.qmd)). 여기에 `ExtendedTask.cancel()`([_extended_task.py](https://github.com/posit-dev/py-shiny/blob/main/shiny/reactive/_extended_task.py)), `_brand.yml`에서 색·폰트를 읽는 `ui.Theme.from_brand()`, 1.8.0에서 추가된 브라우저 없는 `shiny.testserver.test_server()`가 붙는다([CHANGELOG.md](https://github.com/posit-dev/py-shiny/blob/main/CHANGELOG.md)). Panel은 상호작용 표면이 더 넓은 대신(HoloViews `BoundsX`/`RangeX`/`SelectionXY`, Plotly pane의 `selected_data`/`relayout_data`/`viewport`) 하드 취소가 없고 Python 3.12로 이동 중이다.

**셋째, 코드 해시/프로버넌스 계약은 걸림돌이 아니다 — 확인 결과 UI 작업과 무관하다.** 초안에서 이 항목을 최우선 미확인 위험으로 지목했으나 2026-09-18에 저장소 코드를 직접 읽어 해소했다(사실). 해시 대상은 `sers_core/general_sers_support.py`의 `_source_identities()`가 열거한 12개 모듈과 `sers_core/potential_response.py`의 `code_files`가 열거한 7개 모듈뿐이며, `sers_local_gui/`·노트북·문서는 어느 목록에도 없다. **UI 계층은 마음대로 바꿔도 출판 익스포터가 거부하지 않는다.** 대신 진짜 구속은 다른 곳에 있다 — 저 19개 엔진 파일 중 하나라도 UI 편의를 위해 수정하는 순간(진행률 콜백 주입 같은 사소한 변경 포함) 해시가 움직인다. **새 UI는 코어를 호출만 하고 고치지 않는다**가 실질적 설계 제약이다(R4).

**넷째, Claude Code 에이전트 자산에서 가장 가치 있는 것은 남이 만든 스킬이 아니라 직접 만드는 스킬이다.** DESIGN.md는 이미 22개 색 토큰, 3단 폰트 스택, 4px 스페이싱, "no animation, deterministic redraw only", WCAG 2.2 AA 목표를 규정한 기계 가독 사양이다. 공식 문서는 "Put it in a skill if it's reference material Claude needs sometimes (API docs, style guides)"라고 명시하고, 동시에 "An instruction like 'never edit `.env`' in CLAUDE.md or a skill is a request, not a guarantee. A `PreToolUse` hook that blocks the edit is enforcement"라고 못박는다([Features overview](https://code.claude.com/docs/en/features-overview)). 따라서 `.claude/skills/sers-design-system/` + 팔레트 검증 스크립트 + `PostToolUse` 훅 조합이 어떤 서드파티 디자인 스킬보다 이 저장소에 잘 맞는다.

**다섯째, 서드파티 스킬·플러그인·MCP는 공급망 위험이 실재한다.** Anthropic 공식 문서가 "Plugins and marketplaces are highly trusted components that can execute arbitrary code on your machine with your user privileges"라고 경고하고([Discover plugins](https://code.claude.com/docs/en/discover-plugins)), "Anthropic ... does not security-audit or manage any MCP server"라고 밝힌다([security docs](https://code.claude.com/docs/en/security)). 2026년 보고된 대규모 악성 스킬 캠페인 수치들(Snyk "ToxicSkills" 36%, Koi Security 2,857개 중 341개 악성)은 **검색 스니펫으로만 확보되었고 원문 페이지는 차단되어 검증하지 못했다(미확인)** — 인용 전 재확인이 필요하다.

**여섯째, 분광 오픈소스에서 실제로 가져올 것은 많지 않고 명확하다.** lmfit(BSD-3), WrightTools의 `_solis.py` Andor `.asc` 파서(MIT), jcamp(MIT), 필요시 ramanchada2(MIT)·chemotools(MIT)뿐이다. 가장 잘 만든 상호작용 참고 구현(orange-spectroscopy의 `MovableVline`+`PreviewRunner`, HyperSpy의 `SpanROI`, Fityk의 모달 마우스 도구)은 모두 GPL이므로 **설계만 차용하고 코드는 복사하지 않는다.** 이미 핀되어 있는 `pybaselines==1.2.1`은 PyPI 현행 최신판이며(2025-08-10), 1.2.0에서 베이스라인 피팅이 thread-safe가 되었으므로 워커 스레드 기반 실시간 베이스라인 프리뷰의 전제 조건이 이미 충족되어 있다([CHANGELOG.rst](https://github.com/derb12/pybaselines/blob/main/CHANGELOG.rst)).

**일곱째, 분리형 React/FastAPI 프론트엔드는 지금은 보류다.** 기술적으로는 성숙했지만(React 19.3 + Vite 8 + Plotly.js 4.1.1 + FastAPI 0.141.1 + sse-starlette 3.4.11), 단독 유지보수자에게 빌드 파이프라인 두 개와 데스크톱 패키징 문제를 추가로 안기고, Python 쪽에서 이미 필요한 상호작용을 전부 얻을 수 있다.

---

## 가정

이 보고서의 권고는 다음 전제 위에 서 있다. 전제가 틀리면 순위가 바뀐다.

| # | 가정 | 틀릴 경우의 영향 |
|---|---|---|
| A1 | 사용자는 단독 유지보수자 겸 주 사용자이며, 다중 사용자/원격 공유 요구는 없다 | 요구가 생기면 FastAPI+React 또는 Panel 서버 배포가 1순위로 올라간다 |
| A2 | Windows가 주 워크스테이션이고 데이터는 Google Drive 동기화 폴더에 있다(로컬 경로로 접근) | Pyodide/WASM·브라우저 File System Access API 경로는 여전히 부적합 |
| A3 | Python 3.11/3.12 지원 매트릭스를 당분간 유지한다 | **Panel은 3.11에서 문제없음이 2026-09-18 실제 해석으로 확인되었다(1.6절 정정).** 3.12 전용으로 올리면 pyqtgraph `master`·scipy 1.18이 추가로 열린다 |
| A4 | 과학 코어(`sers_core/`)는 재작성하지 않고, 새 UI는 코어를 호출만 한다 | 코어를 손대면 코드 해시 계약과 148개 pytest 전체가 영향권에 든다 |
| A5 | 출판 익스포터의 SHA-256 코드 해시 입력 범위에 UI 계층이 **포함되지 않는다** | **해소됨(사실, 2026-09-18 저장소 확인).** 해시 대상은 명시적 엔진 모듈 목록뿐이며 UI·문서는 포함되지 않는다. 근거는 R4 참조 |
| A6 | WCAG 2.2 AA는 폐기하지 않는 목표다(DESIGN.md 명시) | 목표를 낮추면 Dear PyGui 같은 즉시모드 GPU 옵션이 열리지만 권장하지 않는다 |
| A7 | 데이터 규모는 스펙트럼 수십~수백 개 × 1,000–2,000점 수준이다 | 수백만 점으로 커지면 uPlot/pyqtgraph의 다운샘플링이 필수가 된다 |
| A8 | 랩 PC 배포 가능성이 있으므로 카피레프트 의존성은 피한다 | 배포하지 않는다면 GPL 도구(Quasar, Fityk)를 직접 써도 무방하다 |
| A9 | `npx`/`uvx`를 실행할 수 있는 인터넷 접근이 있다 | 폐쇄망이면 MCP 서버 대부분이 탈락하고 Serena/GitNexus만 남는다 |

---

## 근거와 분석

### 1. 프론트엔드 방향 — 기준선 + 3개 선택지, 이 순서로

#### 1.1 한눈에 보는 순위

| 순위 | 선택지 | 핵심 근거(사실) | 이득 | 비용 | 13개 Tk 테스트 | `sers_core` 계약 |
|---|---|---|---|---|---|---|
| **0 (즉시)** | **증분 강화**: marimo 0.24.2 + `mo.mpl.interactive` + `mo.ui.plotly` + `mo.Thread`; Tk에 `SpanSelector` 추가; (선택) ttkbootstrap 2.2.3 | marimo API 전부 현행 문서 확인; `SpanSelector`는 matplotlib 본체 위젯([widgets.py](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/widgets.py)) | 통증 3종 즉시 제거, 새 의존성 0~1개 | 며칠~2주 | **전부 유지** | 호출부만 추가 |
| **1** | **Shiny for Python 1.8.0**(MIT, 2026-09-13) 신규 분석 화면 | matplotlib brush→`xmin/xmax`, `ExtendedTask.cancel()`, `test_server()` | 기존 Figure가 곧 선택기; 헤드리스 테스트; `_brand.yml` 테마 | 새 프레임워크 학습, 표면 하나 추가 | 유지(대체 아님) | 호출부만 추가 |
| **2** | **HoloViz Panel 1.9.4**(BSD-3, 2026-08-17) | HoloViews `BoundsX`/`RangeX`/`SelectionXY`, Plotly pane `selected_data`/`viewport`, `config.nthreads`, pywebview 데스크톱 how-to | 상호작용 표면 최대폭, **1st-party 스킬·MCP 존재** | Bokeh/Param 무게, 하드 취소 없음, Python 3.12 이동 중 | 유지 | 호출부만 추가 |
| **3 (관망)** | **PySide6 6.11.2 + pyqtgraph 0.14.0** 전면 데스크톱 | `LinearRegionItem.sigRegionChangeFinished`, `PlotDataItem.autoDownsample`; EC-SERS Analyzer(MIT) 선례 | 네이티브 창, Qt 접근성 브리지, 대량 스펙트럼 | **Tk 30여 모듈 재작성** | **전면 재작성** | 코어는 유지하나 UI 계약 전면 교체 |
| **(보류)** | 분리형 React 19.3 + Vite 8 + Plotly.js 4.1.1 + FastAPI 0.141.1 | Plotly.js만이 x-range select·shapes·subplots·SVG export를 전부 내장 | 웹 공유, 최고의 차트 기능 | 빌드 2개, 패키징(Tauri/PyInstaller), AV 오탐 | 무관 | API 계층 신설 필요 |

#### 1.2 선택지 0 — "아무것도 바꾸지 않는다"는 사실상 선택지가 아니다

현재 marimo 표면은 `sers_core/marimo_views.py`에서 `FigureCanvasAgg → print_png → bytes`로 PNG를 만들어 `mo.image`로 띄우고, 1초 `mo.ui.refresh`로 백그라운드 워커를 폴링한다. 이 구조는 hover도 zoom도 구간 드래그도 원천적으로 불가능하다. 반대로 **marimo가 이미 제공하는 것**은 다음과 같다(모두 사실):

- `mo.mpl.interactive(figure)` — `Figure | SubFigure | Axes`를 받아 pan/zoom/좌표 hover를 제공하고, 커널 컨텍스트 밖에서는 비대화형 HTML로 폴백한다([_mpl.py](https://github.com/marimo-team/marimo/blob/main/marimo/_plugins/stateless/mpl/_mpl.py)).
- `mo.ui.plotly(...)` — `value`, `ranges`, `points`, `indices` 속성과 `config`(plotly.js에 그대로 전달, 예: `{"staticPlot": True}`)를 노출한다. 단 "marimo can render any Plotly plot, but `mo.ui.plotly` only supports reactive selections for" 열거된 타입(scatter, scattergl, line, area, bar, box, violin, strip, histogram, …)에 한한다([plotting.md](https://github.com/marimo-team/marimo/blob/main/docs/api/plotting.md)).
- `mo.Thread` + `mo.status.progress_bar` + `threading.Event` — FAQ가 제시하는 정확한 취소 패턴이며([faq.md](https://github.com/marimo-team/marimo/blob/main/docs/faq.md)), 셀 재실행/삭제/인터럽트 시 `should_exit`가 켜진다.
- `mo.ui.anywidget` — 커스텀 위젯 경로. Colab 런타임에도 anywidget 0.9.21이 이미 설치되어 있다([pip-freeze.txt](https://github.com/googlecolab/backend-info/blob/main/pip-freeze.txt)).

Tk 쪽에서는 matplotlib 본체의 `SpanSelector`("Visually select a min/max range on a single axis and call a function with those values"), `RectangleSelector`, `Cursor`, `MultiCursor`가 TkAgg 백엔드에서 그대로 동작한다([widgets.py](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/widgets.py)). 즉 **"드래그로 파수 구간 선택"은 Tk 앱에서 새 라이브러리 없이 구현 가능하다.**

폰트 이식성과 라이트/다크 문제는 ttkbootstrap 2.2.3(2026-09-12)이 후보다. `license_expression`은 `MIT AND (Apache-2.0 OR BSD-2-Clause)`이고 Python >=3.10, 의존성은 Pillow 하나뿐이며, "30 curated themes — fifteen families, each in a coordinated light and dark variant, that switch at runtime", 선언적 `Theme(...)` API와 raw hex 토큰, Bootstrap Icons 2,000+ 글리프 번들, 그리고 "It's a styling layer for vanilla tkinter, not a new framework"를 표방한다([PyPI](https://pypi.org/project/ttkbootstrap/), [README.md](https://github.com/israel-dryer/ttkbootstrap/blob/master/README.md)).

> **※ 반론·검증 위험(선택지 0)** — ① `mo.mpl.interactive` 뷰어 안에서 matplotlib `SpanSelector` 콜백이 실제로 발화하는지는 **문서화되어 있지 않다(미확인)**. 로컬 스파이크로 먼저 확인해야 하며, 실패하면 구간 선택은 `mo.ui.plotly` 쪽으로만 가능하다. ② `mo.ui.plotly`를 쓰면 스펙트럼을 Plotly로 한 번 더 그려야 하므로 "figure 소스는 하나"라는 출판 재현성 원칙과 충돌한다 — **작업용 뷰와 출판 figure를 명시적으로 분리하고, 출판 경로는 기존 `mo.image` PNG를 그대로 유지**해야 한다. ③ ttkbootstrap 2.x는 2026-07-19 v2.0.0 "Major rewrite"로 테마 모델이 바뀐 직후이고(2.2.0에서 `ttkb convert-theme` 마이그레이션 CLI 제공, 2.2.3에서 PyInstaller 수정), **접근성/대비 보증은 문서에 없다.** 13개 Tk 테스트에 대한 회귀 실행이 도입 전제다. ④ 대안 sv-ttk는 2025-06-08 이후 커밋이 없고(15개월), ttkthemes 3.3.0은 **GPL-3.0-or-later**이므로 배포 시나리오에서 제외된다([sv-ttk PyPI](https://pypi.org/project/sv-ttk/), [ttkthemes PyPI](https://pypi.org/project/ttkthemes/)).

#### 1.3 선택지 1 — Shiny for Python이 1순위인 단 하나의 이유

조사한 아홉 개 프레임워크(Panel, Dash, Streamlit, NiceGUI, Solara, Shiny, Reflex, Flet, Gradio) 중 matplotlib 그림을 **정적 이미지가 아니라 입력 장치로** 취급하는 것은 Shiny뿐이다. Dash·Streamlit·Gradio·Solara·NiceGUI는 모두 matplotlib을 PNG/SVG/webp로 직렬화한다([pyplot.py](https://github.com/streamlit/streamlit/blob/develop/lib/streamlit/elements/pyplot.py), [nicegui pyplot.py](https://github.com/zauberzeug/nicegui/blob/main/nicegui/elements/pyplot.py), [solara matplotlib.py](https://github.com/widgetti/solara/blob/master/solara/components/matplotlib.py), [gradio plot.py](https://github.com/gradio-app/gradio/blob/main/gradio/components/plot.py)). 이 프로젝트는 **이미 131 KB짜리 `plotting.py`에 출판 품질 figure 로직을 축적해 두었으므로**, 그 그림 위에서 곧바로 브러시를 받을 수 있다는 것은 다른 어떤 기능보다 큰 절약이다.

취소 모델도 맞물린다. `@reactive.extended_task`는 asyncio Task를 감싸고 `cancel()`이 "attempt to cancel the asyncio task ... and will cause `sum_values.result()` to raise a silent exception"을 수행한다([nonblocking.qmd](https://github.com/posit-dev/py-shiny-site/blob/main/docs/nonblocking.qmd)). 다만 **SciPy 최적화 호출 자체는 중간에 인터럽트되지 않으므로**, 기존 코드의 협조적 취소 플래그는 그대로 남아야 한다(추론) — 프레임워크는 "취소 요청이 워커에 도달하는 경로"만 바꿀 뿐이다.

테스트 비용도 낮다. 1.8.0이 추가한 `shiny.testserver.test_server()`는 "an in-memory server testing API for testing reactive server functions ... headlessly, without a browser"이고, 1.0.0부터 `shiny.playwright`/`shiny.run`/`shiny.pytest`가 공개되어 있다([CHANGELOG.md](https://github.com/posit-dev/py-shiny/blob/main/CHANGELOG.md)). 디자인 시스템은 `ui.Theme.from_brand()`가 `_brand.yml`에서 색·폰트를 읽으므로 DESIGN.md 토큰을 한 파일로 옮길 수 있다(1.2.0부터, Sass 컴파일에 `libsass` 필요).

> **※ 반론·검증 위험(Shiny)** — ① **브러시는 서버 왕복이다.** 100개 스펙트럼 오버레이에서 드래그 지연이 실사용 가능한지에 대한 벤치마크를 찾지 못했다(미확인). 반드시 한 화면 프로토타입으로 측정해야 한다. 클라이언트 측 hover 툴팁은 `shinywidgets`(0.8.1, MIT) + Plotly 없이는 얻을 수 없다. ② **생태계가 작다** — GitHub 1,752 stars, 마지막 푸시 2026-09-14([posit-dev/py-shiny](https://github.com/posit-dev/py-shiny)). ③ **Shiny 전용 Agent Skill도 MCP도 존재하지 않는다.** 반면 Panel은 holoviz-skills와 holoviz-mcp, marimo는 marimo-team/skills와 `--mcp` 서버를 갖는다. "에이전트와 함께 UI를 유지보수한다"가 중요한 가치라면 이 항목만으로 Panel이 앞선다. ④ 공식 데스크톱 패키징 문서를 찾지 못했다(미확인).

#### 1.4 선택지 2 — Panel은 "상호작용 표면"과 "에이전트 지원"에서 앞서고, Python 버전에서 뒤진다

Panel의 강점은 이벤트 표면의 폭이다. Plotly pane 하나가 `click_data`, `hover_data`, `relayout_data`, `selected_data`, `restyle_data`, 그리고 `viewport`("x- and y-axis limits ... Updated on plotly_relayout, plotly_relayouting and plotly_restyle")를 `viewport_update_policy`(`mouseup`/`continuous`/`throttle`)와 함께 노출한다([plotly.py](https://github.com/holoviz/panel/blob/main/panel/pane/plotly.py)). HoloViews 스트림 쪽에는 `BoundsX`("bounds of a box selection as an tuple of the left and right coordinates"), `RangeX`, `SelectionXY`, `Selection1D`, `Tap`이 있다([streams.py](https://github.com/holoviz/holoviews/blob/main/holoviews/streams.py)). matplotlib pane은 PNG/SVG 정적 렌더와 `interactive=True`(ipympl) 양쪽을 지원한다([plot.py](https://github.com/holoviz/panel/blob/main/panel/pane/plot.py)). 동시성은 `config.nthreads`로 ThreadPoolExecutor를 켜고, UI 갱신은 `pn.state.execute`로 "the correct thread"에 스케줄한다([threading.md](https://github.com/holoviz/panel/blob/main/doc/how_to/concurrency/threading.md), [server.md](https://github.com/holoviz/panel/blob/main/doc/how_to/callbacks/server.md)). 데스크톱은 공식 pywebview + PyInstaller how-to가 있다([pywebview.md](https://github.com/holoviz/panel/blob/main/doc/how_to/desktop_or_mobile/pywebview.md)) — 단 **`--desktop` CLI 플래그는 존재하지 않는다**(문서 트리에서 발견되지 않음).

에이전트 지원은 Panel 진영이 독보적이다. holoviz-skills(BSD-3-Clause; PyPI `holoviz-skills` 2026.9.14, 2026-09-14)는 라우터 스킬 + panel/hvplot/holoviews/param/datashader/geoviews/lumen 7개 스킬을 `.claude/skills/`에 설치하고 자체 평가 하네스를 포함한다([README](https://raw.githubusercontent.com/holoviz-dev/holoviz-skills/main/README.md)). holoviz-mcp 0.18.0(2026-06-03, BSD-3-Clause)은 100+ Panel 컴포넌트의 파라미터 조회와 Display Server를 제공한다([PyPI](https://pypi.org/pypi/holoviz-mcp/json)).

> **※ 반론·검증 위험(Panel)** — ① **Python 3.11 충돌 가능성.** PyPI의 Panel 1.9.4는 `>=3.10`을 선언하지만, `main` 브랜치 pyproject는 `requires-python = ">=3.12"`이며 `bokeh >=3.10.0,<3.11.0`을 핀한다([pyproject.toml](https://github.com/holoviz/panel/blob/main/pyproject.toml)). 그리고 **bokeh 3.10.0은 Python >=3.12를 요구한다**([bokeh PyPI](https://pypi.org/project/bokeh/)). 3.11을 유지하면서 Panel 최신 라인을 쓰는 것이 가능한지는 실제 해석(resolve)으로 확인해야 한다(추론·미확인). ② **하드 취소가 없다** — `nthreads` 디스패치에는 취소 API가 없어 `threading.Event`를 직접 관리해야 한다. ③ **디자인 토큰이 부분적으로만 매핑된다** — Panel의 디자인 변수는 `--design-primary-color`, `--design-background-color`, `--design-surface-color` 등이고 문서가 "Currently there are a limited number of design variables"라고 밝힌다([design_variables.md](https://github.com/holoviz/panel/blob/main/doc/how_to/styling/design_variables.md)). DESIGN.md의 22개 토큰을 전부 옮기려면 `global_css`를 병행해야 한다. ④ **holoviz-mcp은 기본값으로 임의 Python 코드를 실행한다** — README 원문: "This MCP server can execute arbitrary Python code when serving Panel applications (configurable, enabled by default)"([README](https://raw.githubusercontent.com/MarcSkovMadsen/holoviz-mcp/main/README.md)). ⑤ UI 테스트는 Playwright가 필요해 Shiny의 `test_server()`보다 무겁다.

#### 1.5 선택지 3 — PySide6 + pyqtgraph는 "언젠가"이지 "지금"이 아니다

기술적으로는 가장 강하다. `LinearRegionItem`은 `sigRegionChanged`("Emitted while the user is dragging the region")와 `sigRegionChangeFinished`를 제공하고 `getRegion()/setRegion()`으로 값을 주고받는다([LinearRegionItem.py](https://github.com/pyqtgraph/pyqtgraph/blob/master/pyqtgraph/graphicsItems/LinearRegionItem.py)). 대량 스펙트럼에는 `PlotDataItem`의 `autoDownsample`, `clipToView`, `dynamicRangeLimit`, `skipFiniteCheck`가 있다([PlotDataItem.py](https://github.com/pyqtgraph/pyqtgraph/blob/master/pyqtgraph/graphicsItems/PlotDataItem.py)). 라이선스는 pyqtgraph MIT, PySide6는 `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`이므로 **랩 PC 실행 파일 배포에 안전한 쪽은 PySide6**다. PyQt6는 `license_expression = "GPL-3.0-only"`로, 소스 공개나 Riverbank 상용 라이선스가 필요하다([PySide6 PyPI](https://pypi.org/project/PySide6/), [PyQt6 PyPI](https://pypi.org/project/PyQt6/)).

접근성 관점에서도 유리하다 — Tk 위젯은 Windows UI Automation 공급자를 구현하지 않아 UIA 트리가 사실상 비어 있을 가능성이 높고, Qt는 접근성 브리지를 통해 UIA에 노출된다(**둘 다 추론이며 1차 출처로 확인하지 못했다**). 이는 DESIGN.md의 "Accepted Debt"에 이미 적힌 "shallow Tk accessibility tree on Windows UIA"와 정확히 대응한다.

선례도 있다. ZaleskiLabCSUEB/SERS-toolkit(MIT, 2026-09-09 푸시)은 "reproducible Raman, SERS, and electrochemical SERS (EC-SERS) data analysis"를 표방하는 PySide6 + PyQtGraph 앱이며 **아카이브된 Tkinter UI를 참고용으로 남겨 둔 Tk→Qt 이전 사례**다. airPLS/ALS/polynomial 베이스라인, despiking, cm⁻¹ 기반 Savitzky-Golay, 대화형 피크 마커와 ROI 영역 마커, AfterMath `.paax` 전기화학 파일 임포트, "recipes" 기반 재현성까지 이 프로젝트와 관심사가 겹친다([GitHub](https://github.com/ZaleskiLabCSUEB/SERS-toolkit)).

> **※ 반론·검증 위험(PySide6)** — ① **비용이 압도적이다** — Tk 30여 모듈과 13개 Tk 테스트 전면 재작성. ② **pyqtgraph `master`는 이미 Python >=3.12, numpy>=2.2, Qt 6.8+ (SPEC 0)로 이동했다**([README.md](https://github.com/pyqtgraph/pyqtgraph/blob/master/README.md), [pyproject.toml](https://github.com/pyqtgraph/pyqtgraph/blob/master/pyproject.toml)); 릴리스된 0.14.0(2025-11-16)만 `>=3.10`이다. ③ SERS-toolkit 두 저장소는 **stars 0, 매우 신생**이므로 코드 품질을 먼저 감사해야 한다. ④ Qt/PySide6 + pytest-qt, Qt의 Windows UIA 실동작은 이번 조사에서 확인하지 않았다(미확인).

#### 1.6 "3.11 유지 비용"을 숫자로

이번 조사에서 반복적으로 드러난 패턴은 **2026년 중반 이후 과학·시각화 스택이 Python 3.12를 최소 버전으로 밀어올리고 있다**는 점이다(모두 사실).

| 패키지 | 최신판 | requires-python | 3.11에서의 결과 |
|---|---|---|---|
| bokeh 3.10.0 (2026-08-18, BSD-3-Clause) | 3.10.0 | **>=3.12** | Panel/Bokeh 최신 라인 차단 ([PyPI](https://pypi.org/project/bokeh/)) |
| Panel `main` | (1.10.0a4 프리릴리스 존재) | **>=3.12** | 개발 라인 차단 ([pyproject.toml](https://github.com/holoviz/panel/blob/main/pyproject.toml)) |
| pyqtgraph `master` | (0.14.0이 릴리스판) | **>=3.12** | 릴리스판만 사용 가능 ([pyproject.toml](https://github.com/pyqtgraph/pyqtgraph/blob/master/pyproject.toml)) |
| scipy 1.18.1 (2026-08-21, BSD) | 1.18.1 | **>=3.12** | scipy 1.17.x에 고정 ([PyPI JSON](https://pypi.org/pypi/scipy/json)) |
| altair 6.3.0 (2026-09-15, BSD) | 6.3.0 | >=3.11 | 가능 ([PyPI](https://pypi.org/project/altair/)) |
| matplotlib 3.11.2 (2026-09-11) | 3.11.2 | >=3.11 | 가능 ([PyPI](https://pypi.org/project/matplotlib/)) |
| marimo 0.24.2 / shiny 1.8.0 / nicegui 3.17.0 / ttkbootstrap 2.2.3 | — | >=3.10 | 모두 가능 |

> **정정(2026-09-18, 사실).** 위 표에서 끌어낸 아래 분석은 **틀렸다.** Panel `main`(미출시)과 현행 릴리스를 혼동한 결과다. 이 저장소 환경의 Python 3.11.15에서 `pip install --dry-run panel holoviews`를 실제로 해석한 결과는 **panel 1.9.4 · bokeh 3.9.2 · holoviews 1.23.2 · param 2.4.2 · panel-material-ui 0.14.2 · pandas 3.0.6**이며 전부 설치 가능하다. Panel 1.9.4가 `bokeh >=3.7.0,<3.10.0`을 핀하므로 3.12를 요구하는 bokeh 3.10.0은 애초에 해석 대상이 아니다. 3.12 요구는 Panel의 **다음 메이저**에서 시작된다. 현행 최신 Panel이 곧 3.11을 지원하는 마지막 버전이므로 **3.11에 머물러도 잃는 기능이 없다.** 자세한 내용은 [`PANEL_MIGRATION_PLAN.md`](PANEL_MIGRATION_PLAN.md)를 보라.

~~**분석:** 선택지 0과 1(marimo·Shiny)은 3.11에서 아무 제약이 없다. 선택지 2와 3(Panel·pyqtgraph)은 사실상 3.12를 요구한다. 따라서 "Panel로 갈 것인가"는 "3.12로 올릴 것인가"와 같은 질문이며, 저장소의 3.11/3.12 매트릭스를 3.12 단일로 좁힐 의사가 없다면 Shiny가 자동으로 1순위가 된다.~~ **(정정됨 — pyqtgraph와 scipy 1.18에 대한 3.12 제약은 여전히 유효하나, Panel에는 해당하지 않는다.)**

---

### 2. 차트 상호작용 — 정적 PNG에서 hover/zoom/구간 드래그까지의 사다리

#### 2.1 노력 대비 효과 순 정리

| 방법 | 계층 | 얻는 것 | 노력 | 출처 |
|---|---|---|---|---|
| `mo.mpl.interactive(fig)` | marimo, 기존 Figure 그대로 | pan·zoom·좌표 hover | **최소** | [_mpl.py](https://github.com/marimo-team/marimo/blob/main/marimo/_plugins/stateless/mpl/_mpl.py) |
| `mo.ui.plotly(...).ranges` | marimo, Plotly 사본 | box/lasso 선택, 축 구간 | 낮음 | [plotly.py](https://github.com/marimo-team/marimo/blob/main/marimo/_plugins/ui/_impl/plotly.py) |
| `mo.ui.altair_chart` | marimo | `chart_selection`, 선택 행을 DataFrame으로, 400k+행 `marimo_csv` | 낮음 | [plotting.md](https://github.com/marimo-team/marimo/blob/main/docs/api/plotting.md) |
| `SpanSelector`/`RectangleSelector`/`MultiCursor` | Tk(TkAgg)·Qt·ipympl 공통 | 축 구간 드래그 + 콜백 | 낮음 | [widgets.py](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/widgets.py) |
| Shiny `ui.output_plot(brush=True)` | 서버 렌더 matplotlib | 데이터 좌표 `xmin/xmax/ymin/ymax`, 클릭 `x/y` | 중간 | [plot-matplotlib](https://github.com/posit-dev/py-shiny-site/blob/main/components/outputs/plot-matplotlib/index.qmd) |
| Panel + HoloViews `BoundsX`/`RangeX`/`SelectionXY` | Bokeh 캔버스 | 클라이언트측 박스/범위 스트림 | 중간 | [streams.py](https://github.com/holoviz/holoviews/blob/main/holoviews/streams.py) |
| Panel Plotly pane `selected_data`/`viewport` | Plotly | 선택 + 축 한계 실시간 | 중간 | [plotly.py](https://github.com/holoviz/panel/blob/main/panel/pane/plotly.py) |
| Streamlit `st.plotly_chart(on_select="rerun", selection_mode=…)` | Plotly | `points`/`point_indices`/`box`/`lasso` | 중간 | [plotly_chart.py](https://github.com/streamlit/streamlit/blob/develop/lib/streamlit/elements/plotly_chart.py) |
| pyqtgraph `LinearRegionItem` | 데스크톱 Qt | 드래그 가능한 파수 밴드, 실시간 신호 | 높음(이전 비용) | [LinearRegionItem.py](https://github.com/pyqtgraph/pyqtgraph/blob/master/pyqtgraph/graphicsItems/LinearRegionItem.py) |
| Plotly.js 4.1.1 `eventData.range` + `select2d`/`drawrect`/`eraseshape` + `toImage(svg)` | JS | x-구간 선택·도형·수직선·서브플롯·SVG 전부 내장 | 높음 | [select.js](https://raw.githubusercontent.com/plotly/plotly.js/master/src/components/selections/select.js), [buttons.js](https://raw.githubusercontent.com/plotly/plotly.js/master/src/components/modebar/buttons.js), [to_image.js](https://raw.githubusercontent.com/plotly/plotly.js/master/src/plot_api/to_image.js) |
| uPlot 1.6.32 `setSelect`/`select` hook | JS | 네이티브 드래그 선택, 166k점 25 ms | 높음 | [uPlot README](https://github.com/leeoniya/uPlot), [uPlot.d.ts](https://raw.githubusercontent.com/leeoniya/uPlot/master/dist/uPlot.d.ts) |
| ECharts `brush` | JS | **line series 미지원** → 제외 | — | [brush.md](https://github.com/apache/echarts-doc/blob/master/en/option/component/brush.md) |

#### 2.2 설계만 빌릴 GPL 참고 구현 세 가지

이 영역에서 가장 잘 만들어진 구현은 전부 카피레프트다. **코드는 복사하지 않고 아키텍처만 재현한다**는 원칙이 필요하다.

- **orange-spectroscopy**(GPL-3.0+, 0.9.3 / 2026-07-27)의 Integrate 위젯은 `MovableVline(position, label, color)`의 `sigMoved`를 `set_rounded()`로 받고, `preview_runner.preview_updated.connect(self.redraw_integral)`로 라이브 프리뷰를 그린다. Peak Fit 위젯은 lmfit 위에 `GaussianModelEditor`/`LorentzianModelEditor`/`VoigtModelEditor`/`PseudoVoigtModelEditor`/`MoffatModelEditor`/`SkewedVoigtModelEditor` + 베이스라인 에디터들을 놓고, `prepare_params() → translate_hints() → set_param_hint()`로 초기값·경계를 넘기며, `PeakPreviewRunner`가 "show total fit"/"show components"를 실시간 오버레이한다. 피팅은 `multiprocessing.Pool`(`QUASAR_N_PROCESSES`, 기본 `min(2, cpu_count())`)에서 돌고 결과 테이블에 "Reduced chi-square"가 포함된다([owintegrate.py](https://github.com/Quasars/orange-spectroscopy/blob/master/orangecontrib/spectroscopy/widgets/owintegrate.py), [owpeakfit.py](https://github.com/Quasars/orange-spectroscopy/blob/master/orangecontrib/spectroscopy/widgets/owpeakfit.py)).
- **HyperSpy**(GPL-3.0, 2.4.0)의 `SpanROI`/`roi.interactive(signal, color=...)`는 **이미 그려진 plain matplotlib figure 위에** 드래그 위젯을 얹고 `hs.interactive(..., event=roi.events.changed)`로 파생량을 재계산한다. 4K 디스플레이에서는 pick tolerance를 7.5 대신 15로 올리라는 조언까지 문서에 있다([region_of_interest.rst](https://github.com/hyperspy/hyperspy/blob/RELEASE_next_minor/doc/user_guide/region_of_interest.rst)). **이 프로젝트가 이미 matplotlib을 쓰므로 가장 직접적인 참고 대상이다.**
- **Fityk**(GPL-2.0, C++/wxWidgets)의 모달 마우스 도구 — normal(좌클릭 줌/우클릭 메뉴), data-range(점 활성/비활성), baseline(`Spline`/`Polyline`로 수동 배경, 편집 대상은 항상 `%bgX`), add-peak — 와 모드별 상태바 힌트. 비활성 점은 피팅에서 제외된다([Fityk manual, 검색 스니펫](https://fityk.nieto.pl/getstarted.html)). 마지막 릴리스는 2021-08-06 v1.3.2이고 커밋은 2026-03-02까지 있다([v1.3.2](https://github.com/wojdyr/fityk/releases/tag/v1.3.2)).

여기에 문헌 하나를 더 붙일 수 있다. Innocente 외, "Automated Baseline Correction Evaluation Score for Raman Spectroscopy", *ACS Omega* 2026, 11(17), 25057–25068, DOI 10.1021/acsomega.5c09870은 "IS (Integrity Spectrum) Score"를 제안한다 — 베이스라인-밴드 돌출 거리, 의도적 과적합 베이스라인 대비 AUC, 베이스라인이 스펙트럼 위로 올라간 지점 수를 센다([ACS Omega, 검색 스니펫](https://pubs.acs.org/doi/abs/10.1021/acsomega.5c09870)). **베이스라인 프리뷰 옆에 품질 숫자 하나를 띄우는 것은 문헌 근거가 있는 저비용 개선이다**(추론).

#### 2.3 WCAG 2.2 AA — 차트 라이브러리에 기대지 말 것

이것이 이 섹션의 핵심 결론이다(사실 기반 추론). **어떤 오픈소스 차트 라이브러리도 데이터 탐색 수준의 WCAG를 기본 제공하지 않는다.**

- Plotly.js는 PR #7492(2025-07-25 머지)로 modebar를 `role="toolbar"` + `tabindex="0"` 버튼으로 만들어 Tab 순환과 Enter/Space 활성화를 지원하지만, **데이터 포인트 수준 키보드 내비게이션은 아니다**([PR #7492](https://github.com/plotly/plotly.js/pull/7492)). 2016년 이슈 #562, 2019년 #4264가 그 증거다. Plotly가 "2.x 라인부터 화살표 키 내비게이션을 기본 제공한다"는 제3자 주장은 **저장소에서 확인되지 않아 미확인으로 분류한다**([Disability World](https://www.disabilityworld.org/articles/accessible-data-viz-tooling-2026/)).
- ECharts는 `aria.show: true`로 텍스트 설명을 자동 생성하고 `aria.decal`로 색 비의존 패턴을 넣지만([aria.md](https://github.com/apache/echarts-handbook/blob/master/contents/en/best-practices/aria.md)), 키보드 접근성 이슈 #18585는 **"not planned"로 종료**되었다([#18585](https://github.com/apache/echarts/issues/18585)).
- uPlot·Chart.js·Vega는 내장 키보드 모델이 없다. Highcharts의 접근성 모듈이 가장 완성도가 높지만 상용이다(npm license 필드가 `https://www.highcharts.com/license`를 가리킨다; 가격 $430–$595/개발자는 리셀러 스니펫 기반 **미확인**).

**따라서 접근성은 앱 계층에서 해결한다.** 이 프로젝트의 모든 차트 상호작용은 본질적으로 숫자다 — 파수 구간 선택, 마커 배치, 후보 피크 순회. 그러므로 ① `xmin`/`xmax` 숫자 입력 위젯, ② 방향키로 이동 가능한 피크 테이블, ③ 1 cm⁻¹ / 10 cm⁻¹ 스텝 단축키를 차트와 **양방향으로 동기화**하고, 차트에는 `aria-label`/`aria-describedby` 텍스트 요약을 붙인다. 이렇게 하면 어떤 라이브러리를 고르든 AA 경로가 보장된다. DESIGN.md가 이미 "color is never the sole carrier of state"를 규정하고 있으므로 원칙 충돌도 없다. 애니메이션 요구도 자동 충족된다 — uPlot은 구조적으로 애니메이션이 없고, Chart.js는 `animation:false`, ECharts는 `animation:false`, Plotly.js는 `Plotly.animate`/`layout.transition`을 쓰지 않으면 전환이 발생하지 않는다(**마지막 항목은 추론이며 별도 검증하지 않았다**).

---

### 3. Claude Code Agent Skills — 설치할 것, 만들 것, 피할 것

#### 3.1 설치 권장(Python 경로에서 실제 효용이 있는 것)

| 이름 | 출처 | 설치 | 라이선스 / 최근 갱신 | 관련도 | 이유 · ※반론 |
|---|---|---|---|---|---|
| `/dataviz` (번들) | [Commands 문서](https://code.claude.com/docs/en/commands) | 설치 불필요 | Claude Code 라이선스 / CLI 2.1.274 (2026-09-16) | **High** | "color assignment, colorblind safety validation, and accessibility rules" — 설치 비용 0. ※ DESIGN.md 팔레트를 알지 못하므로 프로젝트 스킬이 우선해야 함 |
| marimo 팀 스킬 10종 | [marimo-team/skills](https://github.com/marimo-team/skills) | `npx skills add marimo-team/skills --agent claude-code` | **Apache-2.0** / 2026-08-19 | **High** | `marimo-notebook`, `anywidget`, `wasm-compatibility` 등 — 저장소에 이미 marimo 노트북이 있음. ※ 마지막 푸시가 한 달 전, `jupyter-to-marimo`류는 이 프로젝트에 무용 |
| `marimo-pair` | [marimo-team/marimo-pair](https://github.com/marimo-team/marimo-pair) | `npx skills add marimo-team/marimo-pair` | **Apache-2.0** / 2026-09-16 | **High** | "run Python in the same kernel the user does, inspect live notebook state" — 살아있는 커널 상대로 UI 반복 가능. ※ SKILL.md가 "SHOULD NOT modify the associated `.py` file directly"라고 규정하므로 파일 기반 편집 워크플로와 충돌 가능 |
| `skill-creator` | [anthropics/skills](https://github.com/anthropics/skills/tree/main/skills/skill-creator) | `/plugin marketplace add anthropics/skills` → `/plugin install example-skills@anthropic-agent-skills` | **Apache-2.0** / 2026-09-10 | **High** | 프로젝트 로컬 DESIGN.md 스킬을 **만들고 eval로 측정**하는 도구. ※ 저장소 README가 "provided for demonstration and educational purposes only"라고 명시 |
| K-Dense `scientific-visualization` + `matplotlib` | [K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/scientific-agent-skills) | `npx skills add K-Dense-AI/scientific-agent-skills` 또는 `gh skill install ... --agent claude-code --pin <tag>` | **MIT** / 2026-09-17 | **High** | "truthful, accessible, publication-ready scientific figures ... color/contrast review ... journal export planning". ※ 저장소에 165개 스킬이 있으므로 **두 개만 골라 설치**할 것. Plotly 정적 export는 Chrome/Kaleido v1 필요. README 자체가 "Review what you install"이라고 경고 |
| HoloViz 스킬 8종 | [holoviz-dev/holoviz-skills](https://github.com/holoviz-dev/holoviz-skills) | `pip install holoviz-skills && holoviz-skills install --claude-code` | **BSD-3-Clause** / PyPI 2026.9.14 | **High(Panel 선택 시)** | HoloViews 스킬이 "streams, or link_selections"를 직접 다룸 — 구간 선택 구현의 지름길. ※ Panel을 택하지 않으면 컨텍스트만 차지 |
| `webapp-testing` | [anthropics/skills](https://github.com/anthropics/skills/tree/main/skills/webapp-testing) | 위 `example-skills`와 동일 | **Apache-2.0** / 2026-09-10 | Medium | 순수 Python Playwright 스크립트 + `scripts/with_server.py` — marimo/Shiny 로컬 앱 검증용. ※ 웹 UI가 없으면 무용 |
| `mcp-builder` | [anthropics/skills](https://github.com/anthropics/skills/tree/main/skills/mcp-builder) | 동일 | **Apache-2.0** / 2026-09-10 | Medium | `sers_core`를 MCP로 노출할 경우의 가이드(FastMCP/TS SDK) |
| `design:accessibility-review`, `design:design-system` | [anthropics/knowledge-work-plugins](https://github.com/anthropics/knowledge-work-plugins/tree/main/design) | `claude plugin marketplace add anthropics/knowledge-work-plugins` → `claude plugin install design@knowledge-work-plugins` | 저장소 라이선스 **미확인** / 2026-09-16 | Medium | `design-system`이 "checking for naming inconsistencies or hardcoded values across components"를 수행 — DESIGN.md 준수 감사에 정확히 대응. ※ **`accessibility-review`는 WCAG 2.1 AA 대상이며 2.2가 아니다** |
| `design-tokens` (DTCG) | [Tyler-R-Kendrick/agent-skills](https://github.com/Tyler-R-Kendrick/agent-skills/blob/main/skills/design-system/design-tokens/SKILL.md) | `npx skills add Tyler-R-Kendrick/agent-skills -s design-tokens` | **MIT** / 2026-06-09 | Medium | W3C DTCG 포맷(2025.10 stable)으로 DESIGN.md 팔레트를 `design/tokens.json`에 내보내면 Tk·marimo·미래 웹 UI가 한 파일을 공유. ※ 개인 저장소, 3개월 무갱신 |
| `tvhahn/matplotlib-skill` | [tvhahn/matplotlib-skill](https://github.com/tvhahn/matplotlib-skill) | `/plugin marketplace add tvhahn/matplotlib-skill` → `/plugin install matplotlib` | **MIT** / 2026-07-16 | Medium | "Encode meaning twice — never rely on color alone. (Wilke/WCAG)" 포함 10원칙, P7 heatmap(스펙트로그램)·P8 multi-panel 패턴. ※ **"Tim's personal aesthetic (whitegrid, DejaVu Sans, cubehelix/ColorBrewer)"를 하드코딩**하므로 DESIGN.md와 정면 충돌 — 프로젝트 스킬로 덮어쓰지 않으면 설치 금지 |
| `microsoft/playwright-cli` 스킬 | [microsoft/playwright-cli](https://github.com/microsoft/playwright-cli/blob/main/skills/playwright-cli/SKILL.md) | `npx skills add microsoft/playwright-cli` | **Apache-2.0** / 2026-09-14 | Medium(웹 UI 시) | Playwright MCP보다 토큰 효율이 좋은 대안. ※ MCP와 중복 설치할 이유 없음 |
| OMC `designer` / `vision` / `visual-verdict` | [Yeachan-Heo/oh-my-claudecode](https://github.com/Yeachan-Heo/oh-my-claudecode) | **이미 설치됨** (v5.4.0) | **MIT** / 2026-09-16 | Medium | `visual-verdict` = "Structured visual QA verdict for screenshot/reference comparisons" — 스펙트럼 플롯 회귀에 활용. ※ `designer` 계열은 또 하나의 의견 엔진이므로 **DESIGN.md 스킬을 권위 소스로 명시**해야 충돌하지 않음. OMC가 `.claude/skills/`를 읽으므로 프로젝트 스킬 하나로 양쪽을 통제 가능 |

#### 3.2 조건부·비권장

| 이름 | 판단 | 근거 |
|---|---|---|
| `frontend-design` (Anthropic, Apache-2.0) | 조건부 | "aesthetic direction, typography, and making choices that don't read as templated defaults" — 웹 지향이며 **고정된 디자인 시스템과 충돌**. 프로젝트 스킬에 종속시킬 때만 |
| `web-artifacts-builder` (Apache-2.0) | 낮음 | React 18 + Tailwind 3.4.1 + shadcn/ui 스캐폴딩이지만 **claude.ai 아티팩트 대상**이지 배포 가능한 앱이 아님 |
| `theme-factory`, `canvas-design` (Apache-2.0) | 낮음 | 프리셋 테마/포스터 아트 — DESIGN.md와 경쟁 |
| Vercel `web-design-guidelines` (MIT) | 조건부 + **보안 플래그** | 리뷰 때마다 `raw.githubusercontent.com/vercel-labs/web-interface-guidelines/main/command.md`를 **원격에서 가져온다** — 감사한 내용이 나중에 바뀔 수 있음([SKILL.md](https://raw.githubusercontent.com/vercel-labs/agent-skills/main/skills/web-design-guidelines/SKILL.md)) |
| `Community-Access/accessibility-agents` (MIT, 2026-08-11) | 조건부 | **데스크톱 접근성 전문 자산으로는 유일** (`desktop-a11y-specialist`: "UI Automation, MSAA/IAccessible2 ... Name/Role/Value/State"). 하지만 79개 에이전트 + "block UI file edits until accessibility-lead has been consulted" 훅 3종으로 매우 무겁고, Python 커버리지가 **wxPython이지 Tk가 아니다** |
| `qt-development-skills` (The Qt Company) | 낮음 | 12개 스킬이 **C++/QML 전용, PySide6/Qt Widgets 스킬 없음**. README는 BSD-3-Clause, SKILL.md는 `LicenseRef-Qt-Commercial OR BSD-3-Clause`, Qt AI Services T&C 적용 |
| shadcn / Tailwind / d3 계열 | 낮음 | React 경로를 택할 때만. Tailwind Labs는 **공식 스킬이 없다**(discussion #19594에 유지보수자 응답 없음). Plotly 조직도 스킬 저장소가 없다(`org:plotly skill in:name` → 0건) |
| `chrisvoncsefalvay/claude-d3js-skill` | 배제 | 마지막 푸시 2025-10-18, 라이선스 없음, README 404 — **사실상 방치** |
| `atk-bckim/tk-form`의 `tkform-author` | 배제 | 유일한 Tk 관련 스킬이지만 독자 `.tkform.json` 포맷 종속, 라이선스 미표기("Free for personal use") |

**핵심 공백(사실):** 검증된 **Tk/ttk 디자인 시스템 스킬도, PySide6-Widgets 스킬도, Plotly 공식 스킬도 존재하지 않는다.** 이 공백이 다음 항목의 근거다.

#### 3.3 만들 것 — `.claude/skills/sers-design-system`

공식 가이드가 요구하는 구조는 명확하다: "Keep `SKILL.md` under 500 lines", 설명은 3인칭으로 "what + when"을 기술, 참조 파일은 한 단계만, 배경지식 스킬은 `user-invocable: false`([Skills 문서](https://code.claude.com/docs/en/skills), [Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)). 여기에 이 저장소에 맞춘 구체안(추론):

```
.claude/rules/ui.md              # paths: ["sers_local_gui/**", "SERS data analysis marimo.py"]
                                 # 짧은 상시 규칙: DESIGN.md 토큰만 사용, 애니메이션 금지,
                                 # ttk 스타일은 theme 레이어를 통해서만
.claude/skills/sers-design-system/
    SKILL.md                     # user-invocable: false
                                 # !`sed -n '/## 2. Color/,/## 4/p' ${CLAUDE_PROJECT_DIR}/DESIGN.md`
    references/tk-style-recipes.md
    references/matplotlib-rc.md  # 출판 figure rcParams ↔ 토큰 매핑
    scripts/check_palette.py     # DESIGN.md 표에 없는 hex 리터럴이면 실패 (+ 대비/CVD 점검)
.claude/settings.json            # PostToolUse(Write|Edit) → check_palette.py
design/tokens.json               # DTCG 포맷, Tk·marimo·미래 웹 UI 공용
```

근거가 되는 공식 문장 셋: ① "Inject live data with `` !`command` `` syntax—commands run before Claude sees the skill"과 `${CLAUDE_SKILL_DIR}`/`${CLAUDE_PROJECT_DIR}` 변수, `allowed-tools: Bash(${CLAUDE_SKILL_DIR}/scripts/render.sh *)`로 권한 프롬프트 없이 번들 스크립트 실행([Skills 문서](https://code.claude.com/docs/en/skills)). ② "Settings enforce, instructions guide"([Features overview](https://code.claude.com/docs/en/features-overview)). ③ "Prefer scripts for deterministic operations"와 "Create evaluations BEFORE writing extensive documentation"([Best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)). 선례로 shadcn 스킬이 `!`npx shadcn@latest info --json``로 프로젝트 설정을 주입하고 `user-invocable: false`를 쓰며, HoloViz가 라우터 스킬 + 하위 스킬 구조에 `metadata.version`을 붙인다.

> **※ 반론·검증 위험(프로젝트 스킬)** — ① **공식 문서 두 페이지가 서로 어긋난다.** Skills 참조표는 스탠드얼론 스킬의 `paths:` 프런트매터를 설명하지만, `.claude` 디렉터리 페이지 요약은 "Skills cannot use `paths:` frontmatter"라고 적는다([.claude directory](https://code.claude.com/docs/en/claude-directory)). **더 구체적인 Skills 참조표가 신뢰도가 높지만, 의존하기 전에 실측이 필요하다.** 안전한 우회는 항상-적용 규칙을 `.claude/rules/ui.md`에 두고 스킬은 참조 자료로만 쓰는 것이다. ② 스킬 이름에 "claude"/"anthropic" 예약어를 넣을 수 없고 디렉터리명과 `name`이 일치해야 한다. ③ 컨텍스트 압축 시 "keeps first 5,000 tokens per skill"이므로 팔레트 표는 SKILL.md 앞부분에 와야 한다. ④ `/plugin` Stats 탭에서 실제 컨텍스트 비용과 호출 빈도를 확인하지 않으면 스킬을 늘리는 것 자체가 손해일 수 있다.

#### 3.4 공급망 위험 — 실제 정책으로 옮길 것

공식 경고(사실, 원문): "Plugins and marketplaces are highly trusted components that can execute arbitrary code on your machine with your user privileges. Only install plugins and add marketplaces from sources you trust."([Discover plugins](https://code.claude.com/docs/en/discover-plugins)). 커뮤니티 마켓플레이스 플러그인은 "Anthropic's automated validation and safety screening"을 거치고 커밋 SHA에 핀된다.

2026년 연구 보고들 — Snyk "ToxicSkills"(에이전트 스킬의 36%에 보안 결함, 1,467개 취약 스킬, 활성 악성 페이로드), ClawHavoc 캠페인(1,184개 스킬 오염), Koi Security 감사(2,857개 중 341개 악성, 335개가 단일 조직) — 는 **원문 페이지 접근이 차단되어 검색 스니펫으로만 확보했다. 인용 전 재확인이 필요한 미확인 항목이다**([Snyk blog](https://snyk.io/blog/toxicskills-malicious-ai-agent-skills-clawhub/), [CSA research note](https://labs.cloudsecurityalliance.org/research/csa-research-note-skill-md-agent-context-poisoning-20260506/)).

**권장 정책(추론):** ⓐ 서드파티 스킬은 마켓플레이스 자동 업데이트 대신 **리뷰한 SKILL.md 폴더를 `.claude/skills/`에 복사·커밋**해 diff 가능하게 둔다. ⓑ 자동 업데이트는 `claude-plugins-official`에만 허용한다. ⓒ 설치 전 `/plugin` 상세 창의 "Will install"(commands/agents/skills/hooks/MCP/LSP)과 "Context cost"를 확인한다. ⓓ **런타임에 원격 지시문을 가져오는 스킬**(Vercel `web-design-guidelines`)은 출처를 신뢰할 때만 쓴다. ⓔ 재현성이 필요하면 `gh skill install ... --pin <tag|sha>`를 쓴다.

---

### 4. MCP 서버 — Serena + GitNexus 위에 무엇을 얹을 것인가

#### 4.1 추가 권장

| 서버 | 최신판 / 라이선스 | Claude Code 설치 | 권장 스코프 | 관련도 | 이유 · ※주의 |
|---|---|---|---|---|---|
| **marimo 자체 MCP** | marimo 0.24.2 (2026-09-11) / **Apache-2.0** | `pip install "marimo[mcp]"` → `marimo edit notebook.py --mcp --no-token` → `claude mcp add --transport http marimo http://localhost:PORT/mcp/server` | project | **High** | 새 의존성이 `[mcp]` extra뿐. 외부 클라이언트에 `get_notebook_errors`, `get_cell_outputs`(시각 출력/stdout/stderr), `get_cell_dependency_graph`, `get_tables_and_variables`, `lint_notebook`, `get_marimo_rules` 노출([tools.md](https://raw.githubusercontent.com/marimo-team/marimo/main/docs/guides/editor_features/tools.md)). ※ 편집 도구(`edit_notebook`, `execute_code`)는 **에디터 내부 전용** — 파일은 기존 도구로 편집하고 결과만 읽는 루프가 된다. ※ **포트 2718은 marimo 기본값으로 알려졌으나 문서에서 확인하지 못했다(미확인)**. ※ `--no-token`은 인증 해제이므로 로컬 전용. DNS 리바인딩 보호는 기본 활성. ※ **CVE-2026-75149**(edit 모드에서 셀 실행 전 MCP 명령 실행 가능)가 0.23.15에서 수정됨 — 0.24.x 사용이 전제([The Hacker News](https://thehackernews.com/2026/08/marimo-notebook-flaw-could-run-mcp.html)) |
| **chrome-devtools-mcp** | 1.9.0 (2026-09-08) / **Apache-2.0** | `claude mcp add --transport stdio chrome-devtools -- npx -y chrome-devtools-mcp@latest --headless --no-usage-statistics` | project | **High** | `lighthouse_audit` + Core Web Vitals(LCP/INP/CLS) 트레이스 + 콘솔(소스맵 적용) + 네트워크 + `get_css_styles`를 한 서버에서 제공 — 로컬 marimo/Shiny 페이지 검증 루프 완성([tool-reference.md](https://github.com/ChromeDevTools/chrome-devtools-mcp/blob/main/docs/tool-reference.md)). ※ README 원문 경고: "exposes content of the browser instance to the MCP clients allowing them to inspect, debug, and modify any data in the browser or DevTools." ※ **사용 통계 수집이 기본 ON** → `--no-usage-statistics` 필수. ※ Chrome/Chrome for Testing만 공식 지원, Node `^20.19.0 \|\| ^22.12.0 \|\| >=23` |
| **Playwright MCP** (대안) | `@playwright/mcp` 0.0.81 (2026-09-14) / **Apache-2.0** | `claude mcp add --transport stdio playwright -- npx @playwright/mcp@latest` | project | Medium | `browser_snapshot`(접근성 트리)이 비전 없이 위젯 라벨·값을 검증하는 토큰 저렴한 채널. Firefox/WebKit 커버. ※ README 원문: "Playwright MCP is **not** a security boundary"; 기본 origin 허용이 all이므로 `--allowed-origins "localhost:*;127.0.0.1:*"` 권장. ※ chrome-devtools-mcp와 **동시 설치 시 도구가 ~100개 늘어난다** — 하나만 고를 것 |
| **Context7** | `@upstash/context7-mcp` 4.1.1 (2026-09-14) / **MIT**(백엔드는 독점) | `claude mcp add --scope user --transport http context7 https://mcp.context7.com/mcp --header "Authorization: Bearer ${CONTEXT7_API_KEY}"` | **user** | High | numpy/scipy/matplotlib/pybaselines/plotly/panel 등의 버전 고정 문서를 저비용으로. marimo의 MCP 클라이언트도 `context7`을 기본 프리셋으로 둔다. ※ README 원문: "Context7 projects are community-contributed and while we strive to maintain high quality, we cannot guarantee the accuracy, completeness, or security" — **프롬프트 인젝션 표면**. ※ **헤더 이름이 출처마다 다르다**: README는 `Authorization: Bearer`, npm/클라이언트 문서는 `CONTEXT7_API_KEY:` — 1차 출처인 README 형식을 우선 |
| **DeepWiki (원격)** | Cognition 호스팅 / 무인증, 공개 저장소만 | `claude mcp add --scope user --transport http deepwiki https://mcp.deepwiki.com/mcp` | **user** | Medium | `ask_question`/`read_wiki_structure`/`read_wiki_contents` — "holoviz/panel은 X를 어떻게 구현했나" 류 질문에 적합. **로컬 DeepWiki-Open을 대체하지 않고 보완한다**(로컬=자기 코드, 원격=업스트림). ※ AI 생성 위키 텍스트가 컨텍스트로 들어오므로 인젝션 표면. 비공개 저장소는 유료 Devin 필요 |
| **holoviz-mcp** | 0.18.0 (2026-06-03) / **BSD-3-Clause** | `claude mcp add --transport stdio holoviz -- uvx holoviz-mcp` (엔트리포인트 **미확인**, 문서 사이트 차단) | project (Panel 채택 시) | High(조건부) | Panel 100+ 컴포넌트 파라미터 조회 — 구간 선택 위젯 구현의 정확도를 높임. ※ **"can execute arbitrary Python code when serving Panel applications (configurable, enabled by default)"** — 비활성 설정 키를 문서에서 확인하지 못함(미확인) |
| **mcp-accessibility-scanner** | 3.5.0 (2026-09-16) / **MIT** | `claude mcp add --transport stdio a11y-scanner -- npx -y mcp-accessibility-scanner` | project (웹 UI 시) | Medium | `scan_page`, `audit_site`, `audit_keyboard`, `audit_screen_reader` + 위반 요소를 규칙 ID로 라벨링한 주석 스크린샷; **WCAG 2.0/2.1/2.2 A~AAA**. ※ 대안 `a11y-mcp` 1.1.0(**MPL-2.0**)은 사설/예약 IP를 기본 차단하므로 **localhost 앱을 검사하지 못한다** |
| **Windows-MCP** | 0.8.5 (2026-08-01) / **MIT** | `claude mcp add --scope local --transport stdio windows-mcp -- uvx windows-mcp serve` | **local 전용** | Medium | Tk(또는 미래 PySide6) 앱을 스크린샷/조작할 수 있는 유일한 실용 경로. UIAutomation 트리 기반이라 비전 모델 불필요. ※ README 원문: "Windows-MCP operates with full system access and can perform irreversible operations" — PowerShell/Registry/FileSystem 도구 포함. **절대 `.mcp.json`에 커밋하지 말 것**, 도구 화이트리스트로 Screenshot/Snapshot/Click/Type/App만 노출 권장. ※ **Tk 창의 UIA 트리가 유용할지는 확인되지 않았고 회의적이다(추론)** — 창 프레임만 나올 가능성. ※ requires_python이 PyPI `>=3.12`, README `3.13+`로 불일치 |
| **jupyter-mcp-server** | 2.1.16 (2026-09-16) / **BSD-3-Clause** | `.mcp.json`: `{"mcpServers":{"jupyter":{"command":"uvx","args":["jupyter-mcp-server@latest"],"env":{"JUPYTER_URL":"http://localhost:8888","JUPYTER_TOKEN":"MY_TOKEN","ALLOW_IMG_OUTPUT":"true"}}}}` | local | Low–Medium | **레거시 ipywidgets/Colab GUI를 로컬 JupyterLab에서 검증할 때만.** `ALLOW_IMG_OUTPUT=true`로 matplotlib 이미지 출력 가능. ※ ipywidgets 버튼 클릭을 구동할 수 있는지는 확인되지 않음(미확인) |

#### 4.2 이미 쓰는 두 서버에 대한 조정

- **Serena** — `serena-agent` 1.7.0(2026-08-09). `.serena/project.yml`의 `language_servers:`는 **리스트**이며 유효값에 `typescript`, `typescript_vts`, `html`, `scss`, `json`, `vue`, `svelte`가 포함된다. 즉 미래에 웹 프론트엔드를 붙이더라도 **`language_servers: ["python", "typescript"]` 한 줄이면 되고 별도 LSP-MCP는 불필요하다**([project.template.yml](https://raw.githubusercontent.com/oraios/serena/main/src/serena/resources/project.template.yml)). ※ **라이선스 표기 불일치**: README는 애플리케이션 GPL-3.0-or-later + SolidLSP MIT, PyPI 메타데이터는 MIT([PyPI JSON](https://pypi.org/pypi/serena-agent/json)). 도구로 쓰는 데는 영향이 없으나 파생물 배포 전 LICENSE 파일 확인 필요.
- **GitNexus** — npm `gitnexus` 1.6.12(2026-09-12)로 **유지보수자가 쓰는 버전이 현행이다**. 그러나 라이선스가 **`PolyForm-Noncommercial-1.0.0`**이다([npm](https://registry.npmjs.org/gitnexus), [GitHub](https://github.com/abhigyanpatwari/GitNexus)). 학술 연구용이면 문제없을 가능성이 높지만, **상업적 성격의 사용·배포 맥락이 생기면 반드시 재검토해야 한다.**

#### 4.3 쓰지 말 것 / 효용이 없는 것

| 서버 | 판단 | 근거 |
|---|---|---|
| Puppeteer MCP(레퍼런스) | **사용 금지** | `servers-archived`는 2025-05-29에 읽기 전용화 — "No security updates or bug fixes will be provided" |
| `pydantic/mcp-run-python` | **사용 금지** | 2026-01-30 아카이브. 유지보수자: "there's just no safe way to run Python within pyodide safely with reasonable latency" |
| browser-use MCP | 낮음 | Playwright/DevTools와 중복이고 차별화 도구 `retry_with_browser_use_agent`가 **OpenAI/Bedrock 키를 요구** |
| Figma MCP | 낮음 | Figma 파일이 없으면 무용. 무료/Starter는 **월 6회 tool call**(검색 스니펫 기반 **미확인**) |
| shadcn MCP / Storybook MCP | 낮음 | React 경로에서만 의미. Storybook 애드온은 **Vite 전용**이며 "experimental" |
| Microsoft Learn MCP | 낮음 | Windows UIA/WinUI 질문에만. 무료·무키, **CC-BY-4.0 및 MIT 이중 라이선스** |
| Percy(BrowserStack)/Chromatic 시각 회귀 | 낮음 | 유료 플랫폼 + Storybook/CI 지향. **스크린샷을 디스크에 저장하고 Python으로 픽셀 diff하거나 Playwright `toHaveScreenshot`을 쓰는 편이 싸다**(추론) |

#### 4.4 커밋할 `.mcp.json`과 스코프 규칙

공식 스코프 의미(사실): `local`=현재 프로젝트·비공개(`~/.claude.json`), `project`=저장소 루트 `.mcp.json`("Check `.mcp.json` into version control so everyone on your team gets the same MCP tools"), `user`=모든 프로젝트·비공개. 그리고 "For security reasons, Claude Code prompts for approval in interactive sessions before using project-scoped servers from `.mcp.json` files"([MCP 문서](https://code.claude.com/docs/en/mcp)).

저장소에 커밋할 최소 구성(자격증명 없음):

```json
{
  "mcpServers": {
    "chrome-devtools": { "command": "npx", "args": ["-y", "chrome-devtools-mcp@latest", "--headless", "--isolated", "--no-usage-statistics"] },
    "marimo": { "type": "http", "url": "http://localhost:2718/mcp/server" }
  }
}
```

Playwright를 대신 쓸 경우의 최소 엔트리:

```json
{ "mcpServers": { "playwright": { "command": "npx", "args": ["@playwright/mcp@latest", "--headless"] } } }
```

사용자 스코프(개인 도구): `claude mcp add --scope user --transport http context7 https://mcp.context7.com/mcp --header "Authorization: Bearer ${CONTEXT7_API_KEY}"`, `claude mcp add --scope user --transport http deepwiki https://mcp.deepwiki.com/mcp`.
로컬 스코프(고권한): `claude mcp add --scope local --transport stdio windows-mcp -- uvx windows-mcp serve`.

추가 보안 사실 셋: ① 원격 서버의 `url`/`headers`에서 Claude Code는 자격증명 변수(`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `AWS_BEARER_TOKEN_BEDROCK`, `HTTPS_PROXY`, `NPM_TOKEN` 등)를 **빈 값으로 읽어 확장을 거부한다**. ② v2.1.196부터 "A cloned repository can't approve its own servers." ③ MCP 도구 출력은 10,000 토큰에서 경고, 기본 25,000 토큰에서 절단(`MAX_MCP_OUTPUT_TOKENS`). ④ 보안 문서 원문: "Anthropic reviews connectors against its listing criteria before adding them to the Anthropic Directory, but does not security-audit or manage any MCP server."

> **※ 반론(MCP 전반)** — 브라우저 MCP는 페이지 내용이 그대로 컨텍스트에 들어오는 인젝션 채널이다. 이 프로젝트의 페이지는 본인 로컬 앱이므로 실질 위험은 낮지만, `--isolated --headless` + origin 제한을 기본값으로 두는 편이 안전하다. 또한 **Windows 네이티브에서 stdio 서버에 `cmd /c npx` 래퍼가 여전히 필요한지는 현행 문서에서 확인되지 않았다(미확인)** — 실패 시 첫 번째로 시도할 우회책이다.

---

### 5. 오픈소스 분광 라이브러리·애플리케이션 — 가져올 것과 거리를 둘 것

#### 5.1 허용적 라이선스(도입 또는 코드 차용 가능)

| 이름 | 최신판 / 날짜 | 라이선스 | 무엇을 빌릴 것인가 · ※주의 |
|---|---|---|---|
| **lmfit** | 1.3.4 / 2025-07-19 | **BSD-3-Clause**(PyPI) | `Parameters`/`ModelResult`/parameter hint 데이터 모델 — "모델 비교 표" UI의 검증된 골격. 1.3.4가 Doniach 공식 수정 + Bose/Fermi 라인셰이프 추가, 1.3.2가 NumPy 2 호환. ※ **GitHub는 라이선스를 "Other/NOASSERTION"으로 표시** — PyPI 표기와 불일치, LICENSE 파일 직접 확인 필요. ※ AIC/BIC·`conf_interval` 속성은 1차 문서로 확인하지 못함(미확인) |
| **pybaselines** | **1.2.1 / 2025-08-10 (현행 최신)** | **BSD-3-Clause** | **이미 핀되어 있고 업그레이드할 것이 없다.** 1.2.0에서 베이스라인 피팅이 thread-safe가 되어 **워커 스레드 실시간 프리뷰의 전제가 이미 충족**. 드롭다운에 추가할 후보: `lsrpls`/`pspline_lsrpls`, `brpls`/`pspline_brpls`, `peak_filling`. ※ 함수형 인터페이스는 legacy로 표시(2.0에서 제거 예정), `pentapy_solver` → `banded_solver` 전환 필요 |
| **WrightTools** | 3.6.4 / 2026-06-09 | **MIT** | **`from_Solis` 파서**가 이 프로젝트와 같은 Andor Solis ASCII를 읽는다 — `Date and Time`, `Exposure Time (secs)`(카운트율 정규화), `Grating Groove Density (l/mm)`(x축이 파장 `wm`인지 픽셀 `xindex`인지 결정), 첫 문자가 숫자인지로 헤더/데이터 분리, x값 반복 시 kinetic series로 판단해 `frame` 축 추가([_solis.py](https://github.com/wright-group/WrightTools/blob/master/WrightTools/data/_solis.py)). **현재 `sers_core/io.py`의 강건성 대조 기준으로 최적** |
| **jcamp** | 1.3.2 / 2026-07-15 | **MIT** | `jcamp_writefile()`로 JCAMP-DX 내보내기 — `.asc`가 헤더+x/y 표이므로 매핑이 단순하다. `raman_spectra/` 예제 폴더 포함. **JSON 프로버넌스의 표준 사이드카**로 활용 가능. ※ JCAMP 헤더 필드명(`##XUNITS=1/CM`, `##DATA TYPE=RAMAN SPECTRUM`)은 **일반 지식이며 스펙 문서로 확인하지 않았다(미확인)** |
| **ramanchada2** | 1.4.0 / 2026-07-27 | **MIT** | 활발(2026-09-17 푸시), EU Horizon 2020 952921 지원. `from_local_file`이 `spc, sp, spa, wdf, jdx, dx, txt, tsv, csv, spe, cha` 등을 처리 — **미래에 다른 장비 데이터를 받을 때의 리더 계층**. 하모나이제이션/캘리브레이션 도구. ※ `read_txt()`가 Andor `.asc` 헤더를 소화하는지 확인하지 못함(미확인) |
| **chemotools** | 0.4.4 / 2026-09-08 | **MIT** | scikit-learn 스타일 transformer(베이스라인·스무딩·정규화) — "전처리 파이프라인" 패널의 백엔드. ※ Raman 전용이 아님 |
| **sif_parser** | 0.3.6 / 2025-08-04 | **BSD-3-Clause** | Andor 원시 `.sif`를 `.asc` 옆에서 함께 열 수 있게 됨 |
| **specutils** | 2.4.0 / 2026-06-01 | **BSD-3-Clause** | `SpectralRegion` 추상화 — "명명된 파수 구간" 모델의 깔끔한 선례(천문학 도메인이므로 개념만) |
| **ixdat** | PyPI 0.3.0 / 2024-09-25 (저장소는 2026-09-10 활동) | **MIT** | **"전위로 색인된 스펙트럼 계열"의 가장 가까운 기존 Python 데이터 모델** — `SpectroECMeasurement`(`ECMeasurement` 상속) + `SpectrumSeries`, `calc_dOD`, `get_dOD_spectrum`, `track_wavelength`. ※ PyPI 릴리스가 2년 가까이 정체 |
| **SpectroElectroChem Suite** | v6.0.0 (2026) / 2026-09-01 푸시 | **MIT** | 전위 분해 Raman/SERS 행렬 + spectro-CV 동기화 — **워터폴 + CV 트레이스 동기 표시 UI 아이디어**. Zenodo DOI 10.5281/zenodo.21283231. ※ stars 0, GUI 툴킷/입력 포맷 미문서화 |
| **EC-SERS Analyzer (SERS-toolkit)** | 2026-09-09 푸시 | **MIT** | PySide6 + PyQtGraph 구조, ROI/피크 마커, **"recipes" 기반 재현성**(이 프로젝트의 JSON+SHA-256 프로버넌스와 자연스럽게 정합), AfterMath `.paax` 전기화학 임포트. ※ **stars 0, 매우 신생 — 코드 품질 감사 선행** |
| **SpectraGuru** | 2026-09-03 푸시 | **Apache-2.0** | **유일한 SERS 특화 Apache 라이선스 Python 웹 GUI.** Streamlit 기반, 논문 *Anal. Chem.* 2026, 98(15), 11186–11196, DOI 10.1021/acs.analchem.5c07799. 페이지 구조를 템플릿으로 차용 가능. ※ README에 기능 목록이 없어 **어떤 위젯이 구간 선택/베이스라인 프리뷰를 구현하는지 확인하지 못했다(미확인)**; README가 "currently under development" 명시 |
| **PyRamanGUI** | 마지막 커밋 2024-03-20 | **Apache-2.0** | dock 위젯 레이아웃(베이스라인·스무딩을 dock으로, 스펙트럼 선택 사이드바) — **Apache이므로 코드 복사 가능**. pybaselines를 이미 사용. ※ **유지보수 중단** |
| **NMRium / react-plot / ml-gsd / ml-spectra-processing** | NMRium 3.0.0 / 2026-09-14 등 | **MIT** | JS 경로를 택할 때만. NMRium은 NMR 전용이지만 **화학 웹 뷰어의 현재 최고 수준 아키텍처**(드래그 범위·적분·피크 피킹·베이스라인 UI). `ml-gsd`(Global Spectral Deconvolution), `ml-spectra-processing`은 클라이언트 측 즉시 프리뷰용 |
| **SpectroChemPy** | 0.12.8 / 2026-09-09 | **CeCILL-B**(BSD 유사) | LabSpec·WiRE 리더 보유. ※ IR/NMR 지향 대형 프레임워크, Andor 리더 없음, Python >=3.11 |

#### 5.2 거리를 둘 것(카피레프트·비상업·정체)

| 이름 | 라이선스 / 상태 | 판단 |
|---|---|---|
| orange-spectroscopy / Quasar | **GPL-3.0+** (0.9.3 / 2026-07-27, 활발) | **설계만 차용**. 코드 복사 시 프론트엔드 전체가 GPL. 별도 프로그램으로 CSV/JCAMP를 주고받는 것은 라이선스 중립 |
| HyperSpy / rosettasciio | **GPL-3.0(-or-later)** (2.4.0 / 0.14.0) | 동일. `SpanROI` **패턴만** 재구현 |
| Fityk | **GPL-2.0** (마지막 릴리스 2021-08-06) | UX 참고만 |
| rampy | **GPL-2.0** (0.6.4 / 2026-03-30) | 기능이 이미 프로젝트와 중복 |
| RamanMatch | **GPL-3.0** | 광물 식별 지향, 낮음 |
| ChemDoodle Web Components | **GPLv3 또는 유상 독점** | 배제 |
| JSpecView | **LGPL**, Java→JS 트랜스파일(JSmol 내부) | 통합 비용 과다 |
| OpenSpecy | **CC BY 4.0** (1.7.1 / 2026-06-30) | R/Shiny + plotly 참고용. **코드에 CC 라이선스를 적용한 비정상 사례**이므로 코드 재사용은 법적으로 모호 |
| `jcampconverter` (npm) | v10.x까지 MIT → **v11.0.0(2025-02-14)부터 `CC-BY-NC-SA-4.0`** | **비상업 전환 플래그.** 이 프로젝트는 `.asc`만 읽으므로 애초에 불필요 |
| **RamanSPy** | **BSD-3-Clause**이나 **마지막 커밋 2024-06-01** | **의존성으로 채택하지 말 것.** Spectrum/pipeline API 설계와 Zenodo 기반 데모 데이터셋(`wheat_lines()`, `adenine()`, `rruff()`)은 참고 가치 있음. Andor 로더 없음 |
| renishawWiRE / spc-spectra / specio / scikit-spectra | MIT / 미표기 / BSD3 / — | **전부 정체 또는 사망** |
| Spectragryph / Raman Tool Set / CrystalSleuth / RAMANMETRIX | 프리웨어 또는 상용 | 오픈소스 아님. RAMANMETRIX의 "선택 파수 범위를 회색 배경으로 반응형 표시 + 툴바 토글" UX만 참고([arXiv 2201.07586](https://arxiv.org/abs/2201.07586)) |

#### 5.3 EC-SERS 특수 영역 — 이 프로젝트가 앞서 있다

**중요한 발견(사실):** Stark tuning rate 추출(피크 중심 대 전위, cm⁻¹·V⁻¹ 기울기)에 특화된 오픈소스 도구는 **존재하지 않는다**. 문헌은 표준 워크플로(Lorentzian 피팅 → 중심 대 전위 → 기울기)를 확립했지만 코드를 공개하지 않는다 — 니트릴 종단 SAM에서 "62 ± 9 cm⁻¹·V⁻¹"([OSTI 2480867, 검색 스니펫](https://www.osti.gov/pages/biblio/2480867-sers-detection-vibrational-stark-effect-from-nitrile-terminated-sams-probe-electric-fields-diffuse-double-layer)), 4-mercaptobenzonitrile에서 C≡N ~5 cm⁻¹ 적색 이동([J. Phys. Chem. Lett. 2022, DOI 10.1021/acs.jpclett.2c01048](https://pubs.acs.org/doi/10.1021/acs.jpclett.2c01048)). GitHub에서 "Stark tuning"을 검색해도 관련 저장소가 없었다.

**함의(추론):** 프로젝트의 Stark 기울기 모듈은 OSS 생태계보다 앞서 있으므로, 가져올 것은 **알고리즘이 아니라 데이터 조직(ixdat)과 표시 방식(SpectroElectroChem Suite의 전위 분해 2-D 행렬/워터폴 + 동기 CV)** 이다.

**데이터 공백(미확인):** NIST의 "EC-SERS Spectral Database of Drug and Adulterant Compounds"가 존재하지만 은 스크린프린트 전극 기반 법과학 스펙트럼이고, 다중 전위 계열 포함 여부·파일 포맷·라이선스를 확인하지 못했다(data.gov / data.nist.gov 차단). **Au 전극 + 니트릴/알카인 리포터(C≡N, C≡C ~1900–2300 cm⁻¹)의 공개 전위 의존 SERS 데이터셋은 발견되지 않았다.** 따라서 UI 데모·테스트용으로는 **프로그램된 cm⁻¹/V 이동을 가진 합성 pseudo-Voigt 전위 계열**을 만드는 것이 현실적이다(추론).

---

## 실행 계획

각 항목은 저장소에 이미 존재하는 파일이나 계약에 묶여 있다.

### 0–2주 — 검증 가능한 첫걸음 7개

| # | 작업 | 저장소 내 앵커 | 완료 판정 |
|---|---|---|---|
| 1 | ~~코드 해시 입력 범위 확인~~ **완료(2026-09-18).** 대신 **해시 모듈 목록의 누락 방지 테스트** — `_source_identities()`와 `code_files`가 열거한 19개 파일 목록을 고정하고, 목록에 없는 새 엔진 모듈이 생기면 실패시킨다 | `sers_core/general_sers_support.py:40`, `sers_core/potential_response.py:1930` | 모듈을 추가·삭제하면 테스트가 실패, 목록을 갱신하면 통과 |
| 2 | **UI 무해성 회귀 테스트 추가** — `sers_local_gui/`·노트북만 수정한 상태에서 동일 입력 → 동일 코드 해시·동일 JSON 키 집합임을 고정 | 148개 pytest 스위트 | 신규 테스트가 통과하고, 엔진 파일을 건드리면 실패함을 함께 확인 |
| 3 | **marimo 0.24.0 → 0.24.2** | `SERS data analysis marimo.py`, optional dep 핀 | 3개 UI 표면 스모크 통과(런타임 변경 없음이 근거) |
| 4 | **`mo.mpl.interactive` 작업용 뷰 추가** — 출판 경로(`mo.image` PNG)는 **그대로 유지** | `sers_core/marimo_views.py` | 동일 Figure로 pan/zoom/hover 동작; PNG 경로 회귀 없음 |
| 5 | **`mo.ui.plotly` 스파이크** — `.ranges`로 파수 구간을 읽어 기존 구간 파라미터에 주입 | marimo 노트북의 `mo.ui.number`/`batch` 블록 | 드래그 → 구간 값이 코어 호출에 반영 |
| 6 | **1초 폴링 제거** — `mo.ui.refresh` → `mo.Thread` + `should_exit` + `mo.status.progress_bar` + `threading.Event` | 백그라운드 워커/취소 로직 | 셀 재실행 시 스레드가 스스로 정리됨 |
| 7 | **`.claude/skills/sers-design-system` 스켈레톤 + `scripts/check_palette.py` + PostToolUse 훅**, `.mcp.json`에 chrome-devtools + marimo 추가 | `DESIGN.md`(22개 토큰), `.claude/` | DESIGN.md에 없는 hex를 넣은 커밋이 훅에서 차단됨 |

### 1–2개월 — 방향 결정에 필요한 증거 수집

| # | 작업 | 근거 | 완료 판정 |
|---|---|---|---|
| 8 | **Tk에 `SpanSelector` 도입** — `FigureCanvasTkAgg` 위 구간 드래그 + 숫자 입력 위젯과 양방향 동기화 | matplotlib `widgets.py` | 13개 Tk 테스트 전원 통과 + 키보드만으로 동일 조작 가능 |
| 9 | **Shiny 단일 화면 프로토타입** — 스펙트럼 1장 + brush + `ExtendedTask` 피팅 + `_brand.yml` 토큰 | Shiny 1.8.0 / `test_server()` | **100개 스펙트럼 오버레이에서 브러시 왕복 지연 측정치 확보**(현재 벤치마크 부재) |
| 10 | **`.asc` 파서 강건성 대조** — WrightTools `_solis.py` 헤더 휴리스틱과 비교 | `sers_core/io.py` | 헤더 누락/kinetic series 케이스 테스트 추가 |
| 11 | **JCAMP-DX 내보내기 추가**(선택) | `jcamp` 1.3.2 (MIT) | 외부 뷰어에서 열림 + 프로버넌스 JSON에 사이드카 기록 |
| 12 | **ttkbootstrap 2.2.3 평가**(선택) | DESIGN.md "platform font fallback outside Windows" 부채 | 13개 Tk 테스트 회귀 + 대비비 4.5:1/3:1 실측 |
| 13 | **베이스라인 품질 지표 프로토타입** | IS Score, DOI 10.1021/acsomega.5c09870 | 베이스라인 패널에 숫자 1개 표시 |
| 14 | **Python 3.12 단일화 여부 결정** | 위 "3.11 유지 비용" 표 | 결정 문서화(Panel/pyqtgraph 가능 여부가 여기에 종속) |

### 3개월+ — 되돌리기 어려운 결정

| # | 작업 | 전제 |
|---|---|---|
| 15 | Shiny 또는 Panel 중 하나를 **정식 분석 프론트엔드**로 확정, 나머지 프로토타입 폐기 | #9의 지연 측정치 + #14의 Python 버전 결정 |
| 16 | **WCAG 2.2 AA 키보드 등가 제어 완성** — 모든 차트 상호작용에 숫자 입력·피크 테이블·1/10 cm⁻¹ 스텝 대응, `aria` 텍스트 요약 | 어떤 차트 라이브러리도 이를 대신해 주지 않는다는 조사 결론 |
| 17 | 웹 UI 확정 시 `mcp-accessibility-scanner` + `lighthouse_audit`를 검증 루프에 편입 | 웹 표면 존재 |
| 18 | Colab 경로를 **명시적 레거시/데모로 격하** — 유지하되 1급 프론트엔드로 취급하지 않음 | Colab 런타임이 ipywidgets 7.7.1/plotly 5.24.1을 고정하고 있음(아래 위험) |
| 19 | PySide6 + pyqtgraph는 **관망** — 네이티브 창·대량 스펙트럼·접근성이 동시에 하드 요구가 될 때만 착수 | Tk 30여 모듈 재작성 비용 |
| 20 | React/Plotly.js + FastAPI는 **보류** — 다중 사용자/웹 공유 요구가 생길 때 재평가 | A1 가정이 깨질 때 |

---

## 위험과 검증

### R1. 미확인 사실 — 보고서를 인용하기 전에 확인할 것

| 항목 | 상태 | 확인 방법 |
|---|---|---|
| 출판 익스포터 코드 해시의 입력 범위 | **미확인(최우선)** | 코드 직접 확인 + 재현 테스트 |
| `mo.mpl.interactive` 뷰어에서 matplotlib `SpanSelector` 콜백 발화 여부 | 미확인(문서 없음) | 로컬 스파이크 |
| marimo MCP 기본 포트 2718 | 미확인 | `marimo edit --help` |
| `marimo edit --mcp` 최소 버전 | 미확인 | `marimo edit --help` |
| marimo `get_cell_outputs`가 외부 클라이언트에 PNG 이미지를 반환하는지 | 미확인 | 실측 |
| Panel 1.9.4를 Python 3.11에서 설치 가능한지(bokeh 3.10 제약) | 추론·미확인 | 실제 pip/uv 해석 |
| Tk 창의 Windows UIA 트리 유용성 | 추론(회의적) | Windows-MCP `Snapshot`으로 실측 |
| Plotly.js 4.x의 포인트 수준 키보드 내비게이션 | 미확인(3자 주장 vs 열린 이슈) | 실측 |
| holoviz-mcp의 코드 실행 비활성 설정 키 | 미확인(문서 차단) | 저장소 설정 파일 확인 |
| Snyk/Koi/CSA 악성 스킬 통계 | **미확인(검색 스니펫만)** | 원문 재확인 후 인용 |
| Figma MCP 무료 티어 월 6회 제한 | 미확인(스니펫) | Figma 공식 페이지 |
| Highcharts/LightningChart/SciChart 가격 | 미확인(리셀러 스니펫) | 공식 상점 |
| Windows 네이티브에서 `cmd /c npx` 래퍼 필요 여부 | 미확인 | 실패 시 첫 우회책으로 시도 |
| SpectraGuru의 구체적 UI 컴포넌트 | 미확인(README에 기능 목록 없음) | 소스 직접 열람 |
| ramanchada2 `read_txt()`의 Andor `.asc` 처리 | 미확인 | 샘플 파일로 실측 |
| lmfit의 AIC/BIC·`conf_interval` API | 미확인(문서 차단) | 로컬 `help()` |

### R2. 출처 간 불일치 — 어느 쪽을 믿을 것인가

| 항목 | 불일치 | 더 신뢰할 출처 |
|---|---|---|
| Serena 라이선스 | README "GPL-3.0-or-later + SolidLSP MIT" vs PyPI "MIT" | **저장소 LICENSE 파일**(둘 다 2차) |
| lmfit 라이선스 | PyPI "BSD-3-Clause" vs GitHub "Other/NOASSERTION" | **저장소 LICENSE 파일** |
| pyqtgraph 라이선스 | PyPI/LICENSE.txt "MIT" vs GitHub 필드 "NOASSERTION" | **LICENSE.txt(MIT)** |
| customtkinter 라이선스 | PyPI `license` "Creative Commons Zero v1.0 Universal" vs 분류자 "MIT License" vs 저장소 MIT | **저장소 LICENSE**(불일치 자체가 채택 반대 근거) |
| Context7 인증 헤더 | README `Authorization: Bearer` vs npm 문서 `CONTEXT7_API_KEY:` | **README(1차)** |
| Windows-MCP Python 요구 | PyPI `>=3.12` vs README `3.13+` | **PyPI 메타데이터**(설치 시 실제 적용) |
| 스탠드얼론 스킬의 `paths:` 지원 | Skills 참조표는 지원 vs `.claude` 디렉터리 페이지는 미지원 | **Skills 참조표(더 구체적)**, 단 실측 필수 |
| GitHub Releases 페이지 요약의 연도 | NiceGUI 3.17.0을 "2024"로 표기하는 등 오류 | **PyPI 업로드 타임스탬프** |
| Vue 3.6 "출시" 주장 | 블로그는 출시, npm `latest`는 3.5.43(3.6.0-rc.1만 존재) | **npm 레지스트리** |
| Panel requires-python | PyPI 1.9.4 `>=3.10` vs `main` `>=3.12` | **설치 대상 버전의 메타데이터** |

### R3. 라이선스 함정 — 배포 시나리오에서 실제로 문제가 되는 것

- **GitNexus = `PolyForm-Noncommercial-1.0.0`.** 현재 사용 중인 도구 중 유일하게 **비상업 제한**이 붙어 있다. 학술 사용은 괜찮을 가능성이 크지만, 산학협력·수탁 분석 등 상업적 색채가 생기면 재검토가 필요하다.
- **PyQt6 = `GPL-3.0-only`**, PySide6 = `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`. 실행 파일 배포 시 **PySide6만 선택**한다.
- **Nuitka 4.2.1 = AGPL-3.0 + 런타임 예외**(2.8에서 전환, CLA 요구). 생성 바이너리에는 예외가 적용되지만 법무 검토 부담이 생긴다 → **PyInstaller 6.22.3(GPLv2-or-later + 특별 예외)의 `--onedir` + 코드 서명**이 실용적이다.
- **ttkthemes 3.3.0 = GPL-3.0-or-later** → Tk 테마 후보에서 제외. ttkbootstrap은 `MIT AND (Apache-2.0 OR BSD-2-Clause)`로 안전.
- **`jcampconverter` ≥ 11 = `CC-BY-NC-SA-4.0`** → 비상업 전용. 이 프로젝트에는 애초에 불필요.
- **OpenSpecy = CC BY 4.0** — 코드에 콘텐츠 라이선스를 적용한 사례이므로 코드 재사용 시 법적 모호성.
- **orange-spectroscopy / HyperSpy / Fityk / rampy = GPL** — 아이디어만, 코드는 절대 복사하지 않는다. 외부 프로그램으로 파일을 주고받는 것은 라이선스 중립.
- **Qt AI Services T&C** — `qt-development-skills` 사용 전 동의가 필요하다는 README 문구 존재.

### R4. 코드 해시·프로버넌스 계약 — **해소됨**

본문 다른 절에서 이 항목을 최우선 미확인 위험으로 지목했으나, **2026-09-18에 저장소 코드를 직접 읽어 해소했다(사실).** 코드 해시의 입력 범위는 두 곳 모두 **명시적으로 열거된 `sers_core` 엔진 모듈 파일**이며, UI 계층도 문서도 포함하지 않는다.

- `sers_core/general_sers_support.py`의 `_source_identities()`는 `io`, `preprocess`, `candidate_discovery`, `config`, `pipeline`, `fitters`, `models`, `nir_publication_recovery`, `nir_publication_recovery_decisions`, `nir_publication_recovery_metrics`, `nir_publication_recovery_rates`, 그리고 자기 자신 — 총 12개 모듈의 바이트를 `sha256`으로 해시한다.
- `sers_core/potential_response.py`의 `code_files`는 `potential_response.py`, `potential_response_types.py`, `spectral_projection.py`, `models.py`, `cc_mechanism.py`, `potential_response_observables.py`, `potential_response_inputs.py` 7개를 해시한다.
- `sers_core/general_sers_source.py`의 `PublicationSourceSnapshot`은 **측정 원자료 파일**의 다이제스트만 담는다. 저장소 코드가 아니다.

**결론(사실):** `sers_local_gui/`에 모듈을 추가하든, marimo 노트북을 고치든, Shiny·Panel 화면을 새로 만들든 코드 해시는 움직이지 않는다. **"그림을 개선했더니 그림을 저장할 수 없게 되는" 모순은 발생하지 않는다.** 실행 계획 #1·#2를 선행 조건으로 둘 이유도 사라졌다.

**다만 남는 실제 위험(추론) 두 가지:**
1. **엔진 모듈에 손을 대는 순간 계약이 발동한다.** 위 19개 파일 중 하나라도 UI 편의를 위해 수정하면(예: `pipeline.py`에 진행률 콜백 인자 추가, `models.py` 리팩터링) 해시가 바뀌고 기존 산출물의 재현 경로가 끊긴다. **새 UI는 반드시 이 파일들을 호출만 하고 수정하지 않아야 한다** — 이것이 가정 A4의 실질적 구속력이다.
2. **해시 목록이 하드코딩된 열거형이다.** 새 과학 모듈을 추가하면 누군가 목록에 넣어야 하고, 넣지 않으면 조용히 프로버넌스 공백이 생긴다. 목록을 검사하는 회귀 테스트가 있는지는 **확인하지 않았다(미확인)**.

### R5. 13개 Tk 테스트와 148개 스위트

권장 경로(선택지 0·1·2)는 **Tk 테스트를 대체하지 않고 보존**한다. 이는 장점이자 비용이다 — 새 표면을 추가하면 테스트 총량이 늘고, 코어 계약 변경 시 두 표면을 동시에 고쳐야 한다. **Shiny `test_server()`와 NiceGUI `user` 픽스처는 브라우저 없이 반응형 로직을 테스트하므로** 추가 부담이 가장 작고, Panel은 Playwright가 필요해 더 무겁다. Tk를 PySide6로 전면 교체하는 선택지 3에서만 13개 테스트가 전면 재작성된다.

### R6. Windows + Google Drive 제약

모든 Python 프레임워크는 로컬 프로세스로 실행되므로 Google Drive 동기화 폴더를 평범한 로컬 경로로 읽는다 — 이 점에서는 차이가 없다(추론). 차이는 렌더링 표면(브라우저 탭 / pywebview 창 / Flutter 창)뿐이다. 반면 **브라우저 내 Python(Pyodide/JupyterLite)은 부적합하다**: Pyodide는 `threading`/`multiprocessing`을 지원하지 않고("packages that use them will not work without a patch to disable it"), marimo WASM은 2 GB 메모리 상한과 `public/` 폴더 제약이 있으며, 로컬 폴더 선택은 **Chromium 계열에서만** 동작한다(Firefox/Safari는 Origin Private File System만 구현). PyInstaller 배포 시에는 **안티바이러스 오탐이 장기 미해결 문제**이므로(이슈 #8164, 전용 이슈 템플릿 존재) 코드 서명 + `--onedir` + UPX 미사용이 실무 완화책이다.

### R7. Colab 경로의 구조적 취약성

**핵심 사실:** Colab 기본 런타임(2026-09-04 Ubuntu 24.04, 2026-08-19 Python 3.13으로 갱신)은 여전히 `ipywidgets==7.7.1`, `widgetsnbextension==3.6.10`, `plotly==5.24.1`, `anywidget==0.9.21`, `numpy==2.1.3`, `scipy==1.16.3`을 싣는다([pip-freeze.txt](https://github.com/googlecolab/backend-info/blob/main/pip-freeze.txt)). 프로젝트의 레거시 GUI는 ipywidgets 8을 대상으로 한다. 따라서 매 세션마다 `pip install -U ipywidgets>=8` + 커스텀 위젯 매니저 활성화 + numpy 2.4/scipy 1.17로의 업그레이드가 필요하고, 이것이 `GUI_TROUBLESHOOTING.md`가 기록한 취약성의 정체다(추론). 미해결 이슈도 구조적이다 — `ipywidgets.Tab` 미동작([colabtools #3105](https://github.com/googlecolab/colabtools/issues/3105), 2022-09-28 개설, 유지보수자 응답 없음), plotly `FigureWidget` + anywidget 실패([plotly.py #5027](https://github.com/plotly/plotly.py/issues/5027), "P2 - considered for next cycle", 우회책은 plotly 5.24로 다운그레이드). **결론: Colab은 레거시/데모 채널로 격하하고 1급 프론트엔드로 승격하지 않는다.**

### R8. 캔버스 기반 차트의 WCAG 공백

2.3절에서 논증한 대로, WCAG 2.2 AA를 차트 라이브러리에 위임할 수 없다. ApexCharts가 수행한 10개 라이브러리 감사가 "only 4 ship any a11y semantics, and automated scanners caught zero"라고 보고하지만 **벤더 자체 감사이고 원문 페이지가 차단되어 어느 4개인지 확인할 수 없다(미확인)**. 실무적 귀결은 동일하다 — **키보드 등가 제어를 앱이 직접 제공**해야 하며, 이는 실행 항목 #16의 근거다. 또한 **데스크톱(Tk/Qt) 접근성을 감사할 MCP는 존재하지 않는다** — axe/Lighthouse 계열은 전부 웹 전용이다.

### R9. 에이전트 자산의 컨텍스트 비용

스킬·MCP를 늘리는 것 자체가 비용이다. chrome-devtools-mcp와 Playwright MCP를 동시에 켜면 도구가 약 100개 늘고, MCP 출력은 10,000 토큰에서 경고·25,000 토큰에서 절단된다. K-Dense 저장소는 165개 스킬을 담고 있으므로 **두 개만 선별 설치**해야 한다. `/plugin` Stats 탭이 스킬별 컨텍스트 비용과 사용 빈도를 보여주므로 **분기마다 정리하는 루틴**을 두는 것이 합리적이다(추론).

---

## 확인 질문

1. ~~출판 익스포터의 SHA-256 코드 해시는 어떤 파일 집합을 대상으로 하는가?~~ **질문 불필요 — 2026-09-18 저장소 확인으로 해소(R4 참조).** 명시적으로 열거된 엔진 모듈 19개뿐이며 UI·문서는 무관하다. 대신 남는 질문: **위 열거 목록에 새 모듈이 누락되지 않도록 강제하는 회귀 테스트가 있는가?**
2. ~~Python 3.11 지원을 계속 유지해야 하는가?~~ **Panel에 관한 한 질문 불필요 — 3.11에서 동작함이 확인되었다(1.6절 정정).** 남는 질문은 pyqtgraph 개발 라인과 scipy 1.18이 필요한가뿐이다.
3. **랩 PC 배포(실행 파일 전달)가 실제 계획인가, 아니면 본인 워크스테이션 전용인가?** 전자라면 GitNexus의 PolyForm-Noncommercial과 PySide6/PyQt6 선택이 즉시 중요해지고, 후자라면 GPL 도구(Quasar 등)를 직접 써도 무방하다.
4. **"에이전트와 함께 UI를 유지보수한다"의 가중치는 얼마인가?** 높다면 1st-party 스킬(holoviz-skills)과 MCP(holoviz-mcp)를 갖춘 Panel이 Shiny의 matplotlib brush 이점을 상쇄할 수 있다.
5. **Colab 경로를 계속 지원해야 하는 외부 요구(공동연구자, 교육)가 있는가?** 없다면 R7의 유지 비용을 즉시 제거할 수 있다.
