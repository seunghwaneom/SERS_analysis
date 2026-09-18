# SERS Panel 콘솔

브라우저에서 도는 분석 표면이다. **staged NIR 경로와 선택적
potential-response 경로가 모두 배선되어 있다.** 자료 불러오기부터 후보 검토,
영역 지정, 모델 평가·확정, 최종 분석, 결과 그림, 내보내기까지 노트북과 같은
순서로 동작한다. 이 콘솔이 이전의 노트북 표면을 대체했고, Tk 데스크톱은 그대로
동작한다.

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
| `sers_panel/app.py` | 콘솔 셸: 머리말, 상태줄, 취소·리셋, 오류 알림 |
| `sers_panel/sections/source.py` | 1단계: 자료 경로·탐색 범위 폼, 후보 탐색, 원본 미리보기 |
| `sers_panel/sections/candidates.py` | 2단계: 후보 표, 영역 지정, 여유 범위, 수동 영역 |
| `sers_panel/sections/models.py` | 3단계: 적격성 평가, 영역별 확정·반복 피팅·범위 확장 |
| `sers_panel/sections/results.py` | 4·5단계: 최종 분석, 결과 그림, 내보내기 |
| `sers_panel/sections/potential.py` | 선택 경로: potential-response 설정·검토·실행·부트스트랩·내보내기 |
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
| 1 · 자료 불러오기 / 후보 탐색 | 설정 폼을 제출했을 것 |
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

**승인은 제출된 스냅숏으로만 전달된다.** 제출한 뒤 승인 체크박스를 켜는 것으로는
실행이 열리지 않는다. 그 체크박스가 가리키던 검토가 이미 교체되었을 수 있기
때문이다. 승인하려면 다시 제출해야 한다.

**부트스트랩 모델은 교집합으로 제시한다.** 한 group에만 적합된 모델은 전체
집합에 대해 부트스트랩할 수 없으므로, 모든 group에 적합된 모델만 고른 뒤 설정에
선언된 모델로 다시 좁힌다. 양의 정수 replicate 수와 그 목록 안의 모델이 있어야
검증 버튼이 열린다.

| 동작 | 활성화 조건 |
| --- | --- |
| source 검토 / 후보 탐색 | 폼을 제출했고 source가 있을 것 |
| run (explicit confirmed bands) | 검토와 설정이 있고, 제출된 스냅숏이 승인일 것 |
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
.\.venv-panel\Scripts\python.exe -m pytest tests/test_panel_staged.py tests/test_panel_potential.py tests/test_panel_app.py tests/test_panel_contrast.py tests/test_design_palette.py
```

다섯 파일 모두 브라우저 없이 돈다. 셸을 실제 `SessionWorkflow`에 붙여 만들고,
서비스 중인 세션과 같은 갱신 경로로 구동한다. 대비는 토큰 값에서 계산하므로
어디서든 실행된다.
