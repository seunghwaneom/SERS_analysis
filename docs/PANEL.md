# SERS Panel 콘솔

SERS Panel은 하나의 항상 보이는 여섯 단계 페이지에서 native ASC 자료를
검토하고 저장하는 브라우저 표면이다. 분석 상태와 수치 규칙은
`sers_core.session_workflow.SessionWorkflow`가 소유하며, Panel은 공개된 상태를
표시하고 모든 동작을 그 워크플로에 위임한다.

연구자용 순서는 [USER_WORKFLOW.md](USER_WORKFLOW.md)에 정리되어 있다.

## 실행

저장소 루트에서 다음을 실행한다.

```powershell
.\.venv-panel\Scripts\python.exe "SERS data analysis panel.py"
```

또는 `SERS panel.cmd`를 사용한다. 기본 주소는 `http://127.0.0.1:5006`이다.
포트는 `--port 5010`처럼 지정할 수 있다. 공백이 있는 루트 실행 파일은
`panel serve`에 넘기지 말고 위의 직접 실행 경로를 사용한다.

## 한 페이지의 여섯 단계

페이지 상단의 진행선은 이미 공개된 워크플로 상태만 요약한다. 진행선을
클릭하거나 보는 일은 설정, 탐색, 피팅, 승인 또는 저장을 실행하지 않는다.

| 단계 | 화면의 제어와 결과 |
| --- | --- |
| 1 · 자료·코호트 | 서버 로컬 ASC 파일/폴더 경로 또는 파일 브라우저를 사용한다. 브라우저에서 현재 열린 폴더는 `이 폴더 사용`으로 경로 칸에 넣는다. 설정을 적용해 admission ledger를 확인하고, 필요하면 제외 ledger를 인정한 뒤 하나의 cohort를 적용한다. |
| 2 · 배경 제거·SPOT 평균 | cohort가 적용되면 후보 탐색 전에도 같은 배경 보정 결과의 개별 기록과 선택 SPOT 평균을 본다. 원 강도와 끝점 표시 방식은 표시 전용이다. SPOT 선택, 평균 그림, PNG/PDF/SVG/CSV/처리기록 아카이브 다운로드를 제공한다. 후보가 탐색된 뒤에는 같은 보정 그림에 후보 표지가 추가된다. |
| 3 · 후보·영역 | 후보 탐색을 실행하고 후보 표에서 피팅 영역을 지정한다. 이미 영역에 포함된 후보는 다시 선택할 수 없으며, 겹치는 제안은 거절하거나 `한 영역으로 묶기`로 합친다. 수동 범위와 여유 범위도 이 단계에 있다. |
| 4 · 모델 피팅·결과 검토 | 영역별 모델 평가와 명시적 모델 확정 후 최종 분석을 실행한다. 갤러리, 기록별 성분 결과, 실패 ledger 및 A 결과·근거 검토를 확인한다. |
| 5 · 전위별 정리 (+ 선택 joint 피팅) | 확정된 A 결과를 전위별 표와 그림으로 정리한다. 이 기본 화면은 다시 피팅하거나 C 작업을 시작하지 않는다. 필요한 경우에만 확인된 A 영역으로 joint 피팅을 시작해 같은 원자료의 C 검토, 역할 행 편집, 설정 적용, 승인 및 실행을 진행한다. |
| 6 · 그림·데이터 승인·저장 | A 그림과 정확한 CSV를 준비하고, 새 저장 폴더를 포함해 승인한 뒤 패키지를 저장한다. joint 결과가 있을 때만 별도의 C 그림·데이터 승인·저장 lane이 보인다. |

A 결과 또는 source/cohort/region/model 같은 상위 입력이 바뀌면 그 입력에
의존하는 결과와 승인 상태는 워크플로가 폐기한다. 저장은 기존 폴더를 덮어쓰지
않으며, 현재 승인된 준비 바이트만 쓴다.

## 구조

| 경로 | 역할 |
| --- | --- |
| `sers_panel/app.py` | 콘솔 셸, 상태줄, 수동 진행선, 여섯 단계 조립 |
| `sers_panel/state.py` | `SessionWorkflow` 하나와 공개 상태 폴링 |
| `sers_panel/sections/source.py` | 자료 경로, ledger, cohort, 후보 탐색 |
| `sers_panel/sections/summary.py` | 배경 제거 미리보기와 SPOT 평균 |
| `sers_panel/sections/candidates.py` | 후보 및 피팅 영역 선택 |
| `sers_panel/sections/models.py` | 모델 비교와 명시적 확정 |
| `sers_panel/sections/results.py` | A 최종 결과, 검토, 그림과 저장 |
| `sers_panel/sections/potential.py` | 전위별 A 정리와 선택 joint C lane |

Panel은 워커의 private snapshot을 읽지 않는다. 워커 결과는
`SessionWorkflow.poll()`을 거쳐 공개된 뒤에만 화면에 반영된다.

## 검증

```powershell
.\.venv-panel\Scripts\python.exe -m pytest -q tests/test_panel_workspaces.py tests/test_panel_app.py
uvx ruff check sers_panel/app.py docs/PANEL.md docs/USER_WORKFLOW.md tests/test_panel_workspaces.py tests/test_panel_app.py
```
