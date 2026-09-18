# SERS marimo

`SERS marimo.cmd`를 더블클릭하면 로컬 브라우저에서 시작합니다. 서버가 실행 중인 창을 닫거나 Ctrl+C로 종료합니다.

The researcher-facing A/B/C task guide is [USER_WORKFLOW.md](USER_WORKFLOW.md):
peak analysis, descriptive SPOT summaries and reviewed observed potential response.
It distinguishes ordinary frozen-result saving from additional publication-review
calculations and explains the guided form and current-review approval boundaries.

## 설치와 실행

프로젝트 폴더에서 처음 한 번:

```powershell
python -m venv --system-site-packages .venv-marimo
.\.venv-marimo\Scripts\python.exe -m pip install -r requirements-marimo.txt
& "./SERS marimo.cmd"
```

노트북 셀과 Python 코드를 편집하려면:

```powershell
.\.venv-marimo\Scripts\python.exe -m marimo edit "SERS data analysis marimo.py"
```

`.venv-marimo`에 marimo를 설치합니다. 기존 Tk/Jupyter 런타임의 패키지를 변경하지 않습니다. 기존 패키지를 공유하지 않는 환경이 필요하면 `--system-site-packages` 없이 생성한 뒤 같은 requirements 파일을 설치할 수 있습니다.

## 분석 순서

1. In workspace A, enter the local ASC source, search range and background.
   Submit **설정 적용 · 자료 불러오기**, inspect the admission ledger, then use
   **선택한 코호트 적용** and **2 · 선택 코호트에서 후보 탐색**. Workspace B
   shares intake and cohort selection but does not require candidate discovery.
   The default source comes from `SERS_DATA_ROOT`, or the project's `Data`
   directory when the environment variable is absent.
2. 표의 체크박스로 피크를 선택합니다. 겹친 후보는 **선택한 후보를 하나의 다중 피크 영역으로 묶기**로 묶은 뒤 영역을 지정합니다. 수동 영역도 지정할 수 있습니다.
3. **모델 적격성 평가** 후 영역마다 적격 모델을 명시적으로 확정합니다. 수치적 이유로 적격 모델이 없으면 **반복 피팅 · {region_id}**로 같은 범위와 후보를 유지한 채 최대 6라운드까지 재평가할 수 있습니다. 기본 자동 평가는 3라운드이며, 반복 복구는 범위·전처리·원본 배열·판정 기준을 바꾸거나 모델을 자동 확정하지 않습니다. 기존 범위 확장은 별도의 선택지로 남습니다. **반복 피팅 이력 JSON 저장**으로 실제 이력을 내려받을 수 있습니다. 상세 조건은 `docs/ITERATIVE_FIT_RECOVERY.md`를 참고하세요.

   설정 폼의 **선별 시작점 수**(기본 2)와 **선별 평가 한도**(기본 1200)는 선별 단계의 계산량 설정입니다. 과학적 판정 기준이 아니며 분석 이력과 평가 해시에 기록됩니다.
4. **최종 분석 실행**으로 기존 staged 피팅 및 공분산 기반 기울기 분석을 실행합니다.
5. 영역·그림·spot·전위를 선택해 피팅, 잔차, 전위 변화와 M1–M4 출판 검토 그림을 봅니다. **분석 결과 저장** 또는 **출판 패키지 저장**에는 각각 새로운 폴더를 지정합니다.

자료 탐색·모델 평가·최종 피팅·내보내기는 명시적인 버튼으로 시작합니다. 1초 상태 갱신은 분석을 다시 실행하지 않습니다. 취소는 계산이 다음 취소 확인 지점에 도달하면 완료됩니다. 작업이 끝난 뒤 재실행할 수 있으며 초기화하면 이전 작업의 늦은 결과가 화면에 복구되지 않습니다.

## 현재 자료로 시작하기

The following is historical measured-data UI evidence, not a fresh numerical
regression run for the current UX change:

- 폴더: `D:/Google/KAIST/_CCM/SERS/NIR/20260826/Au/CPA/SPOTA1`
- ASC 9개, 전위 −0.40~+0.40 V, 탐색 및 공통 피팅 영역 1960~2060 cm⁻¹.
- 발견된 후보 3개를 체크하고 하나의 영역으로 묶어 모델 평가를 진행했습니다.

전체 NIR 상위 폴더에는 서로 다른 날짜와 시료가 들어 있습니다. 같은 실험의 폴더를 지정하면 선택한 기록과 전위를 확인하기 쉽습니다. 이 검증은 한 spot의 프로그램 동작 검증이며 최적 모델이나 과학적 결론의 확정을 뜻하지 않습니다.

탐색 범위는 전체 native 스펙트럼에서 검출한 후보의 중심을 기준으로 표시 대상을 제한합니다. 원본 배열은 잘라 저장하지 않으며, 포함·제외 후보와 원래 탐색 범위는 분석 이력에 남습니다. 자료가 공통으로 포함하지 않는 범위는 거부합니다.

모델이나 영역을 변경하면 이전 최종 결과와 저장 참조는 해제됩니다. 새 선택으로 최종 분석을 다시 실행해야 저장할 수 있습니다.

## 현재 세션과 공유하는 동작

- `StagedExplorerController`, native ASC 입력 및 `run_analysis_on_records`를 그대로 사용합니다.
- 기존 후보 검출, 모델 적격성, 자유 center 피팅, 전체 공분산과 기울기 계산을 변경하지 않습니다.
- 기존 `AnalysisGalleryRegistry`의 최신 그림을 표시합니다.
- 출판 내보내기는 `export_stark_publication_result`의 `characterize` 경로를 사용합니다. frozen protocol, raw hash, source table, figure 및 민감도 결과는 기존 exporter의 계약을 따릅니다.
- 측정값과 조건부 피팅 불확도를 실험 재현성이나 메커니즘 검증으로 표시하지 않습니다. 검증 근거가 없는 항목은 기존 상태와 누락 사유를 유지합니다.

분석 도중 공용 엔진 코드를 수정하면 출판 내보내기가 코드 해시 변경을 감지해 저장을 거부할 수 있습니다. 코드 수정이 끝난 뒤 서버를 다시 시작하고 분석을 재실행하세요. 검증용 고정 사본과 출판 산출물의 위치는 검증 기록에 남겼습니다.

The three workspaces reuse the staged, descriptive SPOT and observed-profile
adapters. Calibrated CC, CPA and UV/Vis retain their separate existing contracts.
Marimo does not import another Python process's live memory; select the same
source path explicitly when moving from Tk or Jupyter.

## 구현 근거

[marimo 저장소](https://github.com/marimo-team/marimo), [공식 상태 API](https://docs.marimo.io/api/state/), [공식 표 API](https://docs.marimo.io/api/inputs/table/), [공식 폼 API](https://docs.marimo.io/api/inputs/form/).

검증 기록: `artifacts/marimo-20260908/verification.md`.
