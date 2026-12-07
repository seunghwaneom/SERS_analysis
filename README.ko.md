# SERS 분석 (SERS analysis)

> **언어 / Language:** [English (README.md)](README.md) | **한국어**

단계별 Raman/SERS 피크 분석, 전위 의존 스펙트럼 비교, 독립 UV/Vis 워크플로를 위한 연구용 소프트웨어입니다. 이 프로젝트는 원시 측정 폴더를 읽어 각 레코드에 원본 및 품질 관리(QC) 메타데이터를 유지하고, 분석가의 명시적 결정을 지원하며, 최종 스펙트럼 피팅을 실제 측정된 파수(wavenumber) 좌표 위에서 평가합니다.

명령줄 인터페이스(CLI)와 통합 **Panel 브라우저 콘솔**(`sers_panel`)은 `sers_core`의 분석 코드를 공유합니다. Panel 콘솔(`SERS data analysis panel.py` 또는 `SERS data analysis local.py --gui`)이 현재 유일한 활성 대화형 UI이며, 기존 Tk 데스크톱 UI(`sers_local_gui`, `--gui --legacy-tk`로 선택 실행)와 ipywidgets 노트북 탐색기(`sers_core/explorer_redesign.py`)는 하위 호환성을 위한 동결 레거시 레이어로 유지됩니다. 코드와 CLI에 등장하는 `nir` 명칭은 Raman/SERS 경로의 역사적 모달리티 레이블일 뿐, 해당 데이터셋의 여기 파장(excitation wavelength)을 확정하지 않습니다. 선택 사항인 관측 전위 반응(observed-potential-response) 분석과 보정된 CC(calibrated-CC) 분석은 각각 고유한 입력·보정·해석 계약을 따릅니다.

이 문서는 [`01946d54`](https://github.com/seunghwaneom/SERS_analysis/tree/01946d54b884950331934b3348aaa8b7e6d1187c) (2026-12-07) 시점의 소스를 기준으로 작성되었습니다. 아래에 적힌 의존성 버전은 최신 업스트림 릴리스 목록이 아니라 저장소에 고정(pin)된 버전입니다. 세부 프로토콜과 과거 설계 결정은 해당 문서에 링크되어 있습니다.

## 목차

- [분석 워크플로](#분석-워크플로)
- [설치 및 진입점](#설치-및-진입점)
- [코드 구조](#코드-구조)
- [과학적 및 수치적 계약](#과학적-및-수치적-계약)
- [논문 및 방법론 참고문헌](#논문-및-방법론-참고문헌)
- [오픈소스 의존성 및 출처 표기](#오픈소스-의존성-및-출처-표기)
- [개발 및 코드 탐색 도구](#개발-및-코드-탐색-도구)
- [검증 및 재현성](#검증-및-재현성)
- [문서 지도](#문서-지도)

## 분석 워크플로

Panel 콘솔은 단일 데이터셋에 대해 여섯 단계를 순차적으로 제공합니다. 각 결정의 출처와 레코드 식별자는 워크플로 전반에 걸쳐 계속 보존됩니다. 실제 화면 제어는 [USER_WORKFLOW.md](docs/USER_WORKFLOW.md)에서, 현재 staged-v2 피팅 정책은 [FIT_WARNINGS.md](docs/FIT_WARNINGS.md)에서 확인할 수 있습니다.

| 단계 | 주요 작업 | 확인할 결과 |
| --- | --- | --- |
| 1. 자료 및 코호트 (Source and cohort) | 파일/폴더를 선택하고(서버 로컬 파일 브라우저, `Default folder` 기본 폴더 설정, 또는 `.asc`가 없을 때 선택적 `.sif` 변환 포함; [SIF_TO_ASC.md](docs/SIF_TO_ASC.md)), 입력 및 전처리 설정을 적용한 뒤 포함·제외 레코드(서브-10 mV 언더스코어 소수 전위 및 `OCV` 상위 폴더 표식 포함)를 검토하고 코호트를 선택하거나 저장된 아카이브를 불러옵니다(`Replot / compare saved data`). | 원본 파일 식별자, 메타데이터 충돌, 제외 사유, 관측 스펙트럼 범위. |
| 2. 배경 제거 및 SPOT 요약 (Background and SPOT summary) | 배경이 보정된 개별 레코드와 기술적(descriptive) SPOT 평균을 확인합니다. 동일 SPOT/조건 내부의 반복 측정을 먼저 평균한 뒤 각 SPOT 평균에 동일한 가중치를 부여합니다. | 베이스라인 거동, 기여 SPOT 목록, SPOT 간 표본 표준편차(SD). 화면 표시용 평균은 피팅 입력 레코드를 대체하지 않습니다. |
| 3. 후보 및 영역 (Candidates and regions) | 지지(support)를 갖춘 피크 후보를 탐색하고, 피크를 선택하여 후보 기반 또는 수동 경계 전용(`Add a manual range (no candidates)`) 피팅 영역을 생성합니다. | 후보 검출 비율, 영역 범위, 겹침 여부, 비교할 모델 후보군. |
| 4. 모델 평가 및 최종 피팅 (Model assessment and final fit) | 네 가지 선형(line-profile) 모델군(`pseudo_voigt`, `asymmetric_pseudo_voigt`, `generalized_gaussian`, `uniform_lorentzian`)의 유한 해를 병렬로 비교하고, 필요 시 탐색 예산을 늘리거나 무작위 시작점 재시도(`Retry random starts`)를 실행하며, 성분 슬롯 이름(`Apply peak names`)을 지정하고 모델을 명시적으로 확정한 뒤 최종 분석을 실행합니다. 필요 시 독립 플롯 아카이브(`Save fitted data`)를 내보냅니다. | 네이티브 그리드 피팅, 최소 카이제곱 해, AICc 권장 결과, 잔차, 파라미터 경계 접촉, 중심 사용 허용(center-permission) 진단, 기술적 REML/GLS 다중 SPOT 요약, 공분산 및 경고. |
| 5. 전위 의존 결과 (Potential-dependent results) | 피팅된 피크 위치와 기타 스펙트럼 물리량을 검토합니다. 필요 시 별도로 검토되는 joint 전위 반응(potential-response) 경로를 실행합니다. | 선언된 추정량, 전위 범위, 불확도 산출 상태, 모델 가정에 대한 결과의 민감도. |
| 6. 검토 및 저장 (Review and save) | 그림과 데이터를 준비·검토한 뒤 해당 보고서 또는 승인된 내보내기 패키지를 저장합니다. | 결과 식별자, 설정, 원본 이력(provenance), 매니페스트, 정확히 내보내진 수치. |

**Multiple datasets(여러 자료)** 모드에서는 4단계에서 비교 결과를 저장하고 5단계에서 결과를 조회하며, 6단계는 사용하지 않습니다. 또한 Panel 셸은 독립적인 병렬 브라우저 세션(**New analysis window / 새 분석 창**)과, 재피팅 없이 불러온 코호트·결과·분석가 검토 상태를 유지한 채 화면 및 플롯 모듈을 다시 불러오는 비파괴적 UI 새로고침(**Update / refresh / 업데이트 · 새로고침**, [live_update.py](sers_panel/live_update.py))을 지원합니다.

**현재 모델 정책.** `best_finite_native_chi2_aicc/v2`는 동일한 네이티브 관측값, 마스크, 잡음 추정치 위에서 `K = 1…N` 범위에 대해 네 모델군을 모두 평가하고([ADAPTIVE_PEAK_SEARCH.md](docs/ADAPTIVE_PEAK_SEARCH.md)), 유한(finite) 피팅 결과를 검토 가능하도록 유지하며, 비교 가능한 유한 AICc 값 중 권장 모델을 제시하되 최적화·잔차·베이스라인·식별 가능성 경고를 그대로 보존합니다. 권장(recommendation)은 과학적 승인(acceptance)이 아닙니다. CLI의 자동 확정 경로에는 추가 경고 게이트가 있으며, 분석가의 명시적 결정은 워크플로의 핵심 요소입니다.

**추가 탐색 (Extra search).** 모델 결정을 내리기 전 단계에서 Panel의 **Search further / 같은 조건으로 더 탐색** 또는 CLI의 `--extra-search FACTOR` (`FACTOR >= 2`)를 사용할 수 있습니다. 이는 동일한 미확정 계획에 대해 시작점 수와 시작점당 평가 횟수를 늘려 재평가하고 이전 평가와의 비교 결과를 보존합니다. 모델을 임의로 선택하거나 원본 레코드·영역을 바꾸지는 않습니다. 두 예산을 각각 2배로 늘리면 탐색 계산량은 약 4배가 됩니다. [ITERATIVE_FIT_RECOVERY.md](docs/ITERATIVE_FIT_RECOVERY.md)에 설명된 3–6라운드 반복 재시도는 과거 방식이며 현재 staged-v2의 탐색 동작이 아닙니다.

추가 분석 경로들은 목적과 경계가 의도적으로 분리되어 있습니다:

| 경로 | 목적 및 경계 | 구현 / 안내 문서 |
| --- | --- | --- |
| Multiple datasets (다중 코호트 비교) | 각 코호트를 독립적으로 실행하고, 분자별 공통 창(common window)을 산출하며, 저장된 단일 피팅 아카이브([fitted_result_store.py](sers_core/fitted_result_store.py))와 비교 저장소([multicohort_store.py](sers_core/multicohort_store.py))를 혼합 재현하고, 영역/피크 대응 및 선택적 공유 Au 0 mV 스펙트럼 베이스라인 차감(전극 기준 추론 없음)을 명시적으로 설정하며, DFT 스케일 CN 로컬 파수 및 반응 요약([cn_local_correction.py](sers_core/cn_local_correction.py))을 OCV/비전기화학 참조와 분리해 표시합니다. | [multicohort.py](sers_core/multicohort.py), [MULTICOHORT.md](docs/MULTICOHORT.md). |
| Andor SIF 변환 | 폴더 트리에 `.asc`가 전혀 없을 때 선택적으로 `.sif`를 2열 `.asc`로 변환하며(`sers-sif-to-asc` 또는 자동 폴백), SHA-256 이력을 보존하고 교정축 단위(`nm` vs. `raman`)를 검증합니다. | [sif_to_asc.py](sers_core/sif_to_asc.py), [SIF_TO_ASC.md](docs/SIF_TO_ASC.md). |
| 탐색적 적응형 피크 탐색 (Exploratory adaptive peak search) | 광폭/다성분 선형 탐색, 블록 부트스트랩 안정성, 잔류 배경 민감도 분석을 위한 별도 탐색 API로, staged 모델 결정을 변경하지 않습니다. | [adaptive_peak_search.py](sers_core/adaptive_peak_search.py), [ADAPTIVE_PEAK_SEARCH.md](docs/ADAPTIVE_PEAK_SEARCH.md). |
| 독립 CPA 밴드 분석 | 각 네이티브 레코드마다 배경과 민감도 근거를 포함해 경험적 성분을 독립 피팅합니다. 사후 분기 추적(branch tracking)은 공유 형태 전역 피팅이 아닙니다. | [cpa_band.py](sers_core/cpa_band.py), [CPA_BAND_COMPARISON.md](docs/CPA_BAND_COMPARISON.md). |
| 보정된 CC 비교 | 독립적으로 제공된 양(+)의 기기 가우시안 선폭을 사용해 선언된 CC 쌍을 S-free, E-ratio, F-dark 모델로 비교합니다. | [cc_mechanism.py](sers_core/cc_mechanism.py), [CC_MECHANISM_COMPARISON.md](docs/CC_MECHANISM_COMPARISON.md). |
| 관측 전위 반응 (Observed potential response) | 검토된 원시 스펙트럼에서 재분배, 중심 이동 반응, 선폭 반응을 결합 비교하며 명시적으로 검토된 2176 역할을 포함합니다. 알 수 없는 기기 보정은 미상으로 남습니다. | [potential_response_workflow.py](sers_core/potential_response_workflow.py), [POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md). |
| 밴드 기술량 및 민감도 | 동결된 프로토콜 하에서 유한 창 관측량과 통제된 배경/형태/식별 가능성 시험을 평가합니다. | [band_observables.py](sers_core/band_observables.py), [protocols](docs/protocols/). |
| UV/Vis | 파장 기반 스펙트럼을 불러와 전용 요약 및 플롯을 생성합니다. | [uvvis.py](sers_core/uvvis.py). |

독립 CPA API는 계속 사용할 수 있습니다. 현재 기본 staged-v2 파이프라인은 거부된 전역 피팅을 자동으로 CPA로 재실행하지 않습니다. 오래된 문서에서 해당 동작을 언급한 부분은 이전 정책 및 과거 독립 결과 호환성에 관한 내용입니다.

## 설치 및 진입점

아래 예시는 저장소 체크아웃 루트에서 실행합니다. 패키징 설정([pyproject.toml](pyproject.toml))은 **Python 3.13 이상**을 요구합니다. 이 조건을 충족하는 인터프리터를 사용하세요. 마이그레이션 문서에 남아 있는 Python 3.11/3.12 호환성 메모는 이전 환경에 대한 기록이며 현재 설치 보장이 아닙니다.

### Windows 활성 Panel 콘솔 및 기본 CLI 환경

```powershell
python --version
python -m venv .venv-panel
.\.venv-panel\Scripts\python.exe -m pip install -r requirements-panel-lock.txt
& "./SERS panel.cmd" --port 5006
.\.venv-panel\Scripts\python.exe "SERS data analysis local.py" --help
.\.venv-panel\Scripts\python.exe "SERS data analysis local.py" --gui  # Panel 실행
```

가상환경의 인터프리터를 명시적으로 호출하면 어느 Python 환경에서 분석이 실행되는지 혼동을 피할 수 있습니다. Panel 콘솔의 기본 표시 언어는 영어이며, 한국어 UI는 `--lang ko` 또는 `SERS_UI_LANGUAGE=ko`로 선택할 수 있습니다:

```powershell
& "./SERS panel.cmd" --port 5006 --lang ko
```

언어 설정은 화면 표시 문구만 바꾸며 레코드 식별자, 수치 결과, 내보내는 과학적 값은 변경하지 않습니다. 브라우저 폴더 선택기는 Panel 서버가 실행 중인 머신의 경로를 선택합니다. 자세한 내용은 [PANEL.md](docs/PANEL.md)에 있습니다. 헤드리스 CLI 실행에는 [requirements-lock.txt](requirements-lock.txt)만 필요하며, 동결된 레거시 Tk GUI(`--gui --legacy-tk`)에는 Tcl/Tk 지원이 추가로 필요합니다. Andor `.sif` 파일 읽기(`sers-sif-to-asc` 또는 `.asc` 없는 폴더의 자동 `.sif` 폴백)에는 선택적 `sif` 추가 의존성이 필요합니다:

```powershell
.\.venv-panel\Scripts\python.exe -m pip install "sif_parser>=0.3.6,<0.4"
# 또는 editable 패키지 설치 시:
python -m pip install -e ".[sif]"
```

### uv 기반 패키징 실행

패키지 경로에는 기본 스택, Panel 스택 및 명시적 `pandas` 의존성이 포함됩니다. [uv](https://docs.astral.sh/uv/)가 설치된 체크아웃 루트에서 다음을 실행합니다:

```powershell
uv sync --locked
uv run --locked sers-panel
```

개발 환경 및 테스트 실행용 설치:

```powershell
uv sync --locked --group dev
uv run --locked python -m pytest -q
```

위는 실행 방법 안내이며, 이 문서 업데이트를 위해 전체 테스트 스위트를 다시 실행했다는 뜻은 아닙니다.

### 의존성 매니페스트

| 파일 | 의미 |
| --- | --- |
| [requirements.txt](requirements.txt) | 기본 요구 사항(대부분 버전 범위 지정, `pybaselines`는 정확 버전 고정). |
| [requirements-lock.txt](requirements-lock.txt) | 나열된 8개 기본 의존성의 정확 버전 고정 목록. 전이 의존성은 `pip`가 해석합니다. |
| [requirements-panel.txt](requirements-panel.txt) | 기본 요구 사항에 Panel 및 HoloViews를 추가한 목록. |
| [requirements-panel-lock.txt](requirements-panel-lock.txt) | 기본 고정 목록에 Panel/HoloViews/Bokeh/Param의 정확 버전을 추가한 목록(전체 전이 잠금 파일은 아님). |
| [pyproject.toml](pyproject.toml) | 패키지 메타데이터, Python 버전 요구, 기본/Panel/pandas 의존성, 선택적 `[sif]` extra, `sers-panel` 및 `sers-sif-to-asc` 진입점, Hatchling 빌드 백엔드, pytest 개발 그룹 정의. |
| [uv.lock](uv.lock) | 패키징된 프로젝트의 전체 해석 의존성 그래프. `pip` 요구사항 고정 목록과는 잠금 수준이 다릅니다. |

### CLI 및 Python API

`"SERS data analysis local.py" --help`가 전체 옵션 레퍼런스입니다. staged 경로는 명시적 소스, 후보 탐색, 저장된 계획(plan), 모델 결정 및 보고서 생성을 지원합니다. 예를 들어 후보를 탐색하고 검토용 계획을 저장하려면 다음과 같이 실행합니다:

```powershell
.\.venv-panel\Scripts\python.exe "SERS data analysis local.py" `
  --base-dir "D:\SERS\acquisition" `
  --analysis-type nir `
  --discover-only `
  --write-analysis-plan "D:\SERS\plans\discovery.json"
```

(헤드리스 CLI 전용 [requirements-lock.txt](requirements-lock.txt)만 설치한 경우에는 `.\.venv\Scripts\python.exe`를 사용하세요.)

주요 옵션으로는 `--data-root`, `--acquisition-profile`(기본값 `nir-cn-iarpls-v3`, 기존 `nir-cn-stable-v2` 및 `nir-cn-v1` 사용 가능), `--analysis-plan`, `--report-output`, `--frozen-protocol`, `--normalization`, `--minimum-relative-prominence`, `--baseline-method {iarpls,arpls,endpoint}`, `--extra-search`, `--voltage-solver`(기본값 `dense-exact`), `--covariance-conditioning`(기본값 `column-scaled`), `--noise-model`(기본값 `roi-first-diff-mad`), `--width-parametrization` 등이 있습니다. `--extra-search`를 사용하려면 기존 `--analysis-plan`과 별도의 새 `--write-analysis-plan` 경로가 필요합니다(제약 사항은 [FIT_WARNINGS.md](docs/FIT_WARNINGS.md) 참고).

기본값 `--normalization none`은 강도 정규화를 비활성화합니다. Despiking, 끝점 평탄화(endpoint leveling), 베이스라인 보정은 별도 설정이므로 `normalization=none`이 모든 전처리 비활성화를 뜻하지는 않습니다.

CPA 편의 API는 `sers_core.cpa_band.run_cpa_band_analysis(records, output_dir)`이며, 입력으로 `SpectralRecord` 객체를 받습니다(CLI 플래그가 아닙니다). 관측 전위 반응 경로는 `--task potential_response`, 데이터 소스 및 `--potential-review-output`으로 시작하며, 실행 전 [POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md)에 정의된 명시적 검토 설정이 필요합니다.

## 코드 구조

### 저장소 구성 지도

| 경로 | 담당 역할 |
| --- | --- |
| [SERS data analysis local.py](SERS%20data%20analysis%20local.py) | CLI 파서, 모달리티/작업 분기, 계획 해석, GUI/Tk 진입점. |
| [SERS data analysis panel.py](SERS%20data%20analysis%20panel.py), [SERS panel.cmd](SERS%20panel.cmd) | 브라우저 콘솔 진입점 및 Windows 실행기. |
| [sers_core/](sers_core/) | 데이터 계약, 전처리, 수치 해석, 워크플로, 근거, 플롯, 내보내기. 일부 노트북/UI 호환 헬퍼 포함. |
| [sers_local_gui/](sers_local_gui/) | Tk 컨트롤러/상태, 프레임, 작업별 검토 화면, 데스크톱 그림 처리. |
| [sers_panel/](sers_panel/) | Panel 앱 셸, 세션 상태, 6단계 섹션, 표시 문구, 테마. |
| [config/acquisition_profiles/](config/acquisition_profiles/) | 버전 관리된 측정/분석 프로파일 설정(`nir-cn-iarpls-v3.json`, `nir-cn-stable-v2.json`). |
| [scripts/](scripts/) | 명시적 검증, 비교, 솔버, 밴드 기술량 연구 실행 스크립트. |
| [tests/](tests/) | 단위, 계약, 회귀, UI 상태, 수치, 내보내기 테스트 및 제한된 테스트 픽스처. |
| [docs/](docs/) | 사용자 가이드, 과학적 계약, 설계 결정, 과거 리뷰 및 동결된 연구 프로토콜. |
| [SERS data analysis.ipynb](SERS%20data%20analysis.ipynb), [SERS data analysis local.ipynb](SERS%20data%20analysis%20local.ipynb), [SERS UV Vis.ipynb](SERS%20UV%20Vis.ipynb) | 노트북 진입점 및 초기 노트북 워크플로. 제거된 marimo UI는 별도의 과거 기록입니다. |

### 핵심 레코드, 전처리 및 단계별 피팅

| 모듈 | 주요 객체 / 진입점 | 담당 역할 |
| --- | --- | --- |
| [types.py](sers_core/types.py), [config.py](sers_core/config.py), [run_spec.py](sers_core/run_spec.py), [scenarios.py](sers_core/scenarios.py) | `SpectralRecord`, `AnalysisConfig`, `AnalysisPlanDraft`, `ResolvedAnalysisPlan`, 결과 타입, 실행 명세 | 스펙트럼 및 설정 표현, 레코드 식별자·후보/영역 결정·모델 선택·재현 가능한 실행 계획 검증 및 직렬화. |
| [io.py](sers_core/io.py), [reference_records.py](sers_core/reference_records.py), [sif_to_asc.py](sers_core/sif_to_asc.py), [sif_auto.py](sers_core/sif_auto.py), [folder_defaults.py](sers_core/folder_defaults.py) | `load_spectral_record`, `load_spectral_data`, admission ledger, `sers-sif-to-asc` | 측정 파일 및 파일명/푸터 메타데이터 읽기(서브-10 mV 언더스코어 소수 및 `OCV` 상위 폴더 표식 포함), 축 이력을 유지한 `.sif` 변환, 저장 기본 폴더 관리, 제외 사유 보존, 인가 전위와 참조 레코드 구분. |
| [preprocess.py](sers_core/preprocess.py), [discovery_background.py](sers_core/discovery_background.py) | `despike_spectrum`, `ProjectBaselineProvider`, `als_baseline`, `arpls_baseline` | 감사 기록이 남는 despiking, 끝점 평탄화, 베이스라인 추정, 정규화, 잡음 추정; 요청/유효 설정과 provider 이력 보존. |
| [candidate_discovery.py](sers_core/candidate_discovery.py), [fit_window_review.py](sers_core/fit_window_review.py) | 후보 탐색 및 영역 지지 근거 | 후보 밴드 검출, 지지(support) 정보 보존, 피팅 전 영역 검토. 탐색 결정은 최종 피팅 승인과 분리됩니다. |
| [pipeline.py](sers_core/pipeline.py) | `run_analysis`, `run_analysis_on_records` | 입력 준비, 대안 탐색·평가, 명시적 계획 결정 적용, 네이티브 그리드 최종 결과 조립. |
| [models.py](sers_core/models.py), [fitters.py](sers_core/fitters.py), [assessment_parallel.py](sers_core/assessment_parallel.py), [random_refit.py](sers_core/random_refit.py), [center_permissions.py](sers_core/center_permissions.py) | `StagedRegionFitter`, `build_voltage_matrices`, `assess_region_models` | 네 가지 선형 모델군(`pseudo_voigt`, `asymmetric_pseudo_voigt`, `generalized_gaussian`, `uniform_lorentzian`) 평가, 병렬 유계 다중 시작점 최적화 및 무작위 재시도, 전압 행렬 내 선형(shape) 공유, 모델 비교, 중심 사용 허용 및 공분산/진단 근거 보존. |
| [background_projection.py](sers_core/background_projection.py), [spectral_projection.py](sers_core/spectral_projection.py) | 선형 사영(projection) 기본 연산 | 호출 분석이 정의한 제약 조건 하에서 선형 배경/진폭 항을 비선형 스펙트럼 파라미터와 분리. |
| [analysis.py](sers_core/analysis.py) | `compute_correlated_slope_inference` | 피크 피팅 후 이용 가능하고 적합한 경우 중심 공분산을 사용해 전위 기울기 추정. |
| [extra_search.py](sers_core/extra_search.py) | 고정 계획 재평가 지원 | 과학적 입력 계획을 바꾸지 않고 최적화 예산을 늘려 이전/신규 모델별 근거 비교. |
| [spot_summary.py](sers_core/spot_summary.py), [spot_combination.py](sers_core/spot_combination.py) | `summarize_spots`, `build_spot_mean_figure`, `export_spot_summary` | 기술적 SPOT 요약 생성. 명시적 레코드 결합은 별도의 선택 작업이며, 화면에 표시된 평균이 자동으로 피팅 입력이 되지는 않습니다. |

### 특수 분석 및 근거 모듈

| 모듈 / 계열 | 담당 역할 및 해석 범위 |
| --- | --- |
| [cpa_band.py](sers_core/cpa_band.py), [cpa_band_reporting.py](sers_core/cpa_band_reporting.py) | 레코드별 독립 밴드 모델, 동시 다항식 배경, 성분 수/형태 비교, 분기 추적 및 민감도 보고서. 성분은 경험적(empirical) 성분으로 유지됩니다. |
| [cpa_batch_evidence.py](sers_core/cpa_batch_evidence.py), [cpa_batch_cache.py](sers_core/cpa_batch_cache.py), [cpa_checkpoint.py](sers_core/cpa_checkpoint.py), [cpa_statistics.py](sers_core/cpa_statistics.py) | 배치 근거, 캐시 식별자, 재개 가능한 체크포인트 단위 및 범위 한정 통계. `_cpa_*` 모듈은 내부 검증, I/O, 식별자 및 집계를 구현합니다. |
| [cc_mechanism.py](sers_core/cc_mechanism.py), [cc_mechanism_reporting.py](sers_core/cc_mechanism_reporting.py) | 기기 보정 Voigt 프로파일과 명시적 nuisance 성분을 사용해 선언된 단일 CC 쌍에 대한 조건부 S-free / E-ratio / F-dark 비교를 수행합니다. |
| [potential_response_inputs.py](sers_core/potential_response_inputs.py), [potential_response_workflow.py](sers_core/potential_response_workflow.py), [potential_response.py](sers_core/potential_response.py), [potential_response_types.py](sers_core/potential_response_types.py) | 원시 입력 검토, 역할/설정 확정, 결합 관측 프로파일 모델 피팅 및 상태/결과 계약. R, S, RS, R_W, RS_W, E3 모델이 서로 다른 가정 하에서 재분배·이동·선폭 거동을 비교합니다. |
| [potential_response_observables.py](sers_core/potential_response_observables.py), [potential_response_uncertainty.py](sers_core/potential_response_uncertainty.py), [potential_response_validation.py](sers_core/potential_response_validation.py) | 유한 창 관측량, 정합(registration), 모델 조건부 분해, 불확도/리샘플링 및 명시적 합성/복원 검증. |
| [multicohort.py](sers_core/multicohort.py), [multicohort_types.py](sers_core/multicohort_types.py), [multicohort_workflow.py](sers_core/multicohort_workflow.py), [multicohort_summary.py](sers_core/multicohort_summary.py), [multicohort_store.py](sers_core/multicohort_store.py), [fitted_result_store.py](sers_core/fitted_result_store.py), [comparison_plotting.py](sers_core/comparison_plotting.py), [comparison_response_plotting.py](sers_core/comparison_response_plotting.py), [cn_local_correction.py](sers_core/cn_local_correction.py), [region_alignment.py](sers_core/region_alignment.py), [named_peak_shift_plotting.py](sers_core/named_peak_shift_plotting.py), [component_trajectory_plotting.py](sers_core/component_trajectory_plotting.py) | 코호트 독립 실행, 분자별 공통 창 감사, 기술량 재사영, 저장된 단일 피팅/비교 아카이브 재현, DFT 스케일 CN 로컬 파수 추정, 지정 피크 이동/궤적 플롯 및 비교 그림 생성. 코호트들을 하나의 공통 피팅으로 합치지 않습니다. |
| [adaptive_peak_search.py](sers_core/adaptive_peak_search.py), [adaptive_peak_workflow.py](sers_core/adaptive_peak_workflow.py), [adaptive_peak_stability.py](sers_core/adaptive_peak_stability.py) | 광폭/다성분 피크 탐색, 블록 부트스트랩 안정성 및 잔류 배경 민감도(`none` / `constant` / `linear`)를 위한 탐색 API로, staged 모델 승인과 분리됩니다. |
| [band_observables.py](sers_core/band_observables.py), [band_observables_cli.py](sers_core/band_observables_cli.py) | 네이티브 그리드 면적, 유한 창·임계값 기반 도심(centroid), 2차 모멘트, 국소 정점(local-apex) 추정치 및 선언된 불확도 계산. |
| [background_sensitivity.py](sers_core/background_sensitivity.py), [shape_sensitivity.py](sers_core/shape_sensitivity.py), [shape_identifiability.py](sers_core/shape_identifiability.py) 및 관련 CLI/보고 모듈 | 동결 입력 기반 배경/형태 민감도 시험 및 중심/형태 식별 가능성 주입-복원(injection-recovery) 테스트. 연구 프로토콜이 무작정 자동 보정으로 승격되지 않습니다. |
| [publication_estimands.py](sers_core/publication_estimands.py), [publication_inference.py](sers_core/publication_inference.py), [publication_aggregation.py](sers_core/publication_aggregation.py), [publication_metadata.py](sers_core/publication_metadata.py) | 목표 물리량, 추정량, 가중치, 단위, 신뢰구간 및 집계 범위를 명시적으로 보존합니다. |
| [general_sers_publication.py](sers_core/general_sers_publication.py), `general_sers_corpus*`, [general_sers_validation.py](sers_core/general_sers_validation.py) | 확정된 staged 최종 피팅 결과를 출판 근거로 사영하고 제한된 합성/검증 코퍼스를 평가합니다. 근거 사영은 최종 결과를 수치적으로 재피팅하지 않습니다. |
| [nir_publication_protocol.py](sers_core/nir_publication_protocol.py), [nir_publication_fitting.py](sers_core/nir_publication_fitting.py) 외 `nir_publication_*` 모듈 | 별도의 프로토콜/아카이브, 피팅 변형, 벤치마크, 실측 데이터, 복원, 물리량 및 플롯 계층. 일부 아카이브 비교는 의도적으로 legacy-v1 피팅 정책을 유지합니다. |
| [stark_publication_run.py](sers_core/stark_publication_run.py), [stark_hierarchy.py](sers_core/stark_hierarchy.py) 외 `stark_*` 모듈 | 전위 기울기 이력, 스펙트럼/구간 벤치마크, 계층 및 추세 진단, 출판용 그림. `stark`라는 모듈 이름이 곧바로 전기장 보정(calibration)을 제공하지는 않습니다. |
| [uvvis.py](sers_core/uvvis.py) | UV/Vis 경로를 위한 별도의 파장 도메인 레코드, 요약 및 플롯. |

### 사용자 인터페이스, 결과 상태 및 저장

| 계층 | 주요 파일 | 분석과의 관계 |
| --- | --- | --- |
| CLI | [SERS data analysis local.py](SERS%20data%20analysis%20local.py) | `build_parser`, `resolve_staged_nir_request`, `run_from_args`가 검증된 작업 설정과 계획을 핵심 경로로 전달하며, `--gui`는 기본적으로 Panel을 실행합니다(`--legacy-tk`는 동결된 Tk 실행). |
| Panel (활성 UI) | [sers_panel/app.py](sers_panel/app.py), [state.py](sers_panel/state.py), [sections/](sers_panel/sections/), [display.py](sers_panel/display.py), [theme.py](sers_panel/theme.py), [live_update.py](sers_panel/live_update.py), [plot_cache.py](sers_panel/plot_cache.py), [saved_fit_state.py](sers_panel/saved_fit_state.py), [spot_selection.py](sers_panel/spot_selection.py), [folder_preferences.py](sers_panel/folder_preferences.py) | `SessionState`가 [SessionWorkflow](sers_core/session_workflow.py)를 감쌉니다. 입력, 요약, 후보, 모델, 결과, 폴더 갤러리, 저장 피팅 비교·재현, 전위 반응, 라이브 UI 새로고침, 다중 데이터셋 제어를 제공하는 유일한 활성 대화형 UI입니다. 워커 완료 결과는 소유 스레드(owner-thread) 상태 처리를 통해서만 게시됩니다. |
| Tk (동결 레거시) | [sers_local_gui/app.py](sers_local_gui/app.py), [state.py](sers_local_gui/state.py), [frames.py](sers_local_gui/frames.py), `analysis_*`, `publication_review*` | `--gui --legacy-tk` 하위 호환성을 위해 유지되는 동결된 레거시 데스크톱 UI. |
| 노트북 호환 (동결 레거시) | [explorer_redesign.py](sers_core/explorer_redesign.py), [staged_views.py](sers_core/staged_views.py), [gui.py](sers_core/gui.py) | 위젯 비의존 staged 뷰/컨트롤러 헬퍼는 `staged_views.py`에 있으며, `explorer_redesign.py`는 노트북용 동결 레거시 호환 레이어입니다. |
| 보고서 및 그림 | [reporting.py](sers_core/reporting.py), [plotting.py](sers_core/plotting.py), [chart_theme.py](sers_core/chart_theme.py), [gallery_rendering.py](sers_core/gallery_rendering.py) 및 작업별 보고/플롯 모듈 | 해당 결과 객체로부터 결과, 잔차, 비교 그림, 표, 매니페스트를 렌더링합니다. |
| 검토 완료 내보내기 | [reviewed_a_publication.py](sers_core/reviewed_a_publication.py), [frozen_export.py](sers_core/frozen_export.py), [publication_provenance.py](sers_core/publication_provenance.py), [potential_response_reporting.py](sers_core/potential_response_reporting.py) | 근거, 준비 상태, 승인을 특정 결과 식별자에 바인딩합니다. 일반 보고서와 검토된 A/전위 패키지는 서로 다른 검증·출판 규칙을 갖습니다. |
| 기록 및 재현 | [recording.py](sers_core/recording.py), [multicohort_store.py](sers_core/multicohort_store.py), [fitted_result_store.py](sers_core/fitted_result_store.py) | 세션/노트북을 기록하고 단일 피팅 또는 비교 근거를 저장합니다. 저장 아카이브 재현은 원본 ASC 파일을 다시 열지 않고 보존된 배열을 사용합니다. |

staged 경로를 따라가며 읽을 때는 `types.py` / `config.py` → `pipeline.py` → `preprocess.py` → `models.py` / `fitters.py` → `analysis.py` → 해당 보고 모듈 순서가 유용합니다. Panel 동작은 해당 `sections/` 파일에서 출발해 `SessionState`를 거쳐 `SessionWorkflow`로 따라가며, Tk 동작은 `AnalysisController`와 작업별 뷰에서 시작합니다.

## 과학적 및 수치적 계약

### 네이티브 좌표와 기록된 전처리

최종 staged 피팅은 취득된 원본 파수 좌표를 유지하고, 기록된 전처리 계획이 생성한 강도값을 사용합니다. 기본값 `--normalization none`은 강도 스케일을 보존하지만 despiking과 전체 범위 끝점 평탄화(endpoint leveling)는 별도로 기본 활성화되어 있으며, 선택한 베이스라인 역시 추정·차감됩니다. 따라서 "네이티브 그리드"를 "아무 처리도 하지 않은 원시 강도"로 해석하지 말고 항상 저장된 설정을 확인해야 합니다.

베이스라인 provider는 불규칙한 파수축에서 내부 균일 그리드를 사용해 베이스라인을 추정한 뒤 원래 좌표로 되돌려 매핑할 수 있습니다. 화면 표시용 보간(interpolation)과 SPOT 평균은 최종 피팅 표본을 대체하지 않습니다. 선택적 전위 반응 경로는 별도의 계약을 따릅니다: 별도로 검토된 원시 스펙트럼에서 출발해 스펙트럼 모델과 배경을 동시에 결합 추정합니다.

### 형태 공유 및 기울기 추론

각 staged 전압 행렬(voltage matrix) 내부에서 성분 선폭, 가우시안/로렌치안 혼합비, 선택적 비대칭도는 레코드 간 공유되며 높이와 중심은 레코드별로 추정됩니다. 이는 해당 행렬 내부의 제약일 뿐 모든 SPOT, 금속 또는 코호트가 하나의 형태를 공유해야 한다는 뜻이 아닙니다. 형태 공유 피팅은 선형 중심 궤적을 보상하거나 후속 전위 기울기를 강제하지 않습니다.

전위 기울기는 스펙트럼 피팅 이후에 추정됩니다. 선택한 추론 방식이 허용할 때 공유 피팅의 중심 공분산을 사용하며, 공분산을 사용할 수 없거나 안전하지 않은 경우 임의로 신뢰구간을 만들어 대체하지 않습니다. 관측되는 물리량은 다음과 같으며,

$$m_U = \frac{d\widetilde{\nu}}{dU},$$

단위는 cm⁻¹ V⁻¹입니다. 이는 자동으로 전기장 정규화 Stark 튜닝 속도(tuning rate)나 국소 결합 힘 상수(force constant) 미분값을 의미하지 않습니다.

### 프로파일 및 관측량 정의

| 물리량 / 구현 | 유지해야 할 정의 |
| --- | --- |
| `models.pseudo_voigt` | 높이 기준 가우시안/로렌치안 혼합 함수. 수치 파라미터 `sigma`는 가우시안 sigma와 로렌치안 gamma로 사용되며 공통 성분 FWHM이 아닙니다. |
| `models.asymmetric_pseudo_voigt` | staged 모델에서 프로젝트가 정의한 비대칭 프로파일. 위치 파라미터를 전체 포락선 정점(apex)이나 도심(centroid)으로 임의 대체해서는 안 됩니다. |
| `models.generalized_gaussian` | 정확한 `fwhm_cm1`과 `[2, 8]` 범위의 `power`로 매개화된 높이 정규화 대칭 초가우시안(super-Gaussian) (`power = 2`는 가우시안이며 `power`가 클수록 정점이 평평해짐). `center_cm1`은 대칭 모델의 최대점이며 화학적 귀속(assignment)이 아닙니다. |
| `models.uniform_lorentzian` | 정확한 `fwhm_cm1`과 `[0, 10]` 범위의 `ratio`(균일 분포 반폭 / 로렌치안 HWHM; `ratio = 0`은 로렌치안)로 매개화된 높이 정규화 균일–로렌치안 합성곱. 로렌치안 꼬리가 남으므로 무한 지지 구간 평균(mean)은 정의되지 않습니다. |
| `models.observed_pseudo_voigt_unit_area` | 공통 FWHM과 전축 단위 면적(분할 반폭 정규화 포함)을 갖는 별도 명명 프로파일. 계수는 성분 면적을 나타냅니다. |
| 보정된 CC Voigt 프로파일 | 가우시안 기기 선폭 확장과 로렌치안 선폭이 각각 명시적 의미를 가지며, 보정된 CC 비교에는 적절한 기기 선폭이 필요합니다. |
| `cn_local_correction` (DFT 스케일 CN 로컬 추정) | 명시적으로 선택된 저장 피크(`PhCCCN`, `PhCN`, `CCPhCN`)에 분자별 상수 DFT 스케일 인자를 적용한 값. 직접 관측된 밴드가 아니라 DFT 도출 추정치로 제시되며, 기술적 SPOT 간 또는 반복 SD에는 스케일 인자/모델 불확도가 포함되지 않습니다. |
| 유한 창 도심 / 면적 | 정확한 창, 배경 및 적분/임계값 규칙에 의해 정의됩니다. 도심(centroid)은 피팅된 중심, 정합 이동량 또는 전역 최대값이 아닙니다. |
| 경험적 성분 / 2176 역할 | 모델 또는 검토 레이블일 뿐 특정 분자 종, 흡착 자리, 시아나이드 귀속 또는 Fermi 공명 메커니즘을 입증하지 않습니다. |

프로파일 수식은 [models.py](sers_core/models.py)에 구현되어 있습니다. 일반적인 pseudo-Voigt 논문 인용이 특정 문헌의 근사식을 그대로 복사했다는 근거가 되지는 않습니다.

### 반복, 비교 및 해석

SPOT 화면 요약은 각 SPOT/조건 내부의 반복 측정을 먼저 평균한 뒤 SPOT 평균을 동일 가중치로 취급합니다. 그 산포는 SEM이나 독립 전극 신뢰구간이 아니라 SPOT 간 표본 SD입니다. 단일 전극 위 여러 SPOT의 측정이 독립적으로 제조된 여러 전극 간의 재현성을 입증하지는 않습니다.

다중 데이터셋 비교에서는 각 코호트를 독립적으로 유지하며, OCV 및 비전기화학 참조를 인가 0 V와 분리합니다. 공통 창 재사영(common-window reprojection)은 코호트를 합치거나 몰래 재피팅하지 않고 선언된 기술적 창만 바꿉니다. 모델 선택, 수치적 수렴, 파라미터 식별 가능성, 불확도 보정, 실험적 재현성, 메커니즘 규명은 각각 별개의 결론입니다.

## 논문 및 방법론 참고문헌

아래 분류는 코드·프로젝트 가이드에 이미 기록된 **명시적 출처(recorded sources)**와 구현된 방법을 설명하기 위해 제시한 **방법론적 기초(method foundations)**를 구분합니다. 방법론적 기초 항목은 개발 당시 저자가 해당 논문을 직접 참고했음을 단정하지 않으며, 어떤 참고문헌도 구현의 정확성이나 경험적 피크 귀속의 유일성을 보증하지 않습니다.

### 코드 또는 프로젝트 가이드에 명시적으로 기록된 논문

**R1 — Despiking.** Whitaker, D. A.; Hayes, K. (2018).
*A simple algorithm for despiking Raman spectra*.
**Chemometrics and Intelligent Laboratory Systems 179**, 82–84.
[DOI: 10.1016/j.chemolab.2018.06.009](https://doi.org/10.1016/j.chemolab.2018.06.009).

[preprocess.py](sers_core/preprocess.py)의 `despike_spectrum`은 1차 차분 modified-Z-score 검출에 이 논문을 명시적으로 인용합니다. 이 프로젝트는 여기에 반대쪽 에지, 폭, 부호, 숄더/모호성 검사 및 제안·보정·거부 표본에 대한 감사 기록을 추가했습니다. 따라서 추가 판정 규칙이 포함된 변형 구현이며 원문 그대로의 재현을 주장하지 않습니다.

**R2 — arPLS 베이스라인.** Baek, S.-J.; Park, A.; Ahn, Y.-J.; Choo, J. (2015).
*Baseline correction using asymmetrically reweighted penalized least squares
smoothing*. **Analyst 140**, 250–257.
[DOI: 10.1039/C4AN01061B](https://doi.org/10.1039/C4AN01061B).

[preprocess.py](sers_core/preprocess.py)의 `arpls_baseline`은 음의 잔차 통계를 이용한 반복 벌칙 최소제곱(penalized least squares) 베이스라인 추정에 이 논문을 명시적으로 인용합니다. 자체 함수와 외부 `pybaselines` provider는 서로 다른 구현 경로입니다. provider 수렴성과 출력 안정성 진단은 프로젝트 프로토콜에 문서화되어 있으며, 논문 알고리즘과의 일치가 모든 스펙트럼에 대한 과학적 베이스라인 타당성을 보장하지는 않습니다.

**R3 — 은(Ag) 표면 페닐아세틸렌.** Lee, T. W.; Kim, K.; Kim, M. S. (1992).
*Raman spectroscopy of phenylacetylene adsorbed on silver surfaces*.
**Journal of Molecular Structure 274**, 59–73.
[DOI: 10.1016/0022-2860(92)80146-9](https://doi.org/10.1016/0022-2860(92)80146-9).

[POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md)의 문헌 경계 절에서 중첩된 알카인(alkyne) 밴드와 경쟁 해석의 맥락으로 기록된 논문입니다. 현재의 2176 cm⁻¹ 밴드를 귀속하거나 고정 중심 또는 정확히 3개의 흡착 자리를 정당화하지 않습니다. 가이드는 면적비 제약을 변형 적용으로 명시하며, 인용된 강도비가 피크 높이비나 적분 면적비로 확립된 것은 아님을 밝히고 있습니다.

**R4 — 서로 다른 전극에서의 알카인 결합.** Feilchenfeld, H.; Weaver, M. J.
(1989). *Binding of alkynes to silver, gold, and underpotential deposited silver
electrodes as deduced by surface-enhanced Raman spectroscopy*.
**The Journal of Physical Chemistry 93**, 4276–4282.
[DOI: 10.1021/j100347a072](https://doi.org/10.1021/j100347a072).

마찬가지로 [POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md)에 기록되어 있으며, 기질 의존적 알카인 SERS 및 고파수 추가 밴드 해석의 배경 문헌입니다. 기기 보정 자료나 현재 데이터셋의 2176 cm⁻¹ 특징에 대한 유일한 화학적 귀속이 아닙니다.

### 구현된 수치 기법의 방법론적 기초

| ID / 기법 | 참고문헌 | 코드와의 연결 |
| --- | --- | --- |
| M1 — Savitzky–Golay | Savitzky, A.; Golay, M. J. E. (1964). *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*. **Analytical Chemistry 36**, 1627–1639. [10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047). | [preprocess.py](sers_core/preprocess.py)와 [fitters.py](sers_core/fitters.py)의 배경 마스킹 및 시드/진단 처리용 `scipy.signal.savgol_filter` 호출. 최종 피팅이 평활화된 표시 스펙트럼 위에서 수행됨을 뜻하지는 않습니다. |
| M2 — AIC | Akaike, H. (1974). *A new look at the statistical model identification*. **IEEE Transactions on Automatic Control 19**, 716–723. [10.1109/TAC.1974.1100705](https://doi.org/10.1109/TAC.1974.1100705). | [fitters.py](sers_core/fitters.py)의 `estimated_noise_information_criteria` 및 관련 헬퍼의 우도 기반 모델 비교. 점수를 비교하려면 데이터와 우도 정의가 비교 가능해야 합니다. |
| M3 — AICc | Hurvich, C. M.; Tsai, C.-L. (1989). *Regression and time series model selection in small samples*. **Biometrika 76**, 297–307. [10.1093/biomet/76.2.297](https://doi.org/10.1093/biomet/76.2.297). | 피팅 지표 헬퍼 및 특수 CC/전위 모델의 유한 표본 보정. 제약 비선형 피팅에서의 사용은 기준 선택이지 엄밀한 유한 표본 비편향성 증명이 아닙니다. |
| M4 — BIC | Schwarz, G. (1978). *Estimating the Dimension of a Model*. **The Annals of Statistics 6**, 461–464. [10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136). | 파라미터 수 및 로그 표본 크기 벌점. 모델 검토는 AICc/BIC 불일치를 함께 기록하며, 프로젝트 고유 경고 임계값은 이 문헌에서 제공된 것이 아닙니다. |
| M5 — 분리가능 비선형 최소제곱 / 변수 사영 | Golub, G. H.; Pereyra, V. (1973). *The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate*. **SIAM Journal on Numerical Analysis 10**, 413–432. [10.1137/0710036](https://doi.org/10.1137/0710036). | [cc_mechanism.py](sers_core/cc_mechanism.py), [potential_response.py](sers_core/potential_response.py) 및 사영 헬퍼에서 선형 진폭/배경을 비선형 스펙트럼 파라미터와 분리. 제약·벌칙·잡음 프로파일 변형에는 자체 진단이 필요합니다. |

선택적 `pybaselines` 알고리즘의 추가 업스트림 문헌은 [AsLS](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.asls.html), [iarPLS](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.iarpls.html), [rolling-ball](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.rolling_ball.html), [SNIP](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.snip.html) 공식 문서에 있습니다. 자주 인용되는 Eilers–Boelens 2005 AsLS 자료는 DOI가 부여된 학술지 논문이 아니라 미출판 보고서입니다. 실제로 어떤 방법이 실행되었는지는 고정된 provider 버전과 저장된 설정으로 식별합니다.

### 과학 소프트웨어 인용

실제 사용된 수치·플롯 소프트웨어에 대한 감사 표기이며, 서지 정보는 각 프로젝트의 공식 인용 안내 페이지를 따릅니다.

| 소프트웨어 | 권장 논문 | 공식 인용 안내 |
| --- | --- | --- |
| NumPy | Harris, C. R., et al. (2020). *Array programming with NumPy*. **Nature 585**, 357–362. [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2). | [Citing NumPy](https://numpy.org/citing-numpy/) |
| SciPy | Virtanen, P., et al. (2020). *SciPy 1.0: fundamental algorithms for scientific computing in Python*. **Nature Methods 17**, 261–272. [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2). | [Citing SciPy](https://scipy.org/citing-scipy/) |
| Matplotlib | Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. **Computing in Science & Engineering 9**(3), 90–95. [10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55). | [Citing Matplotlib](https://matplotlib.org/stable/project/citing.html) |

분석 결과를 보고할 때는 실제로 선택한 알고리즘과 소프트웨어를 인용하고, SERS_analysis 커밋 해시, 패키지 버전, 분석 계획(plan), 관련 프로토콜 및 근거 파일을 함께 보존하세요. 참고문헌 목록이 이러한 실행 세부 정보를 대신할 수는 없습니다.

## 오픈소스 의존성 및 출처 표기

### 수치 연산, 플롯 및 노트북 의존성

요구 사항 열은 [requirements.txt](requirements.txt)를, 고정 핀 열은 [requirements-lock.txt](requirements-lock.txt)를 따릅니다. 링크는 각 업스트림 프로젝트 또는 공식 문서를 가리킵니다.

| 프로젝트 | 요구 사항 / 직접 핀 | 저장소 내 용도 |
| --- | --- | --- |
| [NumPy](https://numpy.org/) | `>=1.24` / `2.4.6` | `sers_core` 전반의 네이티브 스펙트럼 배열, 벡터화 프로파일, 행렬 연산, 공분산 및 수치 요약. |
| [SciPy](https://scipy.org/) | `>=1.16` / `1.17.1` | 최적화, 희소 베이스라인 풀이, 피크 검출/폭 계산, Savitzky–Golay 연산, 보간, 확률분포 및 수치 추론(`preprocess.py`, `fitters.py`, 특수 피팅 엔진 참고). |
| [pybaselines](https://pybaselines.readthedocs.io/en/stable/) | `==1.2.1` / `1.2.1` | 직접 베이스라인 provider 및 자체 ALS/arPLS 구현과의 비교 참조(세부 내용 아래 참고). |
| [Matplotlib](https://matplotlib.org/) | `>=3.7` / `3.11.1` | 스펙트럼, 잔차, 모델/불확도/비교 그림 및 PNG/SVG/PDF 파일 내보내기. |
| [ipywidgets](https://ipywidgets.readthedocs.io/) | `>=8,<9` / `8.1.9` | Panel 제어와 별개인 `explorer_redesign.py`의 노트북 탐색기 위젯. |
| [jupyterlab_widgets](https://github.com/jupyter-widgets/ipywidgets/tree/main/python/jupyterlab_widgets) | `>=3,<4` / `3.0.17` | ipywidgets의 JupyterLab 프론트엔드 지원(노트북 호환 의존성). |
| [nbformat](https://nbformat.readthedocs.io/) | `>=5,<6` / `5.11.1` | `recording.py`의 기록/재현 노트북 읽기·검증·생성 및 노트북 계약 검사. |
| [pypdf](https://pypdf.readthedocs.io/) | `>=6.16,<7` / `6.16.2` | 선언된 기본 의존성. 이 문서 감사 기준으로 직접적인 애플리케이션 호출은 확인되지 않았으며, 그림 렌더링은 Matplotlib에 귀속됩니다. |

### 브라우저 스택, 표 데이터 및 개발 의존성

| 프로젝트 | 매니페스트 / 기록 버전 | 저장소 내 용도 |
| --- | --- | --- |
| [Panel](https://panel.holoviz.org/) | Panel 요구사항 및 `pyproject.toml`: `1.9.4` | `sers_panel`의 브라우저 앱 셸, 단계 섹션, 위젯, 콜백 및 상태 표시. |
| [HoloViews](https://holoviews.org/) | Panel 요구사항 및 `pyproject.toml`: `1.23.2` | 선택적 Panel 환경에 선언된 시각화 의존성. |
| [Bokeh](https://bokeh.org/) | Panel 잠금 및 `pyproject.toml`: `3.9.2` | Panel 브라우저 스택 및 [widgets.py](sers_panel/widgets.py)의 직접 `CheckboxGroup` 사용. |
| [Param](https://param.holoviz.org/) | Panel 잠금 및 `pyproject.toml`: `2.4.2` | Panel 셸 및 비교 입력 상태의 파라미터/이벤트 관리. |
| [pandas](https://pandas.pydata.org/) | `pyproject.toml`: `>=2.2`; `uv.lock`: `3.0.6` | Panel 소스·후보·요약·결과·전위 반응 섹션의 `DataFrame` 표. requirements 고정 파일에는 별도 줄로 나열되어 있지 않습니다. |
| [sif_parser](https://github.com/fujiisoup/sif_parser) | `pyproject.toml` 선택적 `[sif]` extra: `>=0.3.6,<0.4` | [sif_to_asc.py](sers_core/sif_to_asc.py)의 선택적 Andor `.sif` 스펙트럼 읽기 및 보정·메타데이터 추출. |
| [pytest](https://docs.pytest.org/) | `pyproject.toml` dev 그룹 / `uv.lock`: `9.1.1` | 런타임 분석과 분리된 테스트 실행기. |
| [Hatchling](https://hatch.pypa.io/latest/) | `pyproject.toml` 빌드 백엔드(버전 핀 없음) | 패키지 빌드 백엔드(스펙트럼 분석 알고리즘 아님). |

### pybaselines 사용 방식

[preprocess.py](sers_core/preprocess.py)의 `ProjectBaselineProvider`는 `arpls`, `asls`, `iarpls`, `rolling_ball`, `snip`에 대해 **pybaselines 1.2.1**을 직접 호출합니다. provider 버전을 확인하고 요청/유효 설정 및 진단을 기록하며, 선택된 불규칙 그리드 정책이 중간 균일 그리드를 사용하는 경우 베이스라인을 원래 축으로 되돌립니다.

저장소는 자체 `als_baseline` 및 `arpls_baseline` 함수도 구현하고 있습니다. [test_open_source_parity.py](tests/test_open_source_parity.py)에는 최대 차이 및 RMSE 허용오차를 기준으로 고정된 provider와 비교하는 제한된 합성 테스트가 포함되어 있습니다. 이 테스트는 임의의 스펙트럼에 대한 수치적 동일성이 아니라 픽스처 수준의 일치를 확인합니다. 자체 `arpls` 함수는 R2를 인용하며, provider와 그 고지문의 존재가 자체 소스 코드를 `pybaselines`에서 복사했다는 증거는 아닙니다.

전체 보존 고지문은 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)에 있으며, 업스트림 [pybaselines v1.2.1 BSD-3-Clause license](https://github.com/derb12/pybaselines/blob/v1.2.1/LICENSE.txt)에 해당합니다.

### 라이선스 및 검토된 대안

의존성 라이선스는 각 업스트림 프로젝트에 귀속됩니다. 특히 [Matplotlib의 PSF 기반 라이선스](https://matplotlib.org/stable/project/license.html)와 위 `pybaselines`의 BSD-3-Clause 고지문이 적용됩니다. 현재 검토된 소스 트리에는 최상위 프로젝트 `LICENSE` 파일이 없으며, 의존성 라이선스를 `SERS_analysis` 자체의 라이선스로 제시해서는 안 됩니다.

[FRONTEND_TECH_SURVEY.md](docs/FRONTEND_TECH_SURVEY.md)는 `lmfit`, `RamanSPy`, `rampy`, `SpectroChemPy`, `ramanchada2`, `WrightTools`, `HyperSpy`, `Fityk`, `Shiny`, `PySide6/PyQtGraph`, `marimo` 등의 대안을 다룬 과거 조사 문서입니다. 해당 문서에 포함된 것이 런타임 의존성, 코드 복사 또는 구현 완료 기능을 뜻하지는 않습니다. Panel 마이그레이션 결정 기록은 [PANEL_MIGRATION_PLAN.md](docs/PANEL_MIGRATION_PLAN.md)에 있습니다.

## 개발 및 코드 탐색 도구

아래는 문서화된 워크스테이션 통합 도구입니다. 분석 의존성을 설치한다고 해서 해당 런타임이나 로컬 인덱스가 자동으로 설치·생성되지는 않습니다.

| 도구 | 문서화된 버전 / 설정 | 목적 및 범위 |
| --- | --- | --- |
| [GitNexus](https://github.com/abhigyanpatwari/GitNexus) | `1.6.12`; [GITNEXUS.md](docs/GITNEXUS.md) | 파생된 심볼, 의존성, 영향도 및 흐름 질의. 그래프는 현재 소스 읽기를 보조합니다. [업스트림 라이선스](https://github.com/abhigyanpatwari/GitNexus/blob/main/LICENSE)와 설치본 고지문을 참고하세요. |
| [DeepWiki-Open](https://github.com/AsyncFuncAI/deepwiki-open) | 커밋 `d92819a9c9f3b99416e3580ff235fc9d3adf8b89`; [DEEPWIKI.md](docs/DEEPWIKI.md) | 로컬 스냅샷 기반 문서 및 인용 Q&A. 기록된 스냅샷은 작업 트리 내용을 포함하며 현재 Git 트리의 실시간 뷰가 아닙니다([기록 시점 라이선스](https://github.com/AsyncFuncAI/deepwiki-open/blob/d92819a9c9f3b99416e3580ff235fc9d3adf8b89/LICENSE)). |
| [Serena](https://github.com/oraios/serena) | v1.7.0, 커밋 `949a27ef1e5fda1a6e7b561e777bcece345c6ffd`; [.serena/README.md](.serena/README.md) | 프로젝트 범위 필터 하의 실시간 Python 심볼 조회, 참조 탐색 및 심볼 편집([기록 시점 라이선스](https://github.com/oraios/serena/blob/949a27ef1e5fda1a6e7b561e777bcece345c6ffd/LICENSE)). |
| graphify | [CODE_GRAPH.md](docs/CODE_GRAPH.md) | 추가 파생 코드 맵. 설정과 근거 경계는 해당 가이드를 확인하세요. |

로컬 런타임, 생성된 위키 내보내기, 워크스테이션 상태, 파생 그래프는 출하되는 분석 결과가 아닙니다. 소스 변경 시에는 새로운 스냅샷/인덱스와 문서 재검토가 필요합니다. 생성된 가이드를 해석 근거로 사용할 때는 기록된 소스 스냅샷과 근거를 함께 보존하세요.

## 검증 및 재현성

[tests](tests/) 디렉터리는 여러 계층을 검증하지만, 테스트 코드의 존재가 특정 환경이나 실험 데이터셋에서의 통과를 보장하지는 않습니다.

| 검증 계층 | 예시 | 입증할 수 있는 범위 |
| --- | --- | --- |
| 입력 및 전처리 계약 | [test_io_validation.py](tests/test_io_validation.py), [test_preprocess.py](tests/test_preprocess.py), [test_open_source_parity.py](tests/test_open_source_parity.py), [test_p0_native_axis_preservation.py](tests/test_p0_native_axis_preservation.py) | 정의된 파싱, 축 보존, 전처리 및 제한된 업스트림 비교 동작. |
| 스펙트럼 피팅 및 추론 계약 | [test_global_contracts.py](tests/test_global_contracts.py), [test_fitters.py](tests/test_fitters.py), [test_covariance_conditioning.py](tests/test_covariance_conditioning.py), [test_extra_search.py](tests/test_extra_search.py) | 테스트된 사례에 대한 모델, 공분산, 유한 해 및 통제 탐색 동작. |
| UI 및 워크플로 상태 | [test_panel_staged.py](tests/test_panel_staged.py), [test_local_gui_workflow.py](tests/test_local_gui_workflow.py), [test_multicohort_workflow.py](tests/test_multicohort_workflow.py) | 결정 기록, 상태 전이, 만료(stale) 결과 차단 및 앱/코어 계약. |
| 내보내기 및 이력 | [test_publication_provenance_graph.py](tests/test_publication_provenance_graph.py), [test_p0_frozen_export.py](tests/test_p0_frozen_export.py), [test_recording.py](tests/test_recording.py) | 결과 식별자, 보존 근거, 직렬화 및 내보내기/재현 계약. |
| 과학적 검증 러너 | [run_general_sers_validation.py](scripts/run_general_sers_validation.py), [run_stark_publication_validation.py](scripts/run_stark_publication_validation.py), [run_cc_mechanism_validation.py](scripts/run_cc_mechanism_validation.py), [run_potential_response_validation.py](scripts/run_potential_response_validation.py) | 문서화된 프로토콜로 실제 실행했을 때 범위가 명시된 합성, 복원, 구간 또는 계층 근거. |

밴드 기술량, arPLS 수렴성, 솔버 비교 연구는 [docs/protocols/](docs/protocols/) 및 대응 스크립트에 기록되어 있습니다. 스모크(smoke), 파일럿(pilot), 전체 검증(full validation)은 서로 다른 범위입니다. 애플리케이션을 실행했다고 해서 모든 연구 프로토콜이 실행되는 것은 아닙니다.

결과를 재현하려면 원본 측정/메타데이터, 저장소 커밋, Python/의존성 환경, 선택 레코드 및 제외 대장(ledger), 전처리 설정, 저장된 계획 및 모델 결정, 피팅 진단, 불확도 상태, 출력 매니페스트를 함께 보존하세요. 원본 입력 변경, 분석 정책 변경, 플롯 전용 변경은 서로 구분 가능하게 유지해야 합니다.

## 문서 지도

| 문서 | 용도 |
| --- | --- |
| [README.md](README.md) | 프로젝트 개요, 아키텍처, 계약 및 참고문헌의 영문판. |
| [USER_WORKFLOW.md](docs/USER_WORKFLOW.md) | 현재 6단계 Panel 워크플로, 단일/다중 데이터셋, 안내 검토 및 저장 절차. |
| [PANEL.md](docs/PANEL.md) | 브라우저 설정, 진입점, 언어 및 UI 계약. |
| [FIT_WARNINGS.md](docs/FIT_WARNINGS.md) | 현재 staged-v2 경고, 추가 탐색, 공분산 조건화, 선폭 매개화 및 자동 확정 게이트. |
| [ADAPTIVE_PEAK_SEARCH.md](docs/ADAPTIVE_PEAK_SEARCH.md) | 4종 피크 모델 비교(`pseudo_voigt`, `asymmetric_pseudo_voigt`, `generalized_gaussian`, `uniform_lorentzian`) 및 탐색적 적응형 피크 탐색. |
| [SIF_TO_ASC.md](docs/SIF_TO_ASC.md) | Andor `.sif` → `.asc` 변환, 교정축 단위 검증 및 자동 폴백 규칙. |
| [SCIENTIFIC_SPOT_REVIEW.md](docs/SCIENTIFIC_SPOT_REVIEW.md) | SPOT 가중치, 표시 처리 및 단계별 분석 계약. |
| [MULTICOHORT.md](docs/MULTICOHORT.md) | 독립 코호트 비교, 공통 창 근거, 참조 및 재현. |
| [CC_WORKFLOW_UI.md](docs/CC_WORKFLOW_UI.md), [CC_MECHANISM_COMPARISON.md](docs/CC_MECHANISM_COMPARISON.md) | 보정된 CC 입력, 모델 비교, 검토 및 내보내기. |
| [CPA_BAND_COMPARISON.md](docs/CPA_BAND_COMPARISON.md) | 독립 경험적 CPA 피팅 및 민감도(이전 폴백 설명은 당시 정책 맥락에서 읽어야 함). |
| [POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md) | 선택적 결합 관측 프로파일, 원시 이력, 문헌 경계, 불확도 및 검토 패키지. |
| [BACKGROUND_NORMALIZATION.md](BACKGROUND_NORMALIZATION.md) | 베이스라인 및 정규화 동작. |
| [Band-descriptor decision](docs/decisions/2026-10-13-band-descriptor.md), [protocols/](docs/protocols/) | 밴드 기술량 정의·검증 및 표적 수치 연구. |
| [ITERATIVE_FIT_RECOVERY.md](docs/ITERATIVE_FIT_RECOVERY.md) | 과거 다중 라운드 복구 동작(현재 v2 동작은 `FIT_WARNINGS` 참고). |
| [VERIFY_PANEL_OUTPUT.md](docs/VERIFY_PANEL_OUTPUT.md) | 콘솔 내보내기와 아카이브된 실측 결과 비교 방법. |
| [DESIGN.md](DESIGN.md), [TK_WORKFLOW_REVIEW.md](docs/TK_WORKFLOW_REVIEW.md), [PANEL_MIGRATION_PLAN.md](docs/PANEL_MIGRATION_PLAN.md) | 설계 결정 및 일자별 워크플로/마이그레이션 검토 기록. |
| [GUI_TROUBLESHOOTING.md](GUI_TROUBLESHOOTING.md) | 데스크톱 애플리케이션 문제 해결. |
| [FRONTEND_TECH_SURVEY.md](docs/FRONTEND_TECH_SURVEY.md) | 분광 패키지, 프론트엔드, 스킬 및 MCP 도구 조사(검토가 채택을 의미하지는 않음). |
| [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) | 보존된 서드파티 라이선스 고지문. |

이 프로젝트는 정량적 스크리닝, 모델 비교, 명시적 과학적 검토를 지원합니다. 최적화가 성공했거나, 정보 기준(AICc/BIC)이 유리하거나, 검증 픽스처를 통과했거나, 출판용 그림을 생성했다는 사실만으로는 실험적 재현성이나 분자 메커니즘 규명이 입증되지 않습니다.
