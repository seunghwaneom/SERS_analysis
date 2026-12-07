# 피크 모델 평가

Panel의 **모델 비교 → 모델 피팅 평가**에서 다음 네 모델을 함께 비교한다.

- Pseudo-Voigt
- Asymmetric pseudo-Voigt
- Generalized Gaussian (super-Gaussian)
- Uniform distribution–Lorentzian convolution

검출 후보 N개에 대해 기존과 동일한 K=1…N 범위에서 네 모델을 평가한다. 추가된 두 모델도 평가표에서 선택·확정하고 **최종 분석 실행**으로 이어진다. 별도의 확장 피크 탐색 화면에서 다시 피팅하는 방식은 사용하지 않는다. 비교는 같은 native 관측값·mask·noise·영역에 대해 수행하고, 기존 AICc와 경고 기준을 유지한다.

새 모델은 높이, 모델 최대 위치, 실제 FWHM, 명시적 shape parameter로 정의한다. Generalized Gaussian의 power=2는 Gaussian이고 power 범위는 2–8이다. Uniform–Lorentzian의 ratio는 uniform 반폭/Lorentzian HWHM이며 범위는 0–10이다. ratio=0은 Lorentzian이다. 두 모델은 항상 FWHM으로 피팅하며, 화면의 폭 변수 선택은 PV/APV에 적용된다. 폭 경계와 시작점·평가 예산은 기존 모델 평가 설정을 따른다. 저장 결과에는 power 또는 ratio를 기록하며 sigma·eta로 대체하지 않는다.

기존에 저장된 두 모델 비교는 당시 근거 그대로 읽는다. 새 비교는 다시 평가할 때 생성하며, 저장된 결과나 실험 원본을 자동으로 재분석하지 않는다. AICc 순위만으로 물리적 성분 수나 Stark slope를 확정하지 않는다.

아래 내용은 이전 별도 탐색 API와 이미 생성된 탐색 결과를 설명한다. 이 API는 과거 결과 검증용으로 유지하며, 현재 모델 평가 화면의 동작·기본값과 구별한다.

## 이전 탐색 API

별도 탐색 API는 검출 후보 수와 피팅 성분 수, line shape를 분리해 탐색 결과를 만든다. 기존 확정 모델이나 reviewed publication을 자동으로 바꾸지 않는다.

## 검출과 비교

- 검출 폭 상한을 넘는 극대점은 `broad_unresolved`로 보존한다. 곡률 자식 후보가 있으면 부모 신호의 `broad_unresolved` 표시를 자식에도 전달하고, 부모를 중복 후보로 세지 않는다. 이 표시는 원래 넓은 신호의 성분 개수가 미확정이라는 뜻이며, 자식의 폭 추정값 자체가 검출 상한을 넘는다는 뜻은 아니다. 포화 의심 후보는 별도 표시하고 검출 단계에서 분할하지 않는다.
- 피팅 FWHM 범위는 검출 폭 상한과 독립적이다. 기본 탐색 범위는 0.5–80 cm⁻¹이고 실행 결과에 저장된다. 기존 최종 피팅의 폭 정책은 별개다.
- 먼저 검출 후보 N에 대해 상한 내 K=1…N의 pseudo-Voigt와 asymmetric pseudo-Voigt를 비교한다. 기준 모델 잔차·곡률 근거가 있으면 K=N+1까지 한 단계 확장한다. 기본 성분 상한은 3이며 최대 6까지 제출할 수 있다.
- 넓은 피크·flat top·구조적 잔차가 있으면 단일 generalized Gaussian과 uniform–Lorentzian convolution도 비교한다. 포화는 line shape의 물리적 증거로 해석하지 않는다.
- 모든 비교는 같은 native observation, mask, noise, 레코드별 선형 잔여 배경을 사용한다. 서로 다른 영역의 AICc를 비교하지 않는다. native 관측값은 화면 보간을 거치지 않는다.

신규 모델은 높이, 모델 최대 위치, 실제 FWHM, 명시적 shape parameter로 정의된다. Generalized Gaussian의 power=2는 Gaussian이고 power 범위는 2–8이다. Uniform–Lorentzian의 ratio는 uniform 반폭/Lorentzian HWHM이며 0–10 범위를 사용한다. ratio=0은 Lorentzian이다. 중심은 centroid나 확인된 진동 모드가 아니다.

## 안정성과 해석

기본값은 4개 시작점, 시작점당 1200회 평가, seed=0이다. Shape와 폭은 레코드 간 공유하거나 독립적으로 피팅할 수 있으며, 기본 공유 모델에는 독립 shape 대조가 포함된다. 전압·레코드 간 중심은 각각 추정한다.

초기값 민감도에는 수렴한 시작점별 중심과 모델·레코드·정렬된 성분 slot별 중심 범위를 저장한다. 수렴한 시작점이 두 개 미만이면 범위를 계산하지 않는다. 서로 다른 최적화 해의 성분 slot이 같은 화학적 성분이라고 보장하지 않는다.

선택 항목인 **잔여 배경 민감도 비교**는 전처리와 noise를 고정한 채 잔여 배경을 `none / constant / linear`로 바꾼다. 원래 모델 집합을 고정하고 linear 결과는 재사용하며, 나머지 두 배경 모드만 추가 피팅한다. 모드별 AICc에는 해당 배경 파라미터 수를 포함한다. 같은 모델·레코드·성분 slot에서 linear 대비 중심 변화와 사용 가능한 모드 사이의 범위를 제시하고, 실패·부족한 비교는 누락값으로 남긴다. 기본 AICc 순위와 bootstrap은 linear 배경을 유지한다. 이 비교는 arPLS 같은 전처리 baseline을 재추정하지 않으며, 전처리 baseline 전체의 불확실도를 뜻하지 않는다.

Bootstrap은 사용자가 켰을 때만 실행한다. 기본 입력은 32회, 블록 길이 8 native samples이며 실행 전에 고정한다. 원래 선택된 최상위 모델을 기준으로 같은 잔차 재표본을 모든 모델에 적용하고, 원래 비교 집합을 고정한다. 선택 빈도의 분모는 요청한 전체 반복 수이며 실패는 별도로 표시한다. 중심 SD는 모델·레코드·정렬된 성분 slot별 조건부 값이다. 계산하지 않았거나 성공 표본이 부족하면 누락값으로 표시하며 0으로 대체하지 않는다.

현재 bootstrap은 연속 native sample만 지원한다. 제외된 mask 구간이나 허용 spacing ratio를 넘는 grid gap이 있으면 실행을 거절한다. 이를 보간으로 메우지 않는다. 선택 빈도는 보정된 신뢰확률이나 coverage가 아니며, 후보 집합 밖의 모델 불확실성을 포함하지 않는다.

AICc 순위와 중심 정량화 적합성은 별도로 제공한다. 실패, 포화, 잠재 성분, 식별 불확실성, 중심·폭 경계, covariance 문제 등은 중심 사용 보류 근거다. 적합성 경고가 없는 중심도 탐색적·조건부 기술값이다. 이 결과만으로 전압 간 성분 동일성이나 Stark slope를 확정하지 않는다.

## 이전 탐색 결과와 저장

비교표에는 검출 N, 피팅 K, 잠재 성분 수, shape 공유 정책, AICc/ΔAICc/BIC, 중심 정의, 경고, 적합성을 표시한다. 레코드와 모델을 선택해 native 관측값·모델 곡선·표준화 잔차를 함께 볼 수 있다. JSON은 전체 근거와 hash를, CSV는 모델 비교·초기값·bootstrap·잔여 배경 안정성 요약을 담는다. 다운로드는 저장된 결과만 사용하며 재피팅하지 않는다.

Workflow 경로의 JSON에는 plan/profile hash, 전처리·baseline provenance, 영역, raw/native 입력 hash가 포함된다. 결과는 worker에서 계산하고 현재 generation의 owner-thread `poll()`에서만 게시한다. 취소·실패·source 변경 결과는 게시하지 않고, 후보/영역 변경 시 이전 탐색 결과를 비운다.

기존 실행 중인 Python 서버에는 새 엔진이 자동 주입되지 않는다. 저장 작업을 마친 뒤 서버를 새 코드로 실행해야 네 모델 평가가 적용된다.

## 검증 범위

코드의 native 입력·모델 극한값·계획 직렬화·seed 재현성·취소/게시·JSON 변조 감지·화면 제출은 대상 검사와 합성 smoke로 확인한다. 합성 smoke의 중심/기울기 오차는 제한된 시나리오의 구현 진단이다. Spot D 실험값, 넓은 실험 코퍼스의 오분할률, calibrated uncertainty 또는 sealed holdout 성능을 검증했다는 뜻은 아니다.

수학적 generalized Gaussian 계열 참고: [SciPy generalized normal 공식 문서](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gennorm.html).
