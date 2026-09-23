# SERS_analysis 개선 명세 — 승인된 조건 안의 탐색, 선택적 재실행, 동결 결과의 출판 출력

작성일: 2026-09-21  
검토 기준: `main@8afb776ab200d2f707ec50081f2ddd442a85b6bd`  
문서 상태: **설계 제안. 구현·계산·실측 검증 완료 보고서가 아님.**

## 0. 범위와 확인 수준

현재 GitHub의 문서와 선택한 핵심 소스를 읽어 작성했다. 앱 실행, 원자료 로딩·피팅, 테스트 실행, holdout 접근, 코드 수정·커밋·PR 생성은 수행하지 않았다. 저장소에 구현이 존재하는 것과 사용자의 실제 환경에서 end-to-end 검증을 통과한 것은 구분한다. 로컬 작업 트리에 GitHub HEAD 이후 변경이 있다면 구현 시작 전에 차이를 읽고 이 명세의 적용 지점을 갱신해야 한다.

개선 목표는 “수렴할 때까지 자동으로 반복”이 아니다. **승인한 원자료·모형·목적함수·과학적 기준을 보존하면서, 승인한 유한 계산 예산 안에서 찾은 결과와 남은 불확실성을 정확히 보여 주고, 검토한 결과 그대로 저장하는 것**이다.

핵심 범위는 Panel A와 C다. B는 기존 기술 통계·표시 경로를 유지한다. CPA는 지정 Ag/CPA 자료의 비교·검증 및 기존 독립 피팅 경로로 다루되, A의 global assessment나 C의 joint potential response와 동일한 엔진으로 취급하지 않는다.

## 1. 유지해야 할 계약

- Panel·CLI·Tk·기존 Jupyter 경로를 불필요하게 교체하지 않는다. 현재 Panel을 marimo로 다시 옮기는 작업은 하지 않는다.
- 피팅 모델, 선모양과 파라미터의 의미, 목적함수, 배경·잡음 모형, 적격성 임계값, calibration, 추정량 및 불확도 규칙은 기존 core가 소유한다. UI에 동일 계산을 복제하지 않는다.
- staged 분석과 potential-response의 전처리·목적함수를 합치지 않는다. native grid의 정량 피팅과 표시용 보간·평균을 구분한다.
- 사용자의 주 입력은 **로컬 폴더 선택**이다. 업로드·압축 해제·드래그앤드롭 입력은 신규 범위에서 제외한다. 기존 다른 진입점의 호환성은 별개다.
- 입력 폴더는 읽기 전용이고 출력은 별도 신규 폴더다. 원자료·기존 산출물·검증 증거를 덮어쓰지 않는다.
- OCV는 applied 0 V가 아니다. 동명 SPOT은 물리적 동일성을 보장하지 않는다. 서로 다른 cohort·electrode·sweep을 이름으로 합치지 않는다.
- CN·CC·2176 역할 이름은 화학종이나 흡착자리의 확정이 아니다. 2176 불검출을 면적 0·밴드 부재로 바꾸지 않는다.
- 실측 검증은 명시적으로 지정·승인된 Ag/CPA 자료만 사용한다. holdout과 봉인된 evidence는 탐색·튜닝·벤치마크 대상에 넣지 않는다.

## 2. 현재 존재하는 기반과 추가해야 할 부분

| 영역 | 확인한 현재 기반 | 이번 개선에서 할 일 |
|---|---|---|
| UI | A/B/C 작업 공간과 제출형 폼 | 작업 공간은 유지하고 각 단계의 검토 요약·차단 이유·다음 행동을 일관되게 표시 |
| 실행 | `SessionWorkflow`, private worker snapshot, `poll()` 공개, generation/cancellation guards | 승인·결과 정체성·재실행 의존성을 명시하고 오래된 결과의 승격을 검증 |
| A recovery | 기본 3 rounds, 명시적 same-range recovery의 상한 6, scope당 제한 | 새 무한 재시도 루프가 아니라 기존 gate·history·종료 이유를 UI에 연결 |
| CPA | 독립 모델 비교, bounded multistart, sensitivity checks | 기존 엔진 재사용. A/C와 다른 계산 단위·component-count 정책을 보존 |
| 실행 명세 | `run_spec.py`, `PotentialResponseSettings`, `FrozenBatchPlan` | 새로운 거대 설정 객체를 만들기 전에 기존 정규화·검증기를 조합 |
| 재사용 | `CPANumericalCache`: CC record 단위, CN resolved-group 단위 | 실제 공유 파라미터 의존성과 같은 단위로 재사용·무효화 |
| 영속화 | `CPACheckpointStore`, 명시적으로 선택한 checkpoint reader | 수명주기 연결과 복구 UI를 검증. 모든 A/C 경로의 복구가 이미 완성되었다고 가정하지 않음 |
| 저장 | 동결된 batch/result 기반 exporter, C의 보고서·그림 출력 | 검토한 result와 figure 설정을 결합하고 저장 시 추가 피팅이 없는지 검증 |

### 2.1 특히 주의할 기존 상태 의미

`batch_plan.py`의 `_record_lifecycle`은 일부 band의 `completed_eligible`을 record 상태로 표시할 수 있고, `independent_complete`도 모든 band가 완료되었다는 뜻이 아니다. 예를 들어 CC가 적격이고 CN이 실패한 경우를 record 상태 하나만 보고 “전부 성공”으로 표시하면 안 된다.

기존 enum의 의미를 임의로 바꾸지 말고, UI와 내보내기 요약에서 다음을 별도로 계산한다.

- 처리된 계산 단위 / 요청한 계산 단위
- band별 적격·검토 필요·실패·취소·미실행 수
- 검토 완료 / 검토 대기 수
- export scope 안의 결과와 scope 밖의 미해결 결과

### 2.2 C의 3성분 가정은 숨기지 않는다

현재 C 설정은 CC 역할을 선택하면 `CC_low`, `CC_mid`, `CC_high`를 함께 요구한다. 따라서 “자동으로 필요한 CC 성분 수를 결정하는 분석”이라고 설명하면 안 된다. UI에 해당 경로가 검토된 3성분 가설을 사용하는 joint 분석임을 명시한다. 2176은 별도 선택 역할이며 필수가 아니다.

Ag 자료에 세 개의 독립 CC 성분 근거가 부족하면 무관한 후보를 끼워 넣지 않는다. component-count를 비교하는 기존 CPA 경로와 C의 역할 모델을 구분한다. C에 1·2성분 모형을 추가하는 일은 별도의 과학적 설계 변경이며 이번 UI 개선에 몰래 포함하지 않는다.

## 3. 세 단계의 승인 흐름

세 단계는 세 개의 단순 체크박스로 기존 승인을 대체한다는 뜻이 아니다. A의 영역별 모델 확정과 C의 실행 전 role/model 승인 같은 기존 필수 절차를 각 단계 안에 유지한다.

### 단계 1 — 데이터·영역·실행 계획 검토

표시할 내용:

- 적용된 입력 폴더, cohort, 파일 수, 물리적 SPOT 수와 전위 coverage
- admission ledger, excluded/not-run 항목과 이유, OCV 별도 상태
- 검색창·관측창·피팅창의 구분과 native coverage
- 알려진 메타데이터, 원문 출처, 사용자 보완값, 미해결 충돌
- 실행할 경로, 해당 경로의 계산 단위, 현재 계산 예산
- 사용자에게 추가로 필요한 필수 입력과 해당 입력이 필요한 이유

결과: 기존 source/review 승인을 대체하지 않는 현재 입력의 검토 receipt. 입력에 의존하는 승인·결과는 데이터나 적용 설정이 바뀌면 무효화한다.

버튼 문구 예: `데이터·영역 검토 완료`. 폼을 작성하거나 화면을 이동하는 행위만으로 계산을 시작하지 않는다.

### 단계 2 — 후보·모형·피팅 결과 검토

A는 후보와 영역 준비 → 기존 적격성 평가 → 영역별 명시적 모델 확정 → 기존 최종 분석을 유지한다. C는 role/model 설정을 먼저 검토·적용·승인한 뒤 실행한다. 결과 화면에서는 모델 상태와 불확도·경고를 다시 검토한다.

한 화면에서 확인할 내용:

- native spectrum / background / components / total fit / residual
- 요청·실행·종료한 모델 목록과 계산 단위
- 최저 목적함수 후보, 수렴 후보, 적격 후보의 관계
- 기존 AICc/BIC와 비교 가능성, 모델 선택 정책의 판정 이유
- active bounds, 공분산 상태, multi-start spread, noise convergence
- 불확도 방법과 unavailable 이유
- 미해결 항목과 허용된 다음 행동

현재 정책에서 허용되는 독립 CPA 진단 결과의 finalization/export는 정상 global final acceptance와 구분한다. global rejection은 지우지 않는다.

버튼 문구 예: `선택 결과 검토 완료`. 사용자가 최저 점수와 다른 모델을 선택할 경우, 기존 정책이 허용하는 선택인지 검사하고 이유를 기록한다. 부적격 모델을 명칭 변경만으로 정상 적격 모델로 승격하지 않는다.

### 단계 3 — 최종 그림·저장 승인

결과 ID, 사용한 모델·추정량·불확도, 표시 대상, 그림 설정, 출력 경로, 저장될 파일 목록을 함께 보여 준다. 수치 데이터와 그림이 같은 동결 결과에서 나왔는지 검사한다.

버튼 문구 예: `이 결과와 그림으로 저장 승인`. 저장은 render/export이며 fit/validation 명령이 아니다. 별도 sensitivity나 bootstrap 계산은 별도 동작·예산·승인으로 요청한다.

## 4. 입력 정체성과 무효화 규칙

다음은 개념적 구분이다. 실제 구현에서는 기존 digest·dataclass와 중복되지 않게 매핑한다.

1. **Scientific specification**: source bytes·native indices·cohort·메타데이터·범위·전처리·roles·model definition·objective/noise·calibration.
2. **Search effort**: optimizer 설정, starting-point policy, seed, rounds/evaluation cap, 수행 이력.
3. **Result snapshot**: 계산 결과, diagnostics, 포함·제외 단위, 실행 spec과 revision.
4. **Review receipt**: 현재 검토 대상 identity, 판단자, 시각, 허용된 제한적 scope, 이유.
5. **Figure specification**: result ID, 표시 추정량과 단위, 패널·축·오차막대·크기·DPI.

`comparison_context_id`에는 공통 관측 데이터와 likelihood/score 정의를 넣고, 비교하려는 모델의 의도된 자유도 차이는 허용한다. **탐색 예산 차이 자체를 통계적 비교 불가능과 혼동하지 않는다.** 예산이 달라도 같은 관측문제의 유효 likelihood는 비교할 수 있지만 탐색 부족은 별도 제한이다. 반대로 다른 데이터·윈도우·목적함수의 점수를 하나의 순위로 만들지 않는다.

| 변경 | 기존 수치 결과 재사용 | 다시 필요한 것 |
|---|---|---|
| 탭·표 정렬·접힌 섹션 | 가능 | 없음. stable ID 기반 selection 유지 |
| 색·폰트·축 표시 범위·DPI | 가능 | 그림 검토/저장 승인 |
| 출력 경로 | 가능 | 경로·덮어쓰기 검사와 저장 승인 |
| 비교할 기존 결과의 표시 선택 | 조건부 가능 | 현재 result set·export scope 검토 |
| seed·starts·평가 한도 | 동일 결과라고 취급 불가 | 새 search revision과 새 결과 검토; 기존 증거는 보존 |
| 역할·피팅 범위·baseline/noise/model 설정 | 기존 변경 범위의 수치 결과 무효 | 해당 분석 단위 재계산과 종속 승인 |
| source bytes·수치 입력 메타데이터·group membership | 해당 단위 무효 | source 재검토, 종속 결과·통계 재계산 |
| 검토자·현재 실행 권한 | 수치 동일성 여부와 별도 | 현재 권한 검증. 과거 승인을 자동 복원하지 않음 |

표시용 정렬이 CN의 ordered target collection을 실제로 바꾸지 않게 한다. 수치 engine/config revision은 기록하되 UI 문구·성능 타이밍 변화가 불필요한 수치 재계산을 유발하지 않도록 기존 revision-source 정책을 우선 사용한다.

## 5. “같은 모형 안의 최선의 안정적 해”를 정의하는 방법

### 5.1 보장 범위

목표는 전역 최적의 증명이 아니라 **승인한 예산과 시작점 정책 안에서 발견한 가장 좋은 비교 가능한 해**다. solver의 success, 여러 시작점에서의 반복 도달, 파라미터 식별성, 과학적 적격성은 서로 다른 상태다.

현재 A recovery는 적격 모델을 찾으면 중단한다. 이 계약을 유지하면서 “최선해를 끝까지 탐색했다”고 표시하면 안 된다. 적격 결과가 나온 뒤에도 탐색하려면 별도 opt-in bounded-search 정책과 시험이 필요하다. 기본 A recovery의 gate를 우회하는 자동 재시도를 추가하지 않는다.

### 5.2 후보 이력의 필수 필드

`model_id`, `analysis_unit_id`, `comparison_context_id`, `start_id`, `parent_attempt_id`, `attempt_kind`, `seed`, `initial_parameters`, `final_parameters`, `objective_kind`, `objective_value`, `solver_status`, `solver_message`, `nfev`, `njev`(가능할 때), `noise_status`, `bounds_flags`, `eligibility`, `rejection_reasons`, `actual_budget`, `engine_revision`.

실제 데이터가 JSON으로 export될 때 non-finite 값은 설명 없는 0이 아니라 `null + reason`으로 남긴다. 기존 finite JSON 규칙을 재사용한다. 성능 타이밍은 기존 과학적 digest/round-history 계약을 바꾸지 않도록 별도 performance 기록에 둔다.

### 5.3 후보 선택 순서

입력·목적함수 정체성 확인 → 모든 유효 시도의 증거 보존 → 기존 core 목적함수로 동일 모형 내 후보 평가 → 기존 적격성 검사 → 기존 모델 간 AICc/BIC 정책 → 사용자 검토.

낮은 손실이지만 flagged인 해를 삭제하고 더 나쁜 eligible 해만 보여 주지 않는다. 최소한 다음을 구분한다.

- 발견한 최저 유효 목적함수 후보와 그 수렴·noise 상태
- 수렴 조건을 만족하는 최선 후보
- 기존 적격성 조건을 만족하는 후보와 권장 여부

경쟁 최소점이나 component identity ambiguity는 계속 남긴다. 시작점을 반복해서 같은 해에 도달하는 것은 수치 안정성 증거이지 실험 반복성이나 좁은 신뢰구간의 근거가 아니다.

### 5.4 비교 점수

점수는 core가 제공하는 정의와 값을 사용한다. UI에서 RSS로 AICc/BIC를 새로 계산하지 않는다. 특히 C에서 잡음을 재추정하는 비교는 log-determinant 등 기존 likelihood 정의를 보존하고, optimizer/noise 미수렴 후보의 차이를 자동 CI로 바꾸지 않는다.

CPA의 기존 component-count policy는 그대로 둔다. AICc-best와 BIC-best count 일치, 경쟁 count 대비 두 점수 차이, 더 우수한 rejected/unstable 해, window/background sensitivity 조건을 기존 코드에 맡긴다. 제3의 임의 점수로 덮어쓰지 않는다.

### 5.5 시작점과 continuation

새 독립 시작과 이전 최종 parameter에서의 warm restart를 구분한다. 이어 계산한 동일 start를 독립 시작 하나로 더 세지 않는다. parameter만 저장했다면 solver의 내부 trust-region/Hessian state까지 복구한 것처럼 “정확한 optimizer resume”라고 부르지 않는다.

모델 순서·표 정렬·화면 진입 횟수가 random seed 소비를 바꾸지 않아야 한다. legacy path를 그대로 유지하고, 새 정책은 승인된 deterministic start schedule로 검증한다.

## 6. 계산 예산: 보존값과 검증 전 후보를 분리

아래 기존값은 읽은 문서/소스의 기본값이다. 사용자의 현재 적용 profile·override가 있으면 그것이 우선이며 숨겨서 바꾸지 않는다.

| 경로 | 기본 실행 | 확대 실행 | 금지 |
|---|---|---|---|
| A global assessment | 선별 시작점 2, 평가 한도 1200, 기본 최대 3 rounds | 기존 recoverability gate 통과 + 명시적 요청일 때 해당 scope 최대 6 rounds | 모든 실패를 retry 가능으로 만들기, 기존 scope 제한 우회 |
| CPA independent comparison | 기존 settings, 기본 최대 3 rounds; per-call allowance는 기존 `max_nfev * round` | 기존 1–10 유효 범위 내에서 명시적으로 선택·기록. 운영 기본은 변경하지 않음 | A의 3→6 정책을 CPA에 동일한 것으로 설명 |
| C joint response | `starts=3`, `max_nfev=1200`, `noise_max_iterations=5` | 아래 별도 실험적 후보 정책을 검토·시험한 뒤 opt-in | A의 round 정책을 그대로 덧씌우기 |
| Bootstrap/sensitivity | 현재 명시적 선택. C bootstrap 기본 0 | 방법·model·replicates·seed·추가 비용을 독립 승인 | 저장이나 탭 전환으로 자동 실행 |

### 6.1 C의 실험적 확대 정책 후보

이는 권장 검증 대상이지 확인된 최적 설정이나 채택된 기본값이 아니다.

- S0: 기존 3 starts × 1200 평가 한도. 기존 noise loop와 tolerance 유지.
- S1: 동일 scientific spec에서 독립 starts를 누적 6개로 확장. 신규 start의 평가 한도는 1200 유지.
- S2: 사전 허용 또는 추가 승인 아래 독립 starts를 누적 최대 12개로 확장. 신규 start는 1200 유지.
- 평가 한도 도달 후보의 추가 warm restart는 별도 attempt로 최대 2건, 건당 2400을 후보 상한으로 둔다. 기존 solver/noise 정의와 적격성은 바꾸지 않는다. 이 정책을 쓰지 않으면 warm restart 0건이다.

S1/S2의 수치는 합성 stress·지정된 development 자료에서 성능/수치 결과를 측정한 뒤 확정한다. 모든 선택 모델은 최소 S0를 배정받아야 한다. 어떤 모델만 더 탐색했다면 탐색 깊이 차이와 남은 미수렴을 표시한다. 계산 예산 차이만으로 유효 AICc/BIC를 폐기하지 않되, 탐색 미완료를 모델 부적합과 동일시하지 않는다.

`max_nfev`는 전체 계산비나 벽시계 시간과 같지 않다. numerical Jacobian, 내부 projection/linear solve, noise 반복, sensitivity fit을 포함한 실제 비용을 따로 계측해야 한다. 파일 수만 곱해 완료 시간을 확정하지 않는다.

### 6.2 중단과 추가 실행

종료 이유를 `policy_satisfied`, `round_limit`, `evaluation_limit`, `user_cancelled`, `blocked_input`, `no_comparable_candidate`, `review_required`처럼 기존 enum과 매핑하여 표시한다. 제안 이름은 기존 schema에 확인 없이 넣지 않는다.

상한에 도달하면 현재 증거와 최선 후보를 보존하고 멈춘다. 시간 상한을 별도로 사용하면 허용된 시간과 실제 중단 지점을 기록한다. 기존 worker가 즉시 중단할 수 없는 연산은 “취소 요청됨”과 “취소 완료”를 구분하며 즉시 종료 SLA를 꾸며내지 않는다.

## 7. 미해결 사례를 처리하는 문제 목록

각 항목은 `unit_id`, `reason_code`, 관측 증거, 후보 결과, 영향 범위, 허용된 다음 행동, 필요한 사용자 판단을 가진다. 경고 문자열만으로 재실행 가능성을 추정하지 말고 기존 rejection catalog/gate와 연결한다.

| 상황 | 화면의 판단 | 허용된 후속 행동 |
|---|---|---|
| 평가 한도·numerical optimizer failure | 데이터 문제로 확정하지 않음 | 기존 gate 또는 승인된 확대 정책의 동일 조건 재탐색 |
| 목적함수 비슷한 여러 해, component spread 큼 | 다중해/식별성 제한 | 후보·envelope·추정량 차이를 함께 검토. “좋은 그림” 기준 선택 금지 |
| 분해는 불안정하지만 envelope 진단은 제공 가능 | 성분 추정과 envelope 관측량 구분 | 해당 engine이 허용하는 제한적 진단 export |
| 메타데이터 누락·충돌, saturation, integrity 문제 | numerical retry의 대상이 아님 | 실제 정보·입력 선택을 수정하고 새 검토 |
| active bound·배경/피크 축퇴 | 현재 조건의 제한 | 범위/모형 변경을 원하면 새 scientific protocol로 승인 |
| 2176 불검출·분리 불확실 | unavailable + reason | 자동 0, 자동 CN/Fermi/흡착자리 배정 금지 |
| 한 band만 성공 | 부분 완료 | 성공 band와 실패 band를 함께 ledger에 남김 |
| 취소·재시작 | 부분 증거·현재 권한 별도 | 검증된 완료 단위만 명시적으로 재사용 |

작업의 종료와 과학적 성공을 분리하여 다음과 같이 표시한다.

`요청 단위 / 처리 단위 / 적격 단위 / 검토 필요 / 실패 / 취소 / 미실행`

## 8. 선택적 재실행과 checkpoint

### 8.1 계산 단위를 먼저 확정한다

- CPA CC cache: 개별 record 단위.
- CPA CN cache: 선택된 ordered target collection 전체인 `cn_resolved_group` 단위.
- C joint fit: 실제 공유 파라미터를 갖는 group × model 단위. 개별 전위의 스펙트럼으로 쪼개면 같은 분석이 아닐 수 있다.
- A: 기존 matrix/global 공유 구조에 따라 결정한다. 모든 피크·전위를 독립 record로 취급하지 않는다.

따라서 “실패한 것만 재실행” 버튼의 라벨과 실제 작업 수는 engine dependency를 기준으로 계산한다. CN group의 일부 spectrum이 바뀌면 그룹 전체가 무효화될 수 있다. CC의 재사용 가능한 개별 단위를 불필요하게 다시 피팅할 필요는 없다. 단, downstream branch tracking·통계·집계는 변경된 결과에 맞게 갱신한다.

### 8.2 checkpoint 복구 절차

사용자가 checkpoint를 명시적으로 선택 → header/schema/asset inventory/unit identity 검증 → 현재 계산에 사용할 후보로 제시 → 현재 source/settings/revision/권한 검증을 별도 경계에서 수행 → 현재 승인 아래 재사용 범위 결정 → 새 실행 기록 생성.

checkpoint reader의 기존 “source loading·refitting·fallback을 하지 않는다”는 계약을 유지한다. 현재 source가 같다는 검증은 checkpoint 파일만 읽었다고 충족되지 않는다. 반대로 checkpoint 보기만 하려고 원자료를 자동 스캔하지 않는다.

이전 writer에 덮어쓰거나 기존 collection을 자동 변경하지 않는다. 불완전한 임시 파일이나 asset/hash mismatch는 fallback 성공으로 숨기지 않는다. 과거 검토 receipt는 provenance이며 현재 실행 권한이 아니다.

### 8.3 작업 중 UI

기존 `SessionWorkflow` worker와 `poll()` 단일 공개 경로를 유지한다. Panel 자체 thread pool을 추가해 이중 실행·동시 rendering을 만들지 않는다. worker의 mutable partial result를 직접 렌더링하지 않는다.

진행 표시에는 현재 group/model/round, 완료 단위 수, 남은 계획 단위 수, 취소 상태를 제공한다. 실측 처리 시간 기록이 쌓이기 전에는 정확한 ETA 대신 단계와 작업량을 표시한다.

## 9. 그림과 저장 계약

### 9.1 화면 구성

한 번에 모든 진단 그림을 만들기보다 선택 결과를 lazy render한다. 다음 네 묶음을 기존 renderer에서 조합한다.

- 원자료·background·components·total fit과 residual.
- component location, envelope apex, centroid, rigid shift를 구분한 전위 추세.
- SPOT별 추정과 기존 equal-SPOT 집계. SD·SEM·CI를 혼용하지 않음.
- model comparison, optimization diagnostics, exclusions와 미해결 사례.

Au/Ag 비교는 전체 전위 범위, 범위 교집합, 실제 공통 측정 전위를 분리한다. 선형 모형이 만든 직선을 실측 선형성의 독립 증거로 부르지 않는다. 기기폭 미보정 상태는 figure caption과 데이터에 남긴다.

### 9.2 출력 사양

PDF와 실제 600 dpi PNG, 수치 데이터, 메타데이터·검토·계산 이력·파일 hash 목록을 같은 frozen result에 연결한다. PDF는 지원되는 선·문자를 vector로 유지하고, raster 요소의 DPI와 문서 크기를 구분한다.

예시 figure preset은 폭 85 mm 또는 180 mm, 글꼴·축·legend를 실제 출력 크기에서 읽을 수 있게 고정한다. 180 mm 폭을 600 dpi로 저장할 때 예상 PNG 폭은 약 4252 px이다. 이 예시는 그림 규격이며 과학적 승인 기준이 아니다.

데이터 필드에는 적어도 source/group/spot/model/observable/unit/uncertainty_method/status/reason을 남긴다. null uncertainty나 missing detection을 zero로 바꾸지 않는다.

### 9.3 export가 하는 일과 하지 않는 일

export는 선택·검토한 frozen result와 figure spec을 읽고 기존 출력기를 호출한다. 저장 버튼 안에서 fit, bootstrap, candidate discovery, baseline 재선택을 실행하지 않는다. 일반 저장과 기존 publication sensitivity 계산 경로를 별도 메뉴와 설명으로 구분한다.

새 출력 디렉터리에 파일 inventory를 검증한 뒤 공개한다. 다른 곳으로 output path를 바꾸거나 DPI만 바꾸면 수치 피팅이 재실행되지 않아야 한다. 입력이 바뀌어 결과가 stale이면 예전 결과를 현재 결과처럼 저장하지 않는다.

미해결 결과를 포함하는 audit/diagnostic archive와 논문 그림에 실제 채택한 결과를 명시적으로 구분한다. 기존 engine이 허용하지 않는 실패-only final result를 만들지 않는다.

## 10. 입력 검토의 실사용 보완

폴더 선택 후 파일별로 네 가지 상태를 구분한다: admission 가능, 필수 정보 부족, 충돌/중복, 분석 비대상. SIF 등 동반 파일을 ASC 수치 spectrum으로 중복 집계하지 않는다. unknown metadata 전체를 무조건 blocking으로 바꾸지 말고 해당 engine의 필수 조건에 맞춰 판정한다.

filename·footer·사용자 입력값은 출처별로 보관한다. 숫자가 다르다는 이유만으로 같은 물리량으로 단정하여 합치지 않는다. 특히 파일명의 um 토큰과 slit 정보, 레이저와 장비 중심파장 항목은 단위가 같아도 의미가 다를 수 있으므로 field semantics를 검토한다.

검토 화면에서 “무엇이 없어 어떤 분석을 못 하는가”를 보여 주고, 분석 가능한 uncalibrated/diagnostic 결과와 calibrated inference 요구조건을 나눈다. 빠진 보정값을 표본 스펙트럼 폭이나 파일명으로 만들어 넣지 않는다.

## 11. 수정 지점과 작업 순서

| 단계 | 우선 수정·재사용 지점 | 실제 완료물 |
|---|---|---|
| P0: 계약 매핑 | `docs/USER_WORKFLOW.md`, `docs/PANEL.md`, `run_spec.py`, `potential_response_types.py`, `batch_plan.py` | 현재값·과학적 불변량·승인/무효화/계산 단위 표, 누락된 test 목록 |
| P1: 사용자 흐름 | `sers_panel/sections/source.py`, `models.py`, `potential.py`, `results.py`, `session_workflow.py` | 세 검토 단계, 현재 적용 설정, 문제 목록, band별 처리 요약 |
| P2: 탐색 evidence | 기존 `fitters.py`, `cpa_band.py`, `potential_response.py`와 adapter | 기존 numerical policy를 보존한 history/예산·종료 이유 노출; 새 정책은 opt-in |
| P3: 복구·재사용 | `cpa_batch_cache.py`, `cpa_checkpoint.py`와 기존 identity/runtime modules | CC/CN 단위에 맞는 invalidation, 현재 권한의 명시적 restore, stale worker 검증 |
| P4: 출력 | `frozen_export.py`, `potential_response_reporting.py`, 기존 publication/render modules | figure review, no-refit export, PDF/PNG/data/inventory 일치 |
| P5: 검증 | 기존 관련 tests와 별도 승인된 real runner | 회귀·합성·지정 Ag/CPA evidence, 실패·미실행 범위를 포함한 receipt |

위 파일명은 현재 경로다. 새 클래스·sidecar를 추가해야 한다면 기존 객체로 표현할 수 없는 책임을 먼저 설명한다. unknown field를 거부하는 기존 settings JSON에 제안 정책 키를 그냥 끼워 넣지 않는다. 새 schema는 버전과 round-trip·legacy 호환 시험이 필요하다.

캐시·checkpoint·ledger를 신규로 처음부터 구현하는 티켓은 만들지 않는다. 해당 기능의 현재 호출 경로와 테스트를 먼저 확인하고, 실제 부족한 연결 또는 검증만 범위에 넣는다.

## 12. 검증 명세

이 표는 실행 결과가 아니라 향후 acceptance test의 제안이다. 기존 임계값을 확인하지 않은 임의 수치로 대체하지 않는다.

| ID | 시험 | 통과 조건 |
|---|---|---|
| T01 | default 경로 regression | 모델·입력·seed·배경·기준 불변. deterministic 동일 환경에서는 기존 결과 보존; 플랫폼 차이의 허용오차는 사전 정의 |
| T02 | A recovery prefix와 gate | 기존 3-round/6-round prefix 계약, scope 제한, eligible/quality-only/saturation/missing-information 정책 보존 |
| T03 | 낮은 손실의 flagged 후보 | 더 나쁜 eligible 후보만 남겨 문제를 숨기지 않음 |
| T04 | 전체 모델 처리 | 앞 모델 적격으로 뒤 모델 비교를 생략하지 않음; 미실행은 명시 |
| T05 | AIC 비교 context | 다른 record/window/objective 점수를 합산·순위화하지 않음; budget 차이와 context 차이를 구별 |
| T06 | 독립 start vs warm restart | 동일 start의 추가 실행을 독립 start로 세지 않음; seed 순서가 UI 조작에 무관 |
| T07 | mixed band status | CC 적격/CN 실패 사례를 전체 성공으로 표시하지 않음 |
| T08 | CN group invalidation | group 일부 입력 변경 시 공유 결과가 잘못 재사용되지 않음 |
| T09 | CC selective reuse | 완전히 동일한 CC record evidence를 불필요하게 재피팅하지 않음; 종속 통계는 갱신 |
| T10 | stale approval | source bytes, 관련 metadata, bounds, roles 변경 후 이전 승인·결과 저장이 거부됨 |
| T11 | view-only action | 탭·정렬·DPI 변경으로 native input·selected IDs·fit result가 바뀌지 않음 |
| T12 | 취소·late completion | 퇴역 generation 결과가 현재 상태를 복원하지 않음; 요청/완료 상태 구분 |
| T13 | checkpoint integrity | 선택한 checkpoint의 누락/변조/unknown schema 거부, 과거 permission 자동 채택 없음 |
| T14 | no-refit export | 테스트에서 fitter/validation 호출을 감시하고 일반 save·rerender의 호출 수 0 확인 |
| T15 | 출력 규격 | figure/result ID 일치, 실제 PNG pixel dimension과 DPI, PDF clipping/font/legend, CSV 단위·NA 검증 |
| T16 | source read-only | 입력 파일 내용·상대 파일 목록 불변, output이 입력 탐색에 재편입되지 않음 |
| T17 | 과학적 실패 유지 | 다중해·unavailable uncertainty·2176 불검출·단일 SPOT SD 불가가 성공/0으로 바뀌지 않음 |
| T18 | 권한 분리 | 원자료 보기·source 검증·피팅·validation·export를 해당 승인 범위 밖에서 호출하지 않음 |

### 12.1 합성·회귀 자료

고정 fixture로 noise-free/small-noise 동작만 확인하지 않는다. 겹침·약한 성분·background mismatch·bounds·noise 미수렴·budget exhaustion·다중해·missing metadata·중복 source·취소를 포함한다. 새 expanded-search 정책의 튜닝 자료와 단순 regression 자료를 구별한다. 보호된 holdout은 건드리지 않는다.

### 12.2 지정 Ag/CPA 실측 검증

실행 전에 source manifest, cohort와 선택 band/모델, 허용된 미확인 metadata, calibration 상태, budget, comparison baseline, 새 output path를 제출하고 별도 승인을 받는다. 실행 후 모든 record/band의 분모·실패·제외를 기록한다.

같은 default policy의 UI-only 변경은 수치 결과가 바뀌지 않아야 한다. 별도 승인된 numerical-search 변경에서 해가 개선되면 단순히 “새 결과가 옳다”가 아니라 objective·candidate history·eligibility·center/width/area·uncertainty 차이를 보고한다. 그림이 매끄러워졌다는 이유만으로 통과시키지 않는다.

### 12.3 성능

admission, hash/identity, candidate discovery, fit, noise iteration, sensitivity/bootstrap, render, serialization/publication을 분리 측정한다. 객관적인 처리 시간 증거 없이 “2배 빠름”이나 “몇 분 안에 완료”를 약속하지 않는다. 순수 UI 작업과 expensive numerical job의 호출 수를 별도로 센다.

## 13. 최종 완료 조건

현재 기능을 보존했다는 서술만으로 완료하지 않는다. 관련 source diff, test, 결과 receipt로 연결한다.

1. Panel A/C의 의미·기존 과학적 기준·독립 CPA 경로가 보존된다.
2. 기본 예산과 선택적 확대 예산이 적용 설정 및 실제 이력에 보인다.
3. 동일 모형 내 후보 탐색과 모형 간 AICc/BIC 선택이 분리된다.
4. 세 단계의 검토 대상이 명확하고 입력 변경 시 종속 승인이 무효화된다.
5. 작업 종료, 수렴, 적격성, 사용자 검토, export 성공을 별도로 보고한다.
6. 미해결 결과의 이유·후보·다음 검토 항목이 남고 실패를 숨기지 않는다.
7. 선택적 재실행은 실제 공유 파라미터와 cache identity 단위를 따른다.
8. 검토한 frozen result에서 PDF·600 dpi PNG·수치 데이터가 나오며 일반 저장은 재피팅하지 않는다.
9. 합성/회귀와 지정 실측 검증을 구분하고, 실측 실행 전 필요한 입력·보정·별도 승인을 지킨다.
10. holdout 접근 0, 입력 수정 0, 기존 결과 덮어쓰기 0을 검증 가능한 범위로 보고한다.

## 14. 확인한 1차 자료

모든 저장소 자료는 위 commit을 기준으로 읽었다. 소스 일부를 읽은 경우 그 범위를 아래에 표시한다.

- `README.md`: 현재 Panel 전환, 공통 core, 별도 분석 경로.
- `docs/USER_WORKFLOW.md`: A/B/C, source review, 역할·모형·승인, 해석·저장.
- `docs/PANEL.md`: 읽은 구조·폼 제출·ID selection·worker/폴링·stage gate 부분.
- `docs/ITERATIVE_FIT_RECOVERY.md`: A의 3→6 정책, 기본 선별 예산, 제한·이력.
- `docs/CPA_BAND_COMPARISON.md`: 독립 모델·bounded search·component-count·fallback 정책.
- `docs/POTENTIAL_RESPONSE.md`: 읽은 입력·모형·objective/noise·관측량·불확도·실행/출력 부분.
- `sers_core/run_spec.py` (1–240): immutable normalized input boundary, 현재 설정 요약.
- `sers_core/batch_plan.py` (1–220): per-band/record 상태와 source identity.
- `sers_core/cpa_batch_cache.py`: CC record/CN group cache, current-cohort/epoch checks.
- `sers_core/cpa_checkpoint.py`: append-only checkpoint store와 immutable assets.
- `sers_core/potential_response_types.py` (1–205): BandRole와 C의 기본 settings.
- `sers_core/session_workflow.py` (1–175): task-local state와 private worker/poll 계약.
- `sers_core/frozen_export.py` (1–150): immutable result payload.
- SciPy 공식 `scipy.optimize.least_squares` 문서: local minimization, termination/success, evaluation-count 의미.
- Panel 공식 “Modify Bokeh Models” 문서: document lock과 올바른 thread에서의 UI 갱신.

이 자료 목록은 전체 저장소 audit 또는 해당 코드의 실제 실행 검증을 의미하지 않는다.
