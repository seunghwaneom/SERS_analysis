# Panel A/C 계획서 비평 검토 및 개정 지시

## 판정과 범위

판정: **계획서 수정 필요. 비평의 일괄 수용이 아니라 아래 보정된 수정안을 반영한다.**

대상 원문: `deep-interview-sers-panel-ac-evolution-plan-20260921.md`.
저장소 소스 확인 기준: `8afb776ab200d2f707ec50081f2ddd442a85b6bd`.
이 문서는 원본을 변경하지 않은 별도 개정 메모이며, 구현 또는 실행 승인이 아니다.

이번 검토는 첨부 계획서의 내부 일관성, 지정 commit의 선택한 소스 구간, 공식 외부 문서/소스에 근거한다. 저장소의 전체 호출자 검색, 로컬 uncommitted 변경 확인, 앱 실행, pytest, 피팅, bootstrap, 실측 재분석, 실제 출력 파일의 렌더·바이트 시험은 수행하지 않았다. 기존 계획서의 S/A/L 라벨 전체를 이번에 재검증한 것으로 읽으면 안 된다. 아래 설계 및 시험 추가안은 P이다.

## 1. 12개 지적에 대한 처리

| 번호 | 처리 | 반영 내용 |
|---|---|---|
| 1 | 수용, 범위 보정 | A/C result reference를 정의하는 W0-I를 W2/W4 이전에 배치한다. W3의 audit 변화가 ID를 바꾸는 것 자체가 오류는 아니지만, 그 규칙과 승인 무효화가 미정인 것은 착수 전 공백이다. |
| 2 | 수용 | W0-L과 T19로 B/CLI/Tk/Jupyter 및 직접 API의 계약을 명시한다. 모든 진입점이 SessionWorkflow를 공유한다고 추정하지 않는다. 신규 검토 저장 adapter 또는 기존 의미를 보존하는 명시적 opt-in 경계를 택한다. |
| 3 | 수용, 모순보다 미정 경계로 표현 | 현재 세션 저장이 허용하는 명시적 원자료 재해시 범위를 정한다. 원자료 재파싱/재입력과 무결성용 byte 읽기를 구분하고, source-free checkpoint 열람 및 portable report loader에 재해시를 강제하지 않는다. |
| 4 | 수용 | 제한 검색의 미발견을 전체 연결 부재로 승격하지 않는다. 허용된 제품 소스와 진입점 목록을 완전히 열거한 정적 검색을 후속 read-only 작업으로 지정한다. 봉인 evidence/holdout은 검색에서도 제외한다. |
| 5 | 부분 수용 | W1은 CPA binding/cache/checkpoint의 선행 조건이다. A/C result identity 선행 작업을 대신하지 않는다. 캐시의 속도 주장은 측정 뒤로 제한하되 checkpoint의 무결성·복구 가치를 속도 향상만으로 평가하지 않는다. |
| 6 | 전제 수정 후 수용 | 현재 C는 start별 다른 noise에서 나온 WRSS를 최종 후보 순위로 혼합하지 않는다. 공통-noise final pass와 log-determinant 포함 모델 점수가 이미 있다. 구현 변경보다 비교 context를 UI/history에 명시하는 작업이다. |
| 7 | 부분 수용 | 제공된 과거 lag-1 수치와 그 워크플로는 미검증이다. CPA에 이미 residual_lag1 필드가 있다. 기존 진단을 재사용해 AICc/BIC 옆에 노출하고 raw/standardized/whitened residual을 구분한다. |
| 8 | 판정 규칙 수정 | 관측한 두 후보의 차이가 SE보다 작다는 사실로 추가 탐색이 불필요하다고 결론 내리지 않는다. 유효 후보, 동일 estimand, 사전 정의한 절대 허용차와 신뢰 가능한 불확도, start-order 민감도를 함께 평가한다. |
| 9 | 수용 | method 외에 uncertainty_kind, confidence_level, 필요시 scale_factor와 interval endpoints, scope/status/reason을 명시한다. SE를 68% CI로 자동 변환하지 않는다. |
| 10 | 대부분 수용, 기존 기능 재사용 | PNG density 양자화와 Agg 정수 절삭은 고려해야 한다. 정확한 mm, 정수 pixel, 정확한 dpi의 우선순위를 정한다. fonttype=42와 기본 글꼴 하한은 이미 있으므로 실제 산출물 검증에 연결한다. |
| 11 | 위험 수용, 해결 방식 수정 | C의 기존 no-replace primitive를 우선 재사용/일반화한다. CPA는 preflight 이후 os.replace를 사용한다. mkdir+manifest-last는 디렉터리 원자 공개와 다른 프로토콜이므로 자동 채택하지 않는다. 동기화 경로 여부는 경로명으로 확정하지 않는다. |
| 12 | 수용 | band lifecycle의 상호 배타적 개수와 사용자 review/export 축을 분리하고 합계 불변식을 정의한다. 기존 style 수치와 실제 최종 artist/페이지 검사를 연결한다. 목표 저널이 없으므로 특정 저널 규정 준수를 주장하지 않는다. |

## 2. 새 선행 단위 W0-I: result/evidence reference 계약

### 책임과 소유권

A/C의 새 reference는 기존 workflow의 공개된 불변 결과 snapshot에 붙이는 최소 값 객체/명시적 projection이다. 새로운 결과 관리자, 실행 관리자 또는 ledger를 만들지 않는다. CPA의 기존 `FrozenExport.result_sha256`와 checkpoint identity 의미는 변경하지 않는다.

W0-I는 다음을 문서와 시험 표로 확정한다.

- 경로별 결과 projection과 schema version.
- 포함 필드: 입력 및 과학적 context 정체성, 모델·적합 결과, 과학적 상태와 불확도 등 해당 경로의 의미상 결과.
- 제외 필드: 출력 경로, figure 선택, UI wording, volatile 저장 시각. 단, 기존 공개 hash를 이런 규칙으로 소급 재정의하지 않는다.
- 정규화: UTF-8/canonical JSON, object key 정렬, 숫자·null 처리, schema-specific validation. 수치적으로 의미 있는 record/group 순서는 임의 정렬하지 않는다.
- W3 start audit, 진단과 코드 revision이 어떤 reference에 포함되는지. 변경 필드를 무조건 무시하는 permissive hash를 쓰지 않는다.
- 결과 공개 시점, receipt 생성 시점, 변경 시 과거 snapshot 보존과 새 reference 발급 규칙.

### 권장 최소 분리안 [P]

`result_ref`와 `evidence_ref`를 구분할 수 있다. result_ref는 정의한 결과 content/context를, evidence_ref는 완전한 start/audit/진단·provenance snapshot을 묶는다. 이때 **result review receipt는 두 reference를 함께 승인**해야 한다. 진단을 결과 해시에서 제외했다는 이유로 review를 그대로 유지하면 안 된다.

W3가 탐색 이력만 추가해도 evidence_ref가 바뀌고 해당 evidence를 검토한 receipt는 갱신 대상이다. W3가 적격성·선택 모델·불확도를 바꾸면 result_ref도 바뀐다. 기존 identity가 전체 코드 revision을 포함하는 경우 소스 변경으로 ID가 바뀌는 것은 정상일 수 있다. 동일 수치 결과를 모든 코드 revision에서 동일 ID로 만들겠다고 약속하지 않는다.

대안으로 완전한 결과+audit를 단일 versioned reference에 묶을 수도 있다. 어느 선택이든 **W3의 schema 정책을 W0-I에서 먼저 확정**하고, 과거 ID/receipt를 재기록하지 않는다. 새 hash 계층을 도입한다면 기존 객체만으로 부족한 책임을 설명한다.

### T20 [P]

같은 승인된 projection은 같은 reference, key 삽입 순서는 영향 없음, 의미 있는 native/record 순서는 보존, figure-only 변화는 수치 identity 불변, audit-only 변화는 evidence-bound review 무효화, 결과·과학적 상태 변화는 dependent review 무효화, 과거 ID 정의와 asset inventory는 불변. 비교는 고정 schema/environment 조건으로 한정한다.

## 3. 새 선행 단위 W0-L: 진입점 characterization

T01에는 일반 default regression이 있으므로 회귀 시험 자체가 없다고 표현하지 않는다. 누락은 **B/CLI/Tk/Jupyter별 진입점·기본값·출력·reader 호환성을 명시적으로 매핑한 시험**이다.

T19 [P]를 추가하거나 T01에 동일하게 명시적인 하위 ID를 추가한다. 각 진입점의 callable signature, defaults, parsing/dispatch, output layout/schema, 현재 필수 approval, 기존 v1 보고서 읽기, 정상 오류 경로를 매핑한다. notebook은 텍스트/JSON·cell 호출 경로를 읽되 실행하지 않는다.

현재 일부 Tk import 구간은 `recording.export_and_record_nir` 등 직접 core 경로를 참조한다. 이것은 전체 호출 chain 확인이 아니며, Tk/CLI가 모두 `SessionWorkflow.export_result`를 호출한다고 단정하는 근거가 아니다.

신규 검토 저장 경계는 core/workflow에 두고 Panel이 그 경계를 호출하도록 한다. Panel UI에서 boolean 승인값만 만들어 lower-level writer를 호출하는 설계는 피한다. 기존 direct API에 Panel-only receipt를 강제하지 않는다. 단, 기존 no-clobber 약속을 위반하는 race는 보존해야 할 정상 동작이 아니다. 그런 안전성 변경은 계약 보정으로 명시하고 정상 legacy 행위와 별도 검증한다.

신규 package schema와 기존 report schema를 구별한다. “unknown schema 거부”는 정상 지원하던 v1 report를 설명 없이 못 읽게 만들라는 뜻이 아니다. 명시적 구버전 reader 계약을 유지하는 것과 무검증 fallback/자동 migration은 다르다.

## 4. 저장 승인과 source-currentness

확인된 현재 호출은 다음과 같다 [S].

| 경로 | 확인한 동작 | 남은 확인 |
|---|---|---|
| C 현재 workflow export | ancillary bindings 확인, review가 있으면 source-currentness 확인, 그 후 frozen report writer 호출 | 실제 승인 문구와 export receipt의 byte-read 범위 결합 |
| CPA 현재 workflow export | plan.verify_sources_current 이후 frozen assembly/write | 실제 validator의 모든 파일 범위와 예외 처리 경계 |
| A export_result | 확인한 상위 함수에는 명시적 원자료 재해시 호출 없이 ordinary writer 호출 | _require_controller와 lower-level writer 전체에서 currentness가 어떻게 보장되는지 추가 mapping |
| C portable report writer/loader | 문서와 확인한 경로는 frozen payload/report 중심, 원자료 재피팅 없음 | 새 figure adapter가 이 특성을 유지하는지 시험 |
| CPA checkpoint viewer | 기존 source-free selected reader 계약 유지 | 새 UI adapter가 source 읽기를 추가하지 않는지 시험 |

새 저장 승인은 다음 의미를 명시한다 [P].

> 현재 검토된 manifest에 포함된 원자료/ancillary 파일의 변경 여부를 읽기 전용으로 확인하고, 검토한 frozen result를 지정한 새 출력 경로에 저장합니다. 새 원자료 탐색·재파싱·피팅·bootstrap은 실행하지 않습니다.

원자료 byte 읽기 범위는 명시적 manifest와 그 검증 의존성으로 제한한다. 원자료 검증 실패 시 재로딩·재피팅 또는 다른 checkpoint 선택으로 자동 복구하지 않는다. 검증 시각의 currentness와 이후 영구 불변을 혼동하지 않는다.

현재 입력에 대한 저장과 역사적 report의 source-free 열람을 분리한다. source에 접근할 수 없을 때 현재 저장 검증을 조용히 생략하는 fallback은 추가하지 않는다. 역사적 frozen result의 별도 재출력이 필요하면 그것은 기존 지원 여부와 명시적 scope를 먼저 확인할 선택 기능이다.

T14의 zero-call 대상은 discovery/fitter/과학적 validation/bootstrap/sensitivity다. schema/hash/inventory/currentness 검사는 제외하지 않는다. T18은 각각의 권한 범위를 검증한다.

## 5. W1/W5/W6의 실제 순서와 근거

W1의 우선 이유는 CPA의 실행 계획과 acquisition binding을 cache/checkpoint validator에 맞게 고정하는 것이다. W1은 A/C 결과 reference를 정의하지 않으며 W0-I를 대체하지 않는다.

freeze/enrich/refreeze 패턴을 적용한다면 중간 plan은 private construction artifact이다. 중간 ID가 UI/poll, receipt, 결과 export 또는 checkpoint에 공개되어서는 안 된다. 최종 plan에 결합되는 승인과 설정의 의미가 construction 과정에서 달라지지 않는지 시험한다.

T01은 별도로 구분한다.

- 수치 regression: 같은 모델·입력·기본 예산·seed와 과학적 결과를 비교.
- identity regression: 변경을 의도한 필드와 바뀌어야 하는 ID를 명시. 모든 해시 차이를 무시하지도, 의도된 metadata/schema 변화까지 실패로 만들지도 않음.

W5의 성능 목표는 cold/warm cache, fit 절감 호출 수, hash/serialization 비용 등을 승인된 fixture에서 측정한 뒤 주장한다. W6는 재시작·무결성·사용자 작업 보존의 가치도 평가한다. 속도 향상이 없다는 이유만으로 복구 기능을 불필요하다고 단정하지 않는다.

후속 정적 검색은 whitelist로 제품 `.py`, 진입 script/launcher, package re-export, 해당 notebook cell text와 import/dispatch 설정을 포함한다. snapshot 파일 목록·제외 경로·symbol 검색식을 기록하고 holdout/봉인 evidence는 열지 않는다. 이런 검색 뒤에도 동적 연결의 완전한 부재를 증명했다고 표현하지 않는다.

## 6. C 목적함수: 버그 추정 대신 이미 있는 비교 경계 보존

### 이번에 확인한 소스 [S]

`potential_response.py::_fit_model`은 각 noise iteration에서 모든 start를 같은 `_Noise` 상태로 푼다. 최종 공통-noise pass가 있고, 선택 winner와 noise의 일관성을 확인하는 bounded 추가 단계가 있다. noise 미수렴과 optimizer 미수렴은 별도 flags로 남는다.

`_ModelProblem.evaluate`의 목적함수는 `WRSS + penalty`이다. 동일 모델·동일 관측치·동일 noise·동일 penalty 정의 아래의 final-pass 후보 비교에 사용한다. 서로 다른 noise iteration의 낮은 숫자를 하나의 최저 후보로 뽑으면 안 된다.

선택 모델 결과에는 다음을 별도로 저장한다.

- WRSS, penalty, objective
- covariance log-determinant
- `neg2_log_likelihood`
- 기존 nominal/penalized-fit scope의 AICc/BIC
- noise와 optimizer의 수렴 및 상태

현재 보고되는 식은 다음 형태다.

`neg2_log_likelihood = objective - penalty + logdet + n * log(2*pi)`

즉 likelihood의 σ 정규화가 이미 logdet를 통해 포함된다. 이를 UI에서 RSS 기반으로 재계산하거나 모든 objective를 하나의 새 점수로 통일하지 않는다.

### 계획 보강 [P]

W3/결과 evidence에 objective kind, comparison context, noise state, penalty policy, final-pass 여부를 노출한다. 같은 noise state 안의 비교와 서로 다른 상태의 history를 구별한다. C의 기존 비교를 교체하는 항목으로 만들지 않는다.

`noise_max_iterations=5`는 실제 모든 solve 횟수의 상한이 아니다. final pass와 consistency check의 재해석 단계를 포함하여 실제 work를 기록한다. 이 관측은 계산을 실행한 측정이 아니라 코드 구조 확인이다.

T05 하위 시험으로 common-noise final candidate 비교, cross-iteration UI 순위화 금지, logdet 포함 score 유지, 미수렴 상태 유지, 현재 가중/penalty 의미 보존을 둔다. 모두 NOT RUN.

## 7. 잔차·O1·불확도

### 잔차 [P, 기존 값 재사용]

사용자가 제시한 lag-1 평균 0.26/0.39는 이번에 원보고서나 데이터로 확인하지 않았다. 다른 `physical_fit.py` 결과를 현재 A/CPA/C에 전이하지 않는다. 숫자가 0이 아니라는 사실만으로 모든 likelihood 기반 AICc/BIC 비교가 성립하지 않는다고 판정하지 않는다.

CPA의 `BandModelFit.residual_lag1`은 이미 존재한다. C는 raw residual과 whitened residual을 보관하고 기존 report에 residual/ACF 표현이 있다. 우선 이 값들의 계산 정의와 UI 연결을 확인한다.

모델별 표시에는 residual kind, 관측 window, n_points와 사용 pair 수, raw/standardized/whitened ACF의 구분, unavailable reason을 포함한다. native pixel gap과 record 경계를 가로질러 임의의 lag-1 쌍을 만들지 않는다. 평균 하나로 모든 SPOT 상태를 덮지 않는다. 새 진단 계산이 필요하면 fit/result evidence 단계에 명시적으로 포함하며 저장 버튼에 추가 분석으로 숨기지 않는다.

### O1 [P]

비교 대상은 같은 관측·모델·estimand·component identity 아래의 유효한 후보다. `best_finite`가 미수렴 또는 식별 불가이면 존재를 보존하되 정상 uncertainty 비교 후보로 승격하지 않는다.

평가는 사전 승인한 절대 estimand 차이 허용치, 신뢰 가능한 uncertainty의 종류·scope, 시작점 순서/seed에 대한 민감도, objective 개선·추가 비용을 함께 사용한다. 같은 데이터에서 얻은 후보 간 차이를 독립 표본 검정처럼 다루지 않는다.

미실행 start의 가능성을 관측된 history로 배제할 수 없다. 차이가 작을 때의 결론은 “지정된 development 조건에서 추가 탐색의 관측 이득이 제한적”까지다. 큰/불안정 SE 또는 unavailable uncertainty는 O1 불필요의 증거가 아니다.

새 정량 threshold는 이 메모에서 정하지 않는다. 실제 O1 실험은 계속 별도 승인 대상이다.

### uncertainty 필드 [P]

`uncertainty_method`에 더하여 다음 의미를 엄격히 정의한다.

- `uncertainty_kind`: standard_error / standard_deviation / confidence_interval / unavailable 등 실제 지원 종류.
- `confidence_level`: CI에서만 실제 값. SE/SD는 null.
- `scale_factor`: 실제 ±k·SE/SD 표시가 있을 때만 사용. 이것을 CI 수준으로 해석하지 않음.
- `uncertainty_value` 또는 `lower`/`upper`: 실제 저장된 값과 단위.
- `uncertainty_scope`: local-model-conditional, between-SPOT 등 기존 provenance.
- `status`, `reason`, 필요한 model/record/group identity.

CI가 없는데 자동으로 1.96을 곱해 만드는 변환은 추가하지 않는다. 서로 다른 uncertainty 종류를 같은 error-bar legend로 합치지 않는다. 기존 scope/불확도 정의는 유지한다.

## 8. 출력 규격과 no-replace

### PNG/PDF [공식 자료 및 소스 확인]

PNG pHYs의 density는 metre당 정수 pixel 수다. 600 dpi를 nearest-integer density로 저장하면 23622 px/m, 해석값은 599.9988 dpi다. `== 600.0`이 아니라 pHYs의 unit과 양 축 density, 양자화에 따른 허용오차를 검증한다. 예를 들어 dpi float 비교의 허용차 0.013 dpi는 0.5 px/m 양자화 한계 0.0127 dpi에 대응하는 제안이며, 실제 writer contract를 먼저 고정한다.

프로젝트 direct lock은 matplotlib 3.11.1을 지정하며, 해당 공식 tag의 RendererAgg는 width/height를 int로 전달한다. 실제 사용자 환경이 그 lock으로 설치되었는지는 미확인이다.

180 mm, 600 dpi의 nominal width는 4251.9685... px이고, nearest rounding은 4252 px다. 85 mm는 2008 px다. 반대로 4252 px / 600 dpi를 같은 figure 크기로 사용하면 180.001333... mm이며, 2008 px / 600 dpi는 85.005333... mm다. 정확한 mm와 정확한 정수 pixel 및 density를 동시에 강제하지 않는다.

권장 규칙 [P]: PDF 물리 크기를 승인한 mm로 정하고, PNG는 nearest pixel 크기와 density 양자화 오차를 선언한다. 또는 pixel-first 크기를 승인하고 유도된 PDF mm를 명시한다. 구현자는 둘 중 명시적으로 택해 page/pixel 크기를 검증한다. figsize 역산만으로 한 pixel 차이가 절대 없다고 보장하지 않는다.

고정 출력에서는 tight crop을 해제하고 scoped rc 설정과 최종 byte 크기를 확인한다. 기존 C writer는 tight crop이므로 새 fixed-page adapter가 이 동작을 구별해야 한다. 기존 shared publication context에는 `pdf.fonttype=42`, 기본 8 pt 및 7 pt 미만 거부, axes linewidth 0.8가 있다. 이 기능을 없는 것으로 계획하지 않는다. 최종 text artist/legend/tick/math glyph, font embedding, PDF page와 clipping 검증은 별도다.

목표 저널이 정해지지 않았으므로 저널별 적합을 주장하지 않는다. 현재 style 기준을 기본 검사 대상으로 쓰고, 저널 preset은 지정되었을 때 공식 규격에 맞춰 별도 확정한다.

### Commit [S 및 P]

C의 기존 `_atomic_rename_noreplace`는 Windows os.rename, Linux renameat2의 no-replace flag, macOS renamex_np의 exclusive flag를 사용하며 미지원 환경에서 실패를 반환하는 구조다. `_publish_staging`은 이 helper를 사용한다. 실행 성공은 이번에 확인하지 않았다.

CPA `write_frozen_export`는 preflight에서 destination.exists()를 확인한 뒤 staging을 만들고 마지막에 os.replace(stage, destination)를 호출한다. 따라서 preflight와 commit 사이에 destination이 생기는 경우의 no-replace 요구를 만족하는지는 별도이며, Unix의 빈 디렉터리 교체 가능성을 코드 수준 위험으로 기록한다. 이는 실행으로 재현한 결과가 아니다.

우선 C primitive의 재사용/공유 가능성을 검토한다. 필요한 범위에서 한 helper를 공통화하되 existing callers의 정상 동작 및 실패 의미를 보존한다. 새 저장 관리자를 만들지 않는다.

mkdir로 destination을 선점하고 manifest를 마지막에 쓰는 대안은 output directory가 먼저 보이는 **protocol-level completion** 방식이다. 기존 원자적 디렉터리 공개의 동일 구현으로 표현하면 안 된다. 채택하려면 모든 reader의 완료 조건, partially written manifest, crash state, cleanup, durability를 따로 설계·검증해야 한다. 이번 계획에서 자동 fallback으로 넣지 않는다.

T16에 pre-existing empty/nonempty directory, dangling link/alias, preflight 이후 destination 등장, 파일 잠금/지원되지 않는 filesystem, 취소·실패 시 기존 결과 불변을 경로별로 매핑한다. crash consistency와 power-loss durability를 구분하고, fsync 등 근거 없이 후자를 보장한다고 쓰지 않는다.

`D:/Google/...`만으로 Drive 동기화가 활성이라고 확정하지 않는다. 비동기화 로컬 staging/output은 승인 가능한 운영 제안이다. 입력 이동, 새 출력 경로 강제, 클라우드 업로드는 하지 않는다.

## 9. 상태 개수 불변식 [P]

기본 lifecycle 개수는 요청한 동일한 논리적 band unit 집합에서만 계산한다.

`N_requested = N_not_run + N_running + N_completed_eligible + N_completed_review_required + N_failed + N_cancelled`

이 여섯 항목은 상호 배타적이다. `completed_review_required`는 기존 수치 적격성/검토 필요 상태이며, 사용자가 아직 읽지 않았다는 user-review 상태와 같지 않다.

`N_terminal = N_completed_eligible + N_completed_review_required + N_failed + N_cancelled`

`processed`라는 모호한 이름은 제거하거나 위 terminal/attempted 중 무엇인지 명시한다. 취소가 시작 전에 발생할 수 있으므로 terminal을 실제 시도 횟수로 간주하지 않는다. attempted가 필요하면 기존 시작 event/evidence를 확인하며 새 근거를 발명하지 않는다.

사용자 review와 export 성공은 별도 축이다. review 가능 범위, 완료/대기/적용 불가의 분모를 별도로 정의한다. 같은 band가 수치 적격이면서 사용자 review 대기인 것은 정상이다.

CN 하나의 joint job이 여러 record-band ledger 행을 채울 수 있다. logical band units와 실제 numerical jobs는 별도 개수로 표시한다. 같은 fit을 record 수만큼 실행한 것처럼 세거나 서로 다른 분모를 합산하지 않는다. intake 거부/분석 비대상 개수는 실행 요청 분모 밖의 별도 admission ledger로 유지한다.

T07에 각 합계, 혼합 CC/CN 상태, 시작 전 취소, 사용자 review 대기, CN group의 logical/execution count 구분을 추가한다.

## 10. 개정 작업 순서

1. W0-L: 기존 진입점·schema·호환성 characterization 목록과 T19.
2. W0-I: A/C/CPA reference 소유권·projection·audit 정책 및 T20. 이 단계에서 W3 필드가 receipt에 미치는 영향을 확정.
3. W2: 위 reference를 사용하는 review/invalidation. W3의 audit 구현은 정한 schema 경계 안에서 별도 작은 변경으로 병행 가능.
4. W4a/W4b/W4c: 기존 writer/primitive를 재사용한 fixed-page, reviewed export, uncertainty fields. W0의 계약 뒤에 배치.
5. CPA 별도 의존선: W1 최종 binding → W5 exact-unit reuse → W6 current-authority restore. W2와 authority 연결. 성능은 실제 승인된 측정 뒤 주장.
6. Q1과 O1은 계속 조건부 qualification/추가 승인 항목. 현재 구현 필수 범위를 확장하는 구실로 쓰지 않음.

수정된 계획은 각 항목에 source → 확인된 공백 또는 미확인 경계 → 최소 파일/심볼 변경 → 의존성 → test/assertion → 통과 조건을 유지한다. 이번 개정의 완료는 새 계획 문서의 일관성과 소스 추적성이다. 구현/과학/GUI/export PASS가 아니다.

## 11. 테스트 delta 요약 (모두 NOT RUN)

| ID | 보강 |
|---|---|
| T01 | 수치 불변과 의도된 identity/schema 변화 분리 |
| T05 | common-noise final pass, history context, core logdet/score 보존 |
| T07 | lifecycle 합계, user-review 독립 축, CN job/ledger 분모 |
| T10/T11 | result/evidence/figure 및 authority별 무효화 |
| T14/T18 | 원자료 무결성 byte 읽기와 재파싱/피팅 권한 구분 |
| T15 | uncertainty kind/level/scope, pHYs 양자화, page/pixel rounding, 실제 font/clipping |
| T16 | 경로별 commit-time no-replace, 동시 생성/실패/취소/alias |
| T19 [new] | B/CLI/Tk/Jupyter/direct API의 명시적 characterization 및 기존 reader 계약 |
| T20 [new] | versioned result/evidence reference와 audit 추가의 receipt 영향 |

## 12. 출처 및 검증 범위

원문: 첨부 계획서 §1, §2, §4–§5, W1–W6, O1, T01–T18, §10–§12, Appendix B. 원문 전체는 문서로 확인했으나 그 S/A/L 주장 전체를 저장소에서 재검증하지 않았다.

지정 commit에서 이번에 직접 확인한 주요 구간:

- `sers_core/potential_response.py`: 1000–1430 일부, 1360–1630, 600–870, 1620–1775. 공통 noise, objective, likelihood, 수렴과 비용 구조.
- `sers_core/frozen_export.py`: 148–346. 기존 result_sha256, result projection, preflight/os.replace.
- `sers_core/potential_response_reporting.py`: 1–180, 1180–1410, 1490–1583, 1584–1728. portable report, no-replace helper, writer, fixed-page와 다른 tight export.
- `sers_core/session_workflow.py`: 810–865, 1350–1398, 1638–1671. C/CPA currentness와 A export seam.
- `sers_core/cpa_band.py`: 1–140. 기존 residual_lag1와 모델 결과 타입.
- `sers_core/visuals.py`: 1–145. fonttype, font bounds와 현재 style.
- `sers_local_gui/app.py`: 1–150. 일부 import만 확인했으며 전체 legacy call graph의 증거가 아님.
- `requirements-lock.txt`: Matplotlib direct pin. 실제 사용 환경의 설치 버전은 미확인.

공식 외부 자료:

- W3C PNG Third Edition §11.3.4.3: pHYs unsigned integer density와 metre 단위.
- Pillow 공식 PngImagePlugin 소스: density/DPI 변환. 사용자 환경 Pillow 버전은 미확인.
- Matplotlib 공식 repository `v3.11.1/lib/matplotlib/backends/backend_agg.py:55–85`: int(width), int(height).
- Matplotlib 공식 savefig 및 font 문서: crop/DPI/font 의미.
- Python 공식 os 문서: rename/replace의 플랫폼·기존 destination 의미.

실행 또는 수치 자료 재분석으로 검증한 항목은 없다. 과거 파일럿 0.26/0.39, 로컬 동기화 여부, 전체 호출자 부재, 목표 저널의 특정 규정은 확인되지 않았다.
