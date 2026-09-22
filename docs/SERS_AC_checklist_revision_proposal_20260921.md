# Panel A/C 완료 체크리스트: 수정 제안본

## 상태와 근거 범위

이 문서는 `붙여넣은 마크다운(1)(5).md`의 W1–W6/Q1/O1 체크리스트를 원계획 및 직전 개정 메모와 대조하여 만든 **별도 수정 제안**이다. 원문 추출본을 대체하는 승인된 요구사항이나 구현·실행 허가가 아니다. 기존 파일은 수정하지 않았다.

문서 대조 기준:

- `붙여넣은 마크다운(1)(5).md`: 269줄. 원문 추출과 미채택 R 제안이 섞인 검토 대상.
- `deep-interview-sers-panel-ac-evolution-plan-20260921.md`: 계획 기준 commit `8afb776ab200d2f707ec50081f2ddd442a85b6bd`.
- `SERS_plan_review_addendum_20260921.md`: 직전 비평을 보정한 개정 메모.

이번에는 위 문서만 읽었다. 저장소 HEAD·호출자·현재 코드 동작을 새로 검증하지 않았고, 앱·pytest·합성/실측 피팅·bootstrap·출력 렌더링을 실행하지 않았다. 파일·심볼·기본값에 관한 내용은 해당 문서의 기준과 확인 범위를 승계한다. 과거 S/A/L 라벨을 이번 검증 결과로 승격하지 않는다.

## 1. 체크 표시와 승인 경계

- `[D:문서]`: 정의·의존성·시험 명세 등 문서 내용의 충족을 정적 대조로 확인한다.
- `[D:구현]`: 승인된 구현 이후 실제 diff·호출 경로·코드 계약을 읽어 확인한다. **planning-only 단계에서 새 구현 항목을 완료 처리하지 않는다.**
- `[X]`: 별도 승인된 실행과 그 증거가 필요하다. 실행 명령, 종료 상태, 출력, source revision, 관련 환경/fixture를 연결한다. 이 문서의 모든 X 항목은 **NOT RUN**이다.
- `[R1]` 등의 번호는 원비평의 출처다. 문구는 원비평이 아니라 직전 개정 메모에서 보정한 의미를 따른다. `[R+]`는 이번 또는 앞선 체크리스트의 추가 설계 제안이다. **태그는 승인 상태나 PASS를 뜻하지 않는다.**
- 문서 채택 여부, 구현 여부, 실행 증거 상태를 분리한다. S/A/L/P/U는 근거의 종류로 보존하고, 실행 증거를 별도로 붙인다.

최소 관리 필드: `requirement_id`, `origin`, `adoption_status`, `owner_work_item`, `design_evidence`, `implementation_evidence`, `execution_status`, `test_reference`.

모든 체크박스는 미체크로 시작한다. 이미 있는 기능이라도 현재 근거를 매핑한 뒤 충족 여부를 판단하며, 새 구현이 필요한 것으로 자동 분류하지 않는다. 계획서 채택으로 구현·시험 승인을 대신하지 않는다.

## 2. 공통 보존 계약

- [ ] 해당 단계의 문서 작성·구현·실행 승인 범위를 구분해 기록한다. 필요한 단계 이전에는 그 단계의 작업을 하지 않는다. `[D:문서]`
- [ ] 착수 시 허용된 read-only 범위에서 commit과 사용자 변경을 확인하고, 원계획의 줄·심볼 참조를 재확인한다. `[D:문서]`
- [ ] 기본값·threshold·모델·목적함수·전처리·보정·estimand·불확도·AICc/BIC 정책을 보존한다. active override를 기본값으로 덮지 않는다. `[D:구현][X]`
- [ ] A staged, 독립 CPA, C joint 경로를 합치지 않는다. B/CLI/Tk/Jupyter와 직접 API의 지원 계약은 W0-L/T19로 검증한다. `[D:구현][X]`
- [ ] C의 CC triplet 요구와 선택적인 2176 역할을 유지한다. 무관한 후보로 성분을 채우거나 C의 1·2성분 모형을 이 작업에 추가하지 않는다. `[D:구현][X]`
- [ ] native 정량 입력과 display 보간·평균을 분리한다. OCV, 실제 0 V, source/physical SPOT 정체성 및 미확인 metadata를 기존 규칙대로 구분한다. `[D:구현][X]`
- [ ] 새로운 실행 관리자·캐시·checkpoint store·ledger·UI framework를 중복 구축하지 않는다. 부족한 책임이 확인된 최소 adapter는 별도로 명시한다. `[D:구현]`
- [ ] 기존 테스트와 fixture를 우선 확장한다. 새 계약에 적합한 파일이 없을 때만 이유를 적고 집중된 테스트 파일을 추가한다. 중복 suite나 두 번째 test framework를 만들지 않는다. `[D:구현]`
- [ ] rollback 단위·의존성·정상 legacy 계약의 보존 방안을 문서화한다. 실제 rollback 후 작동 여부는 별도 실행 증거로만 판정한다. `[D:문서][X]`
- [ ] 입력 root·과거 출력·선택 checkpoint·사용자 문서를 보존하고, holdout/봉인 evidence를 검색에서도 제외한다. 확인한 범위와 기록상의 한계를 남긴다. `[D:문서][D:구현][X]`
- [ ] software, scientific, native GUI, user-review, export 상태를 분리한다. 문서 완료를 이 상태들의 PASS로 표시하지 않는다. `[D:문서][D:구현]`

## 3. W0-L: 레거시 진입점과 지원 schema 계약 [R2]

책임: W2/W4의 새로운 검토·저장 조건이 기존 정상 진입점을 우연히 변경하지 않도록 기준을 소유한다. 어떤 경로가 SessionWorkflow를 사용한다는 추정을 하지 않는다.

- [ ] B/CLI/Tk/Jupyter/direct API별 진입 파일·callable·signature·defaults·parsing/dispatch·출력 구조·필수 승인을 표로 정리한다. `[D:문서]`
- [ ] 지원하는 기존 report/package version과 reader 계약을 열거한다. 명시적으로 지원하는 구버전 읽기와 무검증 fallback/자동 migration을 구분한다. `[D:문서]`
- [ ] 허용된 제품 소스, 재수출, launcher, notebook cell text와 관련 설정을 목록화해 정적 검색한다. 검색식·대상·제외·미확인 동적 연결을 기록한다. `[D:문서]`
- [ ] 제한된 검색에서 호출자를 못 찾은 경우 “조사한 범위에서 미발견”으로 보고한다. 전체 미구현이나 완전한 호출 부재로 단정하지 않는다. `[D:문서]`
- [ ] T19: 경로별 signature/default/출력/정상 오류/지원 구버전 reader 및 새 Panel review 경계의 호환성 시험을 매핑한다. `[D:문서]`
- [ ] T19에 매핑한 시험을 승인된 환경에서 실행하고 경로별 결과와 미실행 범위를 기록한다. `[X]`
- [ ] 새 receipt 강제는 명시적인 reviewed-export adapter 또는 의미가 보존되는 opt-in 경계에 둔다. 단순 UI boolean만으로 승인 권위를 구현하지 않는다. `[D:구현][X]`

지원 계약 보존은 문서화된 no-clobber 보장을 위반하는 race까지 정상 동작으로 고정한다는 뜻이 아니다. 그런 수정은 일반 UX 변경과 구분해 계약 보정과 회귀 범위를 명시한다.

## 4. W0-I: result/evidence reference 소유권 [R1]

책임: W2/W3/W4보다 먼저 경로별 reference와 audit/schema 변경 영향을 확정한다. 신규 결과 관리자나 ledger는 만들지 않는다.

- [ ] A/C reference의 생성·공개 시점과 소유하는 기존 workflow snapshot을 정한다. CPA의 기존 result_sha256/plan_id 의미를 소급 재정의하지 않는다. `[D:문서]`
- [ ] 경로별 validated projection, schema version, 포함/제외 필드, 정규 직렬화, 숫자/null 처리, 의미 있는 record/group 순서를 명시한다. `[D:문서]`
- [ ] W3의 start audit·진단·코드 revision·volatile timing이 각각 어느 reference에 들어가는지 확정한다. `[D:문서]`
- [ ] 단일 versioned result+evidence reference를 택하거나, result_ref/evidence_ref를 구분한다. 둘로 나누면 result-review receipt는 **둘 모두에** 결합한다. `[D:문서]`
- [ ] audit-only 변경도 검토한 증거를 바꾸면 관련 receipt를 무효화한다. 결과 해시에서 audit를 제외했다는 이유로 기존 승인을 유지하지 않는다. `[D:문서][D:구현][X]`
- [ ] figure/output 변경으로 수치 reference를 바꾸지 않는다. 반대로 수치·상태·불확도·context 변화는 정한 규칙대로 새 reference와 종속 검토를 요구한다. `[D:문서][D:구현][X]`
- [ ] 과거 ID·receipt·패키지는 보존한다. 새 schema/reference 규칙을 과거 파일에 소급 적용하지 않는다. `[D:구현][X]`
- [ ] T20: 같은 projection의 결정성, object key 순서, 의미 있는 record 순서, figure-only/audit-only/scientific change, 과거 identity 불변을 시험한다. `[D:문서][X]`

새 코드 revision 때문에 ID가 달라지는 것과 수치 결과가 달라지는 것은 다른 판정이다. 모든 revision에서 같은 숫자는 반드시 같은 ID라는 약속을 하지 않는다.

## 5. W1: CPA plan acquisition binding

선행: 허용된 범위의 `tests/p1_checkpoint_support.py` 및 현재 binding 경로 확인. CPA cache/checkpoint의 선행 조건이며 A/C result reference 작업을 대체하지 않는다.

- [ ] `freeze_cpa_batch`의 production CC/CN plan에 필요한 acquisition_bindings를 현재 validator 계약에 맞게 연결한다. `[D:구현]`
- [ ] `cpa_statistics_plan_settings`, `_cpa_statistics_bindings.py`, 기존 freeze/검증 타입을 재사용한다. 새 run-spec/ledger를 만들지 않는다. `[D:구현]`
- [ ] 기존 source/role/model approval, metadata permission, exclusions 및 staged CN decision guard를 보존한다. `[D:구현][X]`
- [ ] identity는 실제 execution-spec을 사용하고 preset fingerprint로 대체하지 않는다. display/output은 수치 identity를 변경하지 않는다. `[D:구현][X]`
- [ ] two-freeze를 사용하면 중간 plan은 private construction 상태로만 유지한다. UI/poll/receipt/checkpoint/export에 공개하지 않는다. `[D:구현][X]`
- [ ] `test_p0_session_workflow_integration.py` 등에서 실제 production-frozen CC/CN plan이 기존 identity/checkpoint validator를 통과한다. `[X]`
- [ ] 승인·freeze 이후 source/metadata/spec가 달라진 경우 새 실행 전에 stale guard가 차단하고 numerical call을 하지 않는다. `[X]`
- [ ] T01을 수치 regression과 identity regression으로 구분한다. 의도된 binding/schema 변화는 명시된 ID 변화로 검증하고, 모든 hash 차이를 무시하지 않는다. `[D:문서][X]`

연결: T01/T08/T09/T10/T18. 기존 approval/permission/source-binding 테스트를 재사용한다.

## 6. W2: review evidence와 invalidation

선행: W0-L/W0-I 계약. W1은 CPA-specific plan binding이 필요한 부분에만 선행한다.

### Core 및 세 단계

- [ ] review/figure reference는 불변 값이며 기존 workflow가 소유한다. 두 번째 ledger를 만들지 않는다. `[D:구현]`
- [ ] visual-only 변경은 stage-3 receipt만 무효화한다. 수치 결과를 제거하는 broad potential-evidence invalidator를 호출하지 않는다. `[D:구현][X]`
- [ ] C의 pre-run hash-bound approval은 그대로 권위를 가진다. 사후 result review로 사전 승인을 부여하거나 대신하지 않는다. `[D:구현][X]`
- [ ] stage-1은 각 경로의 현재 source/cohort/review와 해당 경로에 필요한 region을 표시한다. A의 discovery 전처리 입력을 C raw review로 대신하지 않는다. `[D:구현][X]`
- [ ] 기존 submitted action과 stable ID를 재사용한다. 탭 이동·표 정렬·미제출 폼 편집으로 fit을 시작하지 않는다. `[D:구현][X]`
- [ ] A ordinary staged final의 per-region decide와 모든 필수 region 결정을 유지한다. 독립 CPA 등 별도 경로에 A의 필수 후보·region 조건을 새로 강제하지 않는다. `[D:구현][X]`
- [ ] result-review receipt는 published/current snapshot 및 W0-I가 정한 evidence에 bind된다. `[D:구현][X]`
- [ ] stage-3은 figure selection/spec, 같은 결과의 preview, inventory, 새 output과 저장 승인 범위를 보여 준다. `[D:구현][X]`

### 개수와 상태: T07 [R12]

- [ ] 같은 요청 band-unit 집합에서 다음 합계와 상태의 상호 배타성을 정의하고 검사한다. `[D:문서][X]`

`N_requested = N_not_run + N_running + N_completed_eligible + N_completed_review_required + N_failed + N_cancelled`

- [ ] 사용자 검토 대기·완료는 위 lifecycle과 다른 축이다. completed_review_required를 단순한 사용자 미검토 상태로 해석하지 않는다. `[D:문서][D:구현][X]`
- [ ] processed를 유지하면 terminal 또는 attempted 중 의미를 고정한다. 시작 전 취소를 실제 fit 시도로 세지 않는다. `[D:문서][X]`
- [ ] logical record-band 수와 실제 numerical job 수를 구분한다. 하나의 CN joint job을 record 수만큼 실행한 것으로 세지 않는다. `[D:문서][X]`
- [ ] CC 적격/CN 실패, 시작 전 취소, 적격하지만 사용자 검토 대기인 사례가 UI와 audit에 남고 전체 성공으로 표시되지 않는다. `[X]`

### 저장 권한과 무효화: T10/T11/T12/T18 [R3]

- [ ] 현재 세션 저장에 필요한 A/CPA/C별 currentness 검사를 목록화하고, 명시적인 manifest 및 검증 의존성의 읽기 전용 byte 접근을 저장 승인 범위에 넣는다. `[D:문서]`
- [ ] byte 재해시와 source 재탐색/재파싱/분석을 구분한다. currentness 실패 시 자동 재로딩·재피팅하지 않는다. `[D:구현][X]`
- [ ] source-free checkpoint view와 기존 portable report loader에 현재 원자료 읽기 권한을 새로 강제하지 않는다. `[D:구현][X]`
- [ ] source/roles/model 등의 변경, 같은 설정 재적용, figure-only, audit-only, reviewer/permission 변경을 각 invalidation 행과 assertion에 연결한다. `[D:문서][X]`
- [ ] 취소된/퇴역한 worker가 현재 결과·receipt를 되살리지 않는다. `[X]`

시험 위치는 원계획의 `test_panel_staged.py`, `test_panel_potential_guided.py`, `test_panel_potential.py`, 관련 `test_session_workflow*.py`를 우선 재사용한다.

## 7. W3: A start 단위 audit

선행: W0-I에서 W3 필드와 ID·receipt 영향 확정. 이 작업은 audit 추가이며 O1 수치 정책 채택 작업이 아니다.

- [ ] independent start ID, attempt kind, continuation parent, deterministic seed/schedule identity를 기록한다. `[D:구현]`
- [ ] initial/final parameter 또는 정의된 안전한 표현, core objective kind/value, solver status/message, 해당 noise status, nfev/budget, bounds/eligibility/reasons를 연결한다. `[D:구현]`
- [ ] nonfinite는 null+reason으로 표현한다. timing 등 volatile 값은 정한 identity 계약을 따른다. `[D:구현][X]`
- [ ] 기존 scope digest, 3-round prefix, numerical gates와 winner/ranking 정책을 보존한다. audit만 추가해 새 search를 활성화하지 않는다. `[D:구현][X]`
- [ ] `refit_audit.py`는 실제 consumer 연결을 확인한 경우만 수정한다. CPA/C의 기존 start evidence를 중복 구현하지 않는다. `[D:문서][D:구현]`
- [ ] rounds 검증이 필요한 seam은 기존 정확한 정수 1..6 검증을 재사용한다. 0/7/bool 거부를 승인된 시험으로 확인한다. `[D:구현][X]`
- [ ] T03/T04/T06: 낮은 objective의 flagged 해를 숨기지 않고 모든 요청 모델과 not-attempted를 표현한다. continuation은 independent count를 늘리지 않는다. `[X]`
- [ ] T05: objective 종류, 관측 context, noise state, penalty 정의, final-pass 여부를 표시한다. 다른 noise iteration의 값들을 단일 최저값 순위로 합치지 않는다. `[D:구현][X]` `[R6]`
- [ ] 직전 검토가 확인한 C의 공통-noise final pass 및 logdet 포함 likelihood는 교체 대상이 아니라 보존·표시 대상이다. 현재 소스에서 재확인하고 필요한 UI 연결만 다룬다. `[D:문서][D:구현]` `[R6]`
- [ ] 설정된 noise_max_iterations와 final pass/consistency 단계의 실제 비용을 구분한다. 설정값만으로 전체 solve 상한을 주장하지 않는다. `[D:문서][D:구현]` `[R6]`
- [ ] existing residual_lag1/ACF가 있으면 재사용한다. residual kind(raw/standardized/whitened), window, 사용 point/pair 수 및 unavailable reason을 표시하는 책임을 W2 결과 검토에 연결한다. 새 진단 계산은 저장 동작에 숨기지 않는다. `[D:문서][D:구현][X]` `[R7]`

first-eligible/best-finite의 차이로 O1 채택 여부를 결정하는 실험은 아래 O1에 둔다. W3 기본 완료 조건에 O1 실행을 끼워 넣지 않는다.

연결: T01/T02/T03/T04/T05/T06/T20. 기존 iterative recovery/model-selection tests를 재사용한다.

## 8. W4a: display spec과 fixed-page rendering

선행: W0의 reference/legacy 계약. figure-spec 설계는 W2의 receipt와 연결한다.

- [ ] 기존 PublicationStyle, publication_rc_context, export_publication_figure, builder를 재사용한다. 승인 크기/spec을 위한 최소 adapter만 추가한다. `[D:구현]`
- [ ] 기존 호출자의 public defaults와 정상 동작은 보존하고 새 fixed-page 경로에만 명시적 값을 적용한다. `[D:구현][X]`
- [ ] builder가 최종 크기에 맞는 font/layout을 구성한다. 완성된 대형 diagnostic figure를 단순 축소하지 않는다. `[D:구현][X]`
- [ ] PDF 물리 크기 우선 또는 PNG pixel 크기 우선 중 하나를 선택하고, 반올림·유도된 다른 크기·허용차를 figure spec에 기록한다. pixel-first 역산을 유일한 필수 해법으로 강제하지 않는다. `[D:문서]` `[R10]`
- [ ] 명목 600 dpi PNG의 density는 pHYs의 정수화와 단위를 반영해 검사한다. 읽힌 dpi에 엄격한 ==600.0을 요구하지 않는다. `[D:문서][X]` `[R10]`
- [ ] 고정 출력에서는 tight crop을 사용하지 않고 최종 PNG 크기, PDF page 크기와 선택한 규칙을 바이트로 검증한다. figsize 역산만으로 픽셀 정확성을 보장하지 않는다. `[D:구현][X]`
- [ ] 기존 글꼴 하한·pdf.fonttype 설정을 먼저 재사용한다. 실제 text/tick/legend/math glyph, embedding, 선폭, clipping 및 최종 크기 가독성을 확인한다. `[D:구현][X]` `[R12]`
- [ ] 목표 저널이 미정이면 특정 저널 준수를 주장하지 않는다. 별도 저널 preset이 없어도 현재 합의한 제품 출력 규격으로 검증할 수 있다. `[D:문서]`

연결: T11/T15. 기존 center-publication/render-quality/potential-plotting tests를 우선 확장한다. 실제 PDF/PNG는 아직 생성·검증하지 않았다.

## 9. W4b: A/CPA reviewed immutable package

선행: W0-I/W0-L, W2 receipt, W4a. CPA-specific plan binding이 필요한 부분은 W1에 연결한다.

- [ ] A의 approved result reference와 CPA의 기존 result_sha256을 사용하고, plan/result/evidence/display/package 정체성을 혼동하지 않는다. `[D:구현][X]`
- [ ] 승인한 PDF/PNG/data/review metadata를 hash inventory로 연결하고, 선택하지 않은 실패·미해결 audit도 보존한다. `[D:구현][X]`
- [ ] 새 reviewed-export 경계는 기존 workflow/core가 강제하고 Panel이 호출한다. 기존 direct caller에 Panel-only receipt를 강제하지 않는다. `[D:구현][X]`
- [ ] C에 존재한다고 직전 검토가 확인한 no-replace publication primitive를 우선 재사용/공유 대상으로 확인한다. 새 저장 관리자를 만들지 않는다. `[D:문서][D:구현]` `[R11]`
- [ ] 경로별로 preflight와 commit-time 보장을 나눈다. CPA의 기존 publication 경로도 경쟁 조건 검증에서 누락하지 않는다. `[D:문서][D:구현][X]`
- [ ] 기존 빈/비어있지 않은 디렉터리, preflight 뒤 등장한 destination, 경로 alias/입력 중첩을 별도 시험하고 prior bytes 불변을 확인한다. `[X]`
- [ ] 해당 OS/filesystem에서 실제로 실행한 시험만 PASS로 보고한다. 지원하지 않는 환경에서 교체 가능한 rename으로 조용히 fallback하지 않는다. `[D:구현][X]`
- [ ] mkdir+manifest-last는 디렉터리 원자 공개와 다른 protocol이므로 자동 채택하지 않는다. 필요하면 reader의 완료 기준과 crash/cleanup 계약을 별도 설계한다. `[D:문서]`
- [ ] 일반 save/rerender에서 discovery, fitter, bootstrap, sensitivity, **새 수치 계산을 수행하는 scientific-validation seam** 호출은 0이다. schema/hash/inventory 및 승인된 source-currentness 검사는 허용·검증한다. `[X]`
- [ ] export_publication/run_measured_diagnostics를 일반 저장 경로에서 호출하지 않는다. `[D:구현][X]`
- [ ] failed-only 결과를 engine이 금지한 accepted final output으로 승격하지 않는다. `[D:구현][X]`

연결: T10/T14/T15/T16/T17/T18/T19/T20. 기존 frozen-export/report-manifest/session-workflow 및 Panel save tests를 재사용한다.

## 10. W4c: C 선택·report identity·출력 의미

선행: W0-I/W0-L, W2, W4a.

- [ ] group/model/record의 display 선택과 figure spec을 제출·검증하고 result/evidence review에 결합한다. 새 reviewed package에서 임의의 첫 번째 available 선택으로 승인된 대상을 바꾸지 않는다. `[D:구현][X]`
- [ ] source_id, physical spot_id, group_id, model_id, observable, unit, status, reason을 해당 payload의 의미와 매핑한다. record_id를 source/SPOT identity 대용으로 사용하지 않는다. `[D:문서][D:구현][X]`
- [ ] 미확인 physical identity와 missing quantity는 부재·reason을 보존한다. 실제로 계산된 0은 자동 삭제하거나 검출 증거로 승격하지 않고 원래 상태와 함께 유지한다. 없는 값을 0으로 만들지 않는다. `[D:구현][X]`
- [ ] uncertainty_method 외에 kind, scope, 실제 CI의 confidence_level, 필요시 scale_factor, value 또는 lower/upper 및 status/reason을 정의한다. 지원되지 않는 종류를 새로 계산하지 않는다. `[D:문서][D:구현][X]` `[R9]`
- [ ] SE/SD의 confidence_level은 null이다. SE를 자동 CI로 변환하거나 서로 다른 uncertainty 종류를 같은 error-bar 설명으로 합치지 않는다. `[D:구현][X]`
- [ ] 기존 enum과 derivative status/reason의 매핑을 코드 변경 전에 확정한다. unknown field를 무시하거나 원래 scientific payload 의미를 바꾸지 않는다. `[D:문서][D:구현]`
- [ ] full audit/exclusions와 publication selection을 분리한다. 기존 optional SVG 호출 계약을 유지하면서 새 package 필수 출력은 PDF/PNG/data로 명시한다. `[D:구현][X]`
- [ ] 새 package schema와 지원하는 기존 report schema를 분리해 writer/reader/validator를 함께 설계한다. unknown version 거부와 정상 구버전 읽기 계약을 각각 시험한다. `[D:문서][D:구현][X]`
- [ ] T14/T18에서 scientific-validation과 schema/integrity validation을 실제 callable 단위로 구분해 spy한다. fitter/reviewed-run/bootstrap/sensitivity 및 새로운 분석 계산은 0회다. `[D:문서][X]`
- [ ] 최종 PNG/PDF/data/inventory와 result/evidence/figure binding을 검사한다. `[X]`

연결: T11/T14/T15/T16/T17/T18/T19/T20. 기존 C-reporting/Panel-potential tests를 우선 확장한다.

## 11. W5: CPA cache production 연결

선행: W1, current-authority와 worker-generation 계약. cache 도입의 채택 여부와 성능 주장은 구분한다. 속도 주장은 승인된 측정 뒤에만 한다. 측정을 개발 착수의 필수 gate로 둘지는 별도 결정이며 자동 추가하지 않는다.

- [ ] CPANumericalCache와 현재 execution-spec/identity/revision factory를 재사용한다. second cache를 만들지 않는다. `[D:구현]`
- [ ] cache 소유와 private worker snapshot/published generation이 호환되며 기존 epoch로 retired worker의 remember를 거부한다. prune/clear 동작을 검증한다. `[D:구현][X]`
- [ ] CC는 exact record identity, CN은 완전한 ordered resolved-group identity로 재사용한다. failed/incomplete CN 또는 partial CN hit를 사용하지 않는다. `[D:구현][X]`
- [ ] 변경이 없는 유효 CC에서 fit 호출 0, 종속 summary 재계산/재집계는 현재 결과를 사용함을 확인한다. `[X]`
- [ ] **승인 후 입력 변조**: 기존 승인/plan을 그대로 쓰는 실행은 currentness guard가 거부한다. miss를 이유로 승인 없이 재피팅하지 않는다. `[X]` `[R+]`
- [ ] **변경 입력의 새 검토·새 승인 후 실행**: CC record의 국소 의존성만 달라지고 나머지 전체 identity가 동일하면 그 CC만 miss가 될 수 있다. 공유 config/revision/cohort 의존성 변화는 해당 factory 규칙대로 처리한다. `[X]` `[R+]`
- [ ] 위 새 승인 실행에서 CN member/decision/quantitative dependency가 바뀌면 전체 group이 무효화되고 부분 재사용되지 않는다. `[X]`
- [ ] presentation 정렬은 numerical group order를 바꾸지 않는다. `[X]`
- [ ] 실제 performance 측정에는 cold/warm run, fit 호출 절감, identity/hash/serialization 비용을 구분한다. 측정되지 않은 속도·시간을 주장하지 않는다. `[D:문서][X]`

연결: T08/T09/T10/T12/T18. 기존 p1-cache 및 production integration tests를 재사용한다.

## 12. W6: CPA checkpoint와 현재 권한

CPA 한정이다. view와 reuse를 분리한다. source-free view는 production freeze/cache를 먼저 완성해야 하는 기능으로 자동 묶지 않는다. reuse는 W1/W5와 W2의 current-authority 계약에 의존한다.

- [ ] 기존 store/reader와 최소 CPA lifecycle adapter를 사용한다. 전체 A/C state 또는 optimizer 내부 상태 resume을 주장하지 않는다. `[D:구현]`
- [ ] fresh collection만 쓰고, 검증된 completed unit/ledger snapshot을 안전한 lifecycle 경계에서 append한다. widget 변경마다 저장하지 않는다. `[D:구현][X]`
- [ ] view는 명시적으로 선택한 checkpoint만 source-free reader로 읽는다. 원자료 byte 접근/재탐색/재파싱/fit/fallback을 하지 않는다. checkpoint asset 자체의 무결성 byte 읽기는 필요하다. `[X]`
- [ ] reuse는 별도 현재 승인 아래 source/settings/revision/permission과 exact unit identity를 검사한다. 과거 receipt를 현재 허가로 쓰지 않는다. `[D:구현][X]`
- [ ] reuse는 새 execution record/collection에 남기고 과거 collection을 변경하지 않는다. `[D:구현][X]`
- [ ] 선택 snapshot의 mismatch/tamper/unknown schema를 거부한다. 다른 checkpoint를 자동 선택하지 않는다. `[X]`
- [ ] crash 또는 불완전 asset을 해당 snapshot의 성공으로 세지 않는다. 다른 명시적 snapshot의 유효성은 별도로 검사한다. `[X]`
- [ ] CPA schema를 C payload에 relabel하지 않는다. `[D:구현][X]`

연결: T10/T12/T13/T18. 복구·작업 보존의 필요성을 cache 속도 개선 여부만으로 판단하지 않는다.

## 13. Q1: C selective replay qualification

현재 산출물은 문서다. source mapping과 재구성 설계가 끝나도 실제 replay 기능이 통과한 것은 아니다.

- [ ] 현재 호출·shared-parameter/noise/source/settings dependency map을 작성한다. `_normalise_group/_ModelProblem/fit_group/run_potential_response` 참조는 실제 착수 revision에서 재확인한다. `[D:문서]`
- [ ] 기존 fit_group/PotentialResponseResult를 이용한 merge/publication validation과 current-authority 경계를 제안한다. 새 cache/manager를 만들지 않는다. `[D:문서]`
- [ ] 현재 schema로 안전한 재구성이 표현되지 않으면 별도 design/schema 검토에서 멈춘다. `[D:문서]`
- [ ] 변경 member가 해당 전체 joint group/model을 무효화하며, 의존성이 완전히 동일한 group만 재사용한다는 acceptance를 명시한다. global settings/revision 등 공유 의존성 변화도 포함한다. `[D:문서]`
- [ ] stale group 방지, partial failure 보존, source/settings/review 변경 시 승인 무효화의 assertion을 제안한다. `[D:문서]`
- [ ] qualification과 별도 구현·시험 승인 전까지 기존 whole approved C run을 유지한다. spectrum-only retry/완전한 restart recovery를 광고하지 않는다. `[D:문서]`

## 14. O1: 선택적 numerical-policy 실험

W1–W6의 기본 완료 조건이 아니다. W3 audit를 추가했다는 이유로 O1을 자동 실행하거나 새 설정 필드를 활성화하지 않는다.

- [ ] W1–W6에서 speculative settings field/default 전환을 하지 않는다. `[D:구현]`
- [ ] 실험 전 bounded synthetic/development protocol, deterministic start/continuation, baseline model allocation, 예산·측정·검토 권한을 별도로 승인받는다. `[D:문서]`
- [ ] A best-within-budget은 opt-in 및 digest/audit-bound이고 기존 scope gate를 우회하지 않는다. CPA outer retry는 추가하지 않는다. `[D:문서]`
- [ ] C의 6/12 starts 및 제한적 2400-evaluation warm restart는 원계획의 **미검증 후보**로만 유지한다. 채택된 default나 보장된 방법으로 표시하지 않는다. `[D:문서]`
- [ ] first-eligible/best-finite를 자동 동등 후보로 보지 않는다. 같은 관측·모델·estimand·성분 대응 및 수치적 유효성부터 확인한다. `[D:문서]` `[R8]`
- [ ] 사전 승인 절대 허용차, 신뢰 가능한 uncertainty의 종류/scope, start-order/seed 민감도, objective 개선과 추가 비용을 함께 평가하는 protocol을 제시한다. 임의 threshold를 이 체크리스트에서 정하지 않는다. `[D:문서]`
- [ ] 큰/불안정 SE, unavailable uncertainty, 미수렴 best-finite를 “추가 탐색 불필요”의 근거로 쓰지 않는다. 관측된 start들의 작은 차이로 미실행 start를 배제하지 않는다. `[D:문서]`
- [ ] 실험의 결과 보고는 승인된 development 조건에서 관측한 이득·제한에 한정한다. global optimum/보편적 수렴/고정 runtime을 보장하지 않는다. `[D:문서][X]`

## 15. 시험 연결 및 문서 완료 기준

T01–T18은 원래 ID를 보존하고 의미를 확장한 부분을 명시한다. T19/T20은 직전 개정 메모의 제안이며 채택 전이다.

| 시험 | 이번 명세의 핵심 연결 |
|---|---|
| T01/T02 | 수치 regression과 identity regression 분리, 기본 recovery/prefix 보존 |
| T03–T06 | A start audit, 기존 core 비교 context, C noise-state 구분, all-model/continuation 의미 |
| T07 | W2의 lifecycle 합계와 user-review/job 분모 |
| T08/T09/T10 | 승인 후 stale 차단과 재검토 후 exact-unit cache reuse의 구분 |
| T11/T12 | figure-only/audit-only 무효화, stable IDs, retired worker 차단 |
| T13 | explicit checkpoint integrity와 source-free view |
| T14/T18 | 새로운 과학 계산 0, 필요한 schema/integrity/currentness 검사는 유지 |
| T15 | uncertainty kind/level/scope, PDF/mm와 PNG/px의 rounding 계약, 최종 출력 검증 |
| T16 | 입력 보존, 중첩/alias/re-ingest 방지, commit-time no-replace |
| T17 | 부분·실패·미확인·불검출·실제 계산된 0의 원래 의미 보존 |
| T19 [제안] | B/CLI/Tk/Jupyter/direct API와 지원 report schema의 호환성 |
| T20 [제안] | result/evidence reference 소유권·결정성·audit 변경의 review 영향 |

문서 단계의 완료 조건은 각 채택 요구가 담당 W, 근거·미확인 범위, 선행 조건, 시험과 pass 조건에 연결된 상태다. 실제 구현·시험 결과가 없는 항목은 완료로 체크하지 않는다.

이 수정본을 채택할 경우 원계획과 체크리스트 양쪽의 W0/T19/T20·권한·schema·identity 정의를 일치시킨다. 체크리스트만 수정하고 원계획의 서로 다른 필수 문구를 남기지 않는다. 문서 정합성이 닫힌 뒤에는 반복적인 범위 확인 대신 승인된 다음 작업으로 진행하되, 구현·실행 허가는 별도로 유지한다.

### 변경 사항 추적

| 원 체크리스트 위치 | 수정 취지 | 출처 |
|---|---|---|
| 표기·공통·L268 | D를 문서 확인과 실제 구현 확인으로 구분하고 PASS와 승인 분리 | 이번 문서 논리 검토 |
| W2/W3 선행 | W0-L/W0-I 및 T19/T20, evidence-bound review 추가 | 직전 개정 메모 R1/R2 |
| W1 T01 | plan_id 무시 대신 의도된 identity 변화 검증 추가 | 직전 개정 메모 R5 |
| W2 상태·저장 | lifecycle 합계, 다른 분모, manifest-bound byte 검사 | 직전 개정 메모 R3/R12 |
| W3/W2 결과 검토 | common-noise context와 기존 잔차 진단의 재사용 명시 | 직전 개정 메모 R6/R7 |
| W4a | pixel-first 강제 제거, PDF/PNG 우선순위와 오차 계약 | 직전 개정 메모 R10 |
| W4b/W4c | scientific validation과 integrity validation 구분, 지원 구버전 유지 | 직전 개정 메모 R2/R3/R11 |
| W4c | uncertainty 종류·수준·범위, 실제 계산된 0 의미 보존 | 직전 개정 메모 R9 및 원계획 불변식 5 |
| W5/W6 | 성능 주장과 착수 gate 분리, view/reuse 분리 유지 | 직전 개정 메모 R5 및 기존 R+ |
| W1/W5 | 승인 후 변조 차단과 재검토 후 변경 입력 실행을 별도 시험 | 이번 R+ 제안 |
| O1 | 작은 후보 차이만으로 추가 탐색 불필요 판정 금지 | 직전 개정 메모 R8 |
