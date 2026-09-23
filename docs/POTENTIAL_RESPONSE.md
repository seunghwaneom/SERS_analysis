# 전위 응답 / CC 재분배 / 2176 관측 밴드

`potential_response`는 **선택적으로 실행하는 observed-profile 분석**이다.
기존 CPA의 독립 적합·사후 branch tracking, calibrated S-free/E-ratio/F-dark,
UV/Vis 경로를 대체하지 않는다. 기존 CPA 창 제한과 CC 기기폭 보정 요구도
그대로 유지한다. 이 경로에서는 기기폭을 모르면 `observed_profile_uncalibrated`로
기록하며, 표본 피크 폭이나 합성 자료의 폭을 교정값으로 만들지 않는다.

## 입력과 검토

1. 개별 원본 ASC와 실제 전위·SPOT·전극·sweep 정보를 검토한다.
2. 후보 발견 후 역할, 후보 ID, 중심 탐색 경계와 확인자를 명시한다.
3. 같은 원본과 설정으로 경쟁 모형을 적합한다.
4. 원자료·배경·성분·잔차·잡음·성분 동일성·불확도 상태를 따로 검토한다.
5. 선택적 재표집·민감도·회수 검증과 결과 내보내기를 명시적으로 실행한다.

기본 피팅창은 1700–2400 cm⁻¹, CC 유한창 관측량은 1900–2080 cm⁻¹이다.
원본이 요청한 창을 덮지 않으면 외삽하지 않고 제외 사유를 남긴다. 창 변경은
다른 protocol이다. 표시용 평균, 평활화, endpoint matching, 정규화 또는
사전 배경 차감 스펙트럼은 공동 피팅 입력으로 쓰지 않는다. 후보 탐색은
기존 discovery 엔진을 재사용하지만 그 전처리 결과를 피팅에 넘기지 않는다.

`potential_response_inputs.review_records`는 원본 파일 SHA-256, 원래 x/y,
유효 수치행의 원래 pixel index, source identity와 메타데이터를 보존한다.
파수 정렬 후에도 그 index를 유지하므로 빠진 행을 인접 pixel로 취급하지 않는다.
OCV의 전위는 새 audit에서 null이며 실제 applied 0 V와 별개다. 정상적인
반복 전위는 남기고, 경로 중복과 완전히 같은 파일 바이트는 별도 진단한다.
동명 A1이라도 source parent와 전극·cohort·sweep이 다르면 합치지 않는다.
없는 electrode/batch/sweep 정보는 `unknown`, 없는 시간은 null이다.
파일 순서를 취득 시각으로 대체하지 않는다.

filename의 um 토큰은 검증된 slit 값이 아니다. 인식한 filename/footer/user
값과 충돌을 함께 보존하고, 해소하지 않은 충돌로 보정을 승인하지 않는다.
`review_input_sha256`를 설정에 결합하면 검토 뒤의 원자료·전위·메타데이터
변경을 stale로 거부한다. 명시적인 in-memory synthetic/raw 입력만 파일 해시
부재를 허용한다. 이 경우 파일 기반 원자료 검증으로 보고하면 안 된다.

## 모형과 단위

새 선모양은 기존 `pseudo_voigt`의 height/sigma 의미를 바꾸지 않는다.
기존 대칭 함수의 전축 면적은

```
A = height * sigma * [(1-eta)*sqrt(2*pi) + eta*pi]
```

이다. 새 observed profile은 별도 ID를 가지며 전체축 면적 1이다.
따라서 성분 면적의 단위는 counts·cm⁻¹이다. 모든 성분의 꼬리를 모든
관측점에서 계산하며 관측창 안에서 다시 면적 정규화하지 않는다.
CN/CC/2176 역할은 검색·보고용이며 화학종 배정이 아니다.

CC 내부 쌍의 관측 면적분율은 `q_pair=expit(q0)`, 전체 CC에서 쌍의
분율은 `p(U)=expit(p0+beta*(U-U0))`다. 두 값 모두 분자 점유율이나
Fermi 혼합계수가 아니다. CC 전체축 면적은 low+mid+high만 합한다.
CN·2090·2176·auxiliary는 제외한다.

| 모형 | CC 중심 기울기 | 재분배 beta | CC 로그폭 기울기 |
| --- | --- | --- | --- |
| R | 0 | 자유 | 0 |
| S | 내부 쌍 mA / high mB | 0 | 0 |
| RS | 내부 쌍 mA / high mB | 자유 | 0 |
| R_W | 0 | 자유 | 성분별 자유 |
| RS_W | 내부 쌍 mA / high mB | 자유 | 성분별 자유 |
| E3 | 세 성분별 독립 | record별 자유 면적 | 상수폭 대조 |

E3와 RS_W의 CC 폭 자유도는 일치하지 않는다. 다른 nuisance 밴드의
정책은 같은 비교 안에서 일치시켜야 한다. CN·2176의 중심 응답은 R에서도
고정하지 않는다. free-center 궤적과 linear/quadratic 모형의 예측은
다른 출력이다. linear 모형의 직선 자체는 실측 선형성 증거가 아니다.

배경은 피크와 동시에 추정하는 sign-free cubic B-spline과 curvature
penalty다. 피크 면적만 비음수로 제한하는 내부 선형 문제를 풀고, 외부에서
중심·폭·공유계수를 최적화한다. 기존 CC와 수치 projection primitive를
공유한다. 매듭과 좌표·벌점은 audit에 남기며 넓은 knot 간격도 광대역 피크와
배경의 축퇴를 제거한다고 가정하지 않는다. 더 낮은 손실의 flagged 해를
숨겨서 더 나쁜 해를 권장하지 않는다. WRSS/AIC/BIC만으로 과학적 우승
모형을 선언하지 않는다.

## 관측량·불확도 해석

- component location, 전축 면적과 관측 FWHM은 모형 조건부다.
- CC envelope apex, 고정 유한창 면적/centroid, rigid registration은
  서로 다른 관측량이다. Lorentz 전축 1차 moment가 유한하다고 가정하지 않는다.
- log(2176/CN), log(2176/CC)는 작은 면적에 epsilon을 더하지 않는다.
  불검출·분리 불확실 값은 unavailable이지 0이 아니다.
- U0는 모형 파라미터 기준점, Uref는 실제 참조 record의 전위다.
  없는 0 V를 차분 참조로 외삽하지 않는다.
- registration에서 양의 shift는 목표 스펙트럼이 높은 파수로 이동한 것이다.
  참조의 연속 보간은 새 관측점이 아니다. 공유 참조 잡음의 공분산을 전파하지
  않은 registration은 점추정 전용이다.
- 중심 C·상대 비중 P·폭 W의 8개 반사실 조합은 같은 적합 해에서 생성한다.
  Shapley 합 검산은 모형 이동의 분할 진단이지 실제 인과 기여율이 아니다.
- AR(1)은 native pixel 간격의 전이와 첫 점의 정상분포 분산을 사용한다.
  optimizer 수렴과 noise iteration 수렴은 별도 상태다.
- Jacobian 공분산은 국소·모형 조건부 근사다. bootstrap의 실패·경계·다중해·
  잡음 미수렴 반복을 분모에서 지우지 않는다. 잡음을 다시 추정하는 profile은
  log-determinant를 포함한 `neg2_log_likelihood + penalty`로 비교하며 optimizer와
  noise가 모두 수렴한 유한 해만 차이 계산에 쓴다. WRSS만으로 순위를 정하거나
  이 차이를 자동으로 95% CI로 바꾸지 않는다. local 구간 검산은 bootstrap/통합
  구간 검증이 아니다. 여러 적합 모형이 있으면 검증할 `model_id`를 명시해야 한다.
- 기본 통합은 각 SPOT과 동일 가중 산술평균 ± SPOT SD(ddof=1)다.
  SPOT 하나이면 SD unavailable. 부분 결과는 n_expected/n_used와 누락 이유를
  표시한다. SEM, REML 평균/CI, tau는 다른 필드다. 한 전극의 여러 SPOT은
  여러 독립 제작 전극이 아니다. 실제 physical/source SPOT identity가 없으면
  sweep/group ID를 대신 쓰지 않는다. 이런 행은 평균에서 제외하고 전체
  `n_expected`는 null, 확인된 분모는 `n_expected_known`, 미확인 행 수는
  `n_unidentified_rows`로 구분한다.

Au/Ag 비교는 실제 전체 전위 범위, 범위 교집합, 실제 공통 측정 전위를
구분한다. 취득 조건의 미확인·충돌을 무시한 금속별 세기비를 기전 증거로
승격하지 않는다. Injection–recovery의 95% 검출확률 강도와 95% upper
confidence bound는 다르다. 정식 상한 추론이 없으면
`upper_limit_not_estimated`이다.

## 문헌의 경계

- Lee, Kim, Kim (1992), DOI 10.1016/0022-2860(92)80146-9의 PA/Ag
  내부 쌍은 현재의 2176 밴드가 아니다. 논문의 intensity ratio가 높이인지
  적분 면적인지는 불명확하다. 여기의 면적 제약은 명시적인 adaptation이다.
- Feilchenfeld, Weaver (1989), DOI 10.1021/j100347a072는 CN 없는
  PA/Au에서 2188 cm⁻¹, Ag 및 Ag-UPD/Au에서 매우 약한 약 2190 cm⁻¹를
  기록했다. 따라서 2176을 자동으로 CN/cyanide/Fermi/특정 흡착자리로
  배정하지 않는다. 양의 slope도 CN 배정 증거가 아니다.
- 문헌의 중심·1.8 세기비·재구성 g=12는 고정 중심/비율/정답 seed가 아니다.
  이번 경로는 g, kappa, dark-state 배정과 DFT/TDDFT 엔진을 포함하지 않는다.

## 검증과 결과 상태

코드 실행, 수치 검산, 기울기의 식별, 기전의 확인은 서로 다른 결론이다.
합성 smoke/pilot/full 검증은 구분하며 full runner를 기본 UI 동작으로
시작하지 않는다. 원래 봉인된 holdout·기존 evidence를 튜닝에 재사용하지 않는다.
전위 holdout에서 시험 전위의 면적·배경을 다시 추정한 예측은 conditional
prediction이고 spectral-block holdout과 다르다. 끝점 제외는 외삽 스트레스,
SPOT 제외는 영향도·이전성 진단이다.

소프트웨어 baseline과 이번 실행 증거는
`.gjc/evidence/potential-response-20260917/`에 보존한다. 이 경로는 로컬
검증 산출물이며 배포된 실측 데이터셋이 아니다. 정확한 실행 명령과
검증 범위는 같은 evidence의 최종 receipt를 함께 확인한다.


## 실행 표면과 재현

- CLI는 기본 staged 경로를 유지한다. `--task potential_response --base-dir SOURCE`
  와 `--potential-review-output NEW.json`으로 먼저 검토한다. 실행은 명시적인
  `--potential-settings SETTINGS.json`, 선택적 `--potential-metadata METADATA.json`,
  새 디렉터리를 지정한 `--report-output NEW_DIR`를 사용한다.
- 선택적 bootstrap은 `--potential-bootstrap N`, `--potential-bootstrap-block-size`,
  `--potential-bootstrap-seed`, `--potential-bootstrap-model`로 요청한다. 기본 N은
  0이다. `--potential-bootstrap-shared`는 명시적 선택이며 native grid가 같은지
  검사한다. 실패 반복을 성공 분모로 바꾸거나 calibrated CI를 자동 승인하지 않는다.
- Tk의 Potential response와 브라우저 콘솔의 Optional observed potential response는 같은
  core/workflow를 사용한다. 자료·역할 검토, 실행, bootstrap, export는 별도 동작이다.
  원자료 또는 적용된 source/settings/metadata가 달라진 결과를 재사용하지 않는다.
- 보고서는 동결된 결과에서만 만들며 다시 적합하지 않는다. JSON/CSV/HTML과 7종
  PNG(600 dpi)/SVG/PDF를 새 디렉터리에 원자적으로 공개한다. 기존 디렉터리는
  비어 있어도 덮어쓰지 않는다. HTML은 저장된 SVG 바이트를 그대로 포함한다.

합성 runner는 원본 실험 corpus/holdout을 읽지 않는다.

```sh
python scripts/run_potential_response_validation.py --output-dir NEW_SMOKE --mode smoke
python scripts/run_potential_response_validation.py --output-dir NEW_PILOT --mode pilot
python scripts/run_potential_response_validation.py --output-dir NEW_PILOT --mode pilot --resume
```

Smoke는 짧은 예산의 **실행/receipt 검사**이지 수렴 검증이 아니다. Pilot은
재분배·중심 이동·둘의 결합·폭 변화 4개 조건을 실행한다. 기본 예산은 각각
`max_nfev/starts/noise_max_iterations`가 smoke 35/1/2, pilot 1200/2/6,
full 2400/3/8이다. `--max-nfev`, `--starts`, `--noise-max-iterations`로
명시적으로 바꿀 수 있다. Full의 추가 조건·민감도 실행은 별도 opt-in이다.

Resume은 코드·환경·설정·scenario·seed와 개별 receipt의 결합을 검사한다.
완료한 case를 다시 적합하거나 동일한 summary를 덮어쓰지 않는다. 실행 수,
optimizer+noise 수렴 수, qualified/failed 수는 서로 다른 상태 축이다.
수렴했더라도 경계 해·실패한 시작점·공분산 unavailable이 남을 수 있다.

## Reviewed execution and audit details

Use the public workflow boundary for application integrations:
`review_potential_response_records(records, window_cm1=...)`, followed by
`run_reviewed_potential_response(records, settings, review)`. CLI, Tk and
the browser console use this same boundary. A review alone never starts fitting.

Candidate discovery applies the same complete native-window admission as
fitting. Records missing either requested boundary remain in the raw source
audit and input hash, but are excluded before shared candidate discovery.
An empty usable cohort is an input error, not an internal discovery failure.

Tk's loaded-record review resolves the current workflow selection afresh;
running still consumes the detached, reviewed cohort. In the browser console, stale
optional potential-response evidence is cleared without discarding a
successful staged configure/discover result.

For the CLI, first write a new review:

```sh
python "SERS data analysis local.py" --task potential_response --base-dir SOURCE --potential-review-output NEW_REVIEW.json
```

Inspect its source ledger and candidates. Set `review_input_sha256` in the
settings JSON to that review's `input_sha256`; explicitly confirm each band's
candidate, bounds and reviewer. Manual roles additionally require an explicit
rationale and `origin: "manual"`. Do not copy a hash from another source or
silently replace it after input changes. Then run:

```sh
python "SERS data analysis local.py" --task potential_response --base-dir SOURCE --potential-settings SETTINGS.json --report-output NEW_REPORT
```

The report stores all numerical states separately. Execution `complete` does
not imply optimizer/noise convergence, component identifiability, calibrated
intervals or mechanism identification. Noise profiling retains the active
FGLS scale when solving the penalized background; its final convergence
certificate refers to the actual returned winner and noise state.

OCV-only identities remain in the source audit but are not empty potential-fit
groups. Excluded applied-potential identities still contribute to expected
group coverage. Au/Ag interval overlap (`overlap_au_ag_range`) is distinct from
exact shared measured voltages (`actual_common_au_ag_voltages`). Repeated
voltage ratios need an explicit aggregation before cross-series comparison;
record ordering never chooses the representative repeat.

Atomic publication is the commit point for both review JSON and report
exports. Each review writer uses private staging and a no-replace commit;
an existing or concurrently published destination is never overwritten.
A cancellation arriving after publication does not turn saved immutable
output into a cancelled operation.
The report's identity axis uses scientific `identity_status`, not the sample's
metal, electrode or SPOT identity.

The integrated slope figure consumes core SPOT summaries, not center-versus-
voltage curves mislabeled as slopes. It compares CN and 2176 component slopes
with descriptive OLS slopes of the normalized fitted CC-envelope rigid shift,
in cm⁻¹/V. These CC slopes remain point estimates without propagated reference
covariance. Failed/missing slopes stay unavailable, and ratio plots never
substitute unrelated raw component-area ratios for uncertain 2176 detection.

Equal-SPOT registration-shift summaries are stratified by the measured
`reference_voltage` as well as target voltage. Different references have
separate means, SDs and coverage denominators; an absent or non-finite
reference makes the shift unavailable. Plots and CSV disclose each reference
stratum and do not join reference-incompatible points. Other quantity and
slope scopes are unchanged.

Recorded asymmetry describes the profile actually fitted: symmetric roles
record zero, while split-width nuisance roles retain their configured or
fitted value. Rank-deficient backgrounds project only their numerical column
space, so the objective agrees with reconstructed residuals. Free-center
trajectory queries do not mutate the numerical problem, and quadratic
trajectories are displayed explicitly as imposed predictions.

Shared moving-block bootstrap draws cover the entire compatible native grid,
including every short run separated by missing pixels. No remainder is filled
with independent per-voltage randomness. Sensitivity bound expansion keeps
the measured window fixed, clips CC roles to `cc_window_cm1` and other roles
to `window_cm1`, and records requested/effective bounds in `bounds_audit`.
Invalid optional variants remain failed rows instead of bypassing immutable
settings validation or preventing valid variants from running.

Historical integration evidence and rerun scripts for the September 17 review are
under `reports/potential-response-review-20260917/`. They use newly generated
synthetic spectra only; no measured corpus or sealed holdout is used. Read the
final receipt there for executed tests, unresolved baseline failures and
validation limits rather than treating that receipt as current patch verification.

## Reviewed preparation is not ordinary report authority

Reviewed figure preparation uses explicit identities and closed figure-family
contracts over a sealed result/evidence pair. Its immutable PDF/PNG bytes and
optional SVG are preparation output, not a final package or save approval.
The Panel exposes native-fit/residual, counterfactual Shapley, component
area/width, stored center trajectories, and stored component metrics.
Trajectory views require explicit ordered record IDs and role/candidate
identity. Ordinary report rendering remains a separate path.

In particular, an arbitrary nested `injection_recovery` mapping or a standalone
synthetic-validation receipt is not a reviewed injection attachment. The
existing ordinary helper does not bind a typed case identity, complete admitted
record/group identity, settings, exact role/candidate and quantity units to the
reviewed C result. Reviewed selection therefore rejects this family rather than
recursively discovering aliases, substituting voltage for record identity, or
running validation to create missing evidence. This refusal does not claim that
separate injection evidence is absent or that its underlying method is invalid.
A producer-bound attachment needs separate qualification before reviewed use.
Zero-area controls, unavailable estimates and eligible nondetections remain
distinct; detection probabilities or brackets are not confidence upper limits.

## Reviewed CSV data companion (bounded W4c slice)

`prepare_potential_response_figure_data(prepared)` is a reviewed-only,
source-free projection of an already accepted `PreparedPotentialFigure`.  It
returns immutable UTF-8 CSV bytes plus a descriptor bound to the result,
evidence, prepared-figure hashes, and the exact selection.  The descriptor and
each row use the closed `sers-reviewed-potential-response-data/v2` schema
(SPEC-UPDATE-001); scope bindings are canonical sorted UTF-8 JSON and contain
no external registry references.  v2 adds `uncertainty_status` and
`uncertainty_reason` after `upper`; every other v1 column keeps its name,
position and meaning.  The package reader accepts the literal v1 and v2
descriptors, requires the CSV header to equal `data.columns`, and rejects any
other version.  Result and evidence references, the C `prepared_sha256`, and
figure bytes are unchanged by v2.

C approval receipts issued before the v2 upgrade bind the v1 CSV `data_sha256`.  Re-preparing the same selection keeps `prepared_sha256`, `result_sha256` and `evidence_sha256`, but the CSV bytes and therefore `data_sha256` change, so the writer rejects the old receipt as stale; a receipt must be re-issued against the v2 data before publishing.  Already published v1 packages remain readable as v1.

`scope_binding` keeps schema `sers-reviewed-potential-response-scope/v1` for every row, but its key set is determined by `binding_kind` (`selected_single_source`, `selected_ordered_sources`, `target_reference_contrast`, `spot_summary`); consumers must dispatch on `binding_kind` rather than expect one fixed key set.  The scope version is not bumped for the added `spot_summary` shape.

The supported subset is deliberately exact:

* `area_widths` component selections emit the stored `full_axis_area` and
  stored `observed_fwhm_cm1` (analytic observed width), preserving the
  producer's area, detection, separation, width status, and unavailable reason.
  A selected component is bound to one admitted source, group, model, role, and
  candidate.
* `area_widths` ordered selections emit the stored `value` and stored
  `log_ratio` as separate rows.  Numerator and denominator remain ordered
  columns; no division, logarithm, epsilon, or status inference occurs.
* `counterfactual_shapley` emits one row for every stored quantity/feature pair
  (`apex_cm1`, `centroid_cm1`, `registration_shift_cm1` × `center`,
  `relative_proportion`, `width`).  Source and physical-SPOT columns are null
  for this target/reference contrast; both admitted identities and the
  unchanged model context are in the typed scope binding.
* `native_fit_residual` projects the selected native observed, fitted,
  background, residual, whitened-residual and component series without
  resampling or recomputation. A stored per-record status is retained; when the
  producer supplies only model status, the binding explicitly identifies that
  status scope.
* `voltage_trajectories` retains selected record order, duplicate potentials,
  fitted/free/imposed centers, registration values and stored reasons. The
  declared origin must match sealed settings or the producer's existing
  mean-unique-model-voltage rule.
* `trajectory_content="component_metrics"` projects fitted center, stored
  observed apex value, full-axis area and observed FWHM. These remain recorded
  point estimates, not newly estimated observables or calibrated uncertainty.

Typed uncertainty (v2).  Every uncertainty label is a lookup in one frozen
registry (`sers_core/_reviewed_uncertainty.py`,
`sers-reviewed-uncertainty-registry/v1`); no value is computed at prepare or
export time, no 1.96 or other critical value is applied, and a confidence level
is copied only from a stored interval.

* The family rows above have no stored uncertainty for their observable:
  `uncertainty_kind="unavailable"`, `uncertainty_status="unavailable"`,
  `uncertainty_reason="no_stored_uncertainty_for_observable"`, and every numeric
  uncertainty column is null.  Their `status`/`reason` columns are unchanged
  from v1.  This includes `native_fit_residual` curve rows, which reviewed A
  labels `not_applicable` instead; the asymmetry is deliberate (C states that no
  uncertainty is stored for the observable, A states that a curve point has no
  uncertainty concept).
* Stored SPOT summaries attach as `binding_kind="spot_summary"` rows when the
  summary model equals the selected model, its identity stratum equals the
  selected group's stratum under the producer rule (`metal`, `compound`,
  `cohort`, `electrode_id`, `batch_id`; each present value stringified with
  `str()`, a missing field is `"unknown"`), and, for a role-bound selection,
  its role matches.  The CSV fails closed when a summary of the selected model
  lacks any of the five stratum fields, or when summaries exist for the
  selected model but none belongs to the selected stratum (the producer always
  emits that stratum).  Each summary emits three rows
  in this order, in diagnostics order: `standard_deviation`
  (`sample_sd_ddof1`), `standard_error` (`sample_sem_ddof1`), and
  `confidence_interval` (`student_t_interval`), all with scope
  `between_source_spot`.  `observable_value` is the stored mean,
  `group_id`/`source_id`/`spot_id` are null (summaries span groups), and a
  summary without a stored unit fails closed.
* SD/SEM rows carry the stored value in `uncertainty_value` and never a
  confidence level, endpoints, or scale factor.  A null SD/SEM is `unavailable`
  with the stored `single_spot_status` (one used SPOT) or `no_used_spots`
  (none used); a summary with no used SPOT still emits all three rows.
* The interval row copies the stored level and endpoints.  An unavailable
  interval has a null level and endpoints, reason
  `unavailable_single_or_missing_spot_variance`, and records the stored
  requested level as `scope_binding.requested_confidence_level`.
* The interval is the stored, uncalibrated Student-t interval over source-SPOT
  means.  `scope_binding` keeps `calibrated_coverage`, `approved_band_only`,
  `replication_caveat`, `spot_independence="not_established_by_producer"`,
  `n_used`, `n_expected`, `df`, the stratum and the anchor selection; the row is
  a copy, not a new coverage claim.  REML and bootstrap values are never
  exported (bootstrap stays `unregistered_metric_registry`).  Two SPOT-summary scope tokens are registry constants in `sers_core/_reviewed_uncertainty.py`: `spot_independence="not_established_by_producer"` (the producer never verifies physical independence of source SPOTs) and `stratum_rule="producer_str_identity_missing_as_unknown"` (every present identity value is stringified with `str()`, so a stored null is `"None"`; a missing field is `"unknown"`).
* A finite zero is written `0.0`; a missing value is an empty cell with
  `uncertainty_kind="unavailable"` and a reason.

Reviewed A CSVs use `sers-reviewed-a-data/v2`, which appends
`uncertainty_method`, `uncertainty_kind`, `uncertainty_scope`,
`confidence_level` and `scale_factor` to the v1 columns.  Center and height
1 SE rows are `standard_error` / `conditional_fit_covariance_diagonal_se`;
area and FWHM 1 SE rows are `standard_error` /
`conditional_fit_covariance_jacobian_propagation`; both use scope
`conditional_local` with null level and scale.  Rows without an SE are
`unavailable` with the unchanged `unavailable_reason`, and native curve rows
are `not_applicable`.  Because the typed fields belong to each prepared row,
the A `prepared_sha256` changes for identical input; v1 receipts verify only
against v1 prepared figures.
`spot_id` is populated only by declared physical metadata.  A source-SPOT
label, path, display label, or record ID never becomes a physical identity.
Actual zero remains zero, while unavailable values remain empty with their
stored status/reason.

Aggregate-summary, bootstrap, and
`injection_recovery` families remain explicitly unsupported until their
record-alignment or complete-membership contracts are qualified.  This
companion is preparation output only: it does not discover, fit, run
scientific validation, bootstrap, render, write a destination, or grant
final-save authority.  Existing immutable C-reference/schema checks are
reapplied before projection.

## Final reviewed package

After result review and figure/data preparation, the Panel requires a separate
workflow-owned approval bound to the exact result, evidence, result review,
prepared figure, CSV and canonical destination. Source/authority changes retire
approval. Selection or geometry edits require preparation and approval again;
destination edits retain prepared bytes but require reapproval.

`save_reviewed_potential_response_package` validates the bound receipt and
publishes exact prepared assets, CSV and a manifest through private staging and
atomic no-replace publication. It does not grant live workflow authority,
reload spectra, refit, bootstrap or render. The workflow additionally protects
current A/C intake and ancillary paths, revalidates source bindings and
checks authority at publication. Saved serialized references support later
source-free inspection, not renewed permission to act on current inputs.
