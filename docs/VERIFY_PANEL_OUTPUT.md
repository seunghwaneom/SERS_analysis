# 실제 자료로 Panel 콘솔 산출물 검증하기

브라우저 콘솔이 만든 결과를 믿어도 되는지 확인하는 절차다. 이 문서의 모든 명령과
동작은 합성 코호트로 실제 실행해 확인했다.

## 무엇을 검증하는 문제인가

**피팅 숫자는 원리상 달라질 수 없다.** 출판 코드 해시가 덮는 엔진 모듈 19개는
이번 전환에서 한 줄도 바뀌지 않았다. 표면은 그 경계를 넘지 못한다.

따라서 검증할 질문은 "숫자가 맞는가"가 아니라 **"콘솔이 같은 입력을 넘기는가"**다.
숫자가 다르면 그것은 계산이 달라진 것이 아니라 **입력이 달라진 것**이고, 어느
입력인지까지 짚을 수 있어야 한다.

## 준비 — 비교 도구

`scripts/compare_report_manifests.py`가 두 `summary_manifest.json`을 비교한다.

```powershell
.\.venv-panel\Scripts\python.exe scripts\compare_report_manifests.py A\summary_manifest.json B\summary_manifest.json
```

비교 대상과 제외 대상은 다음과 같다.

| 항목 | 처리 | 이유 |
| --- | --- | --- |
| `records` | **정확히 일치해야 함** | 같은 자료를 봤는지 |
| `regions` (중심·폭·진폭·기울기) | **정확히 일치해야 함** | 엔진이 같으므로 |
| `plan` (해시 제외) | **정확히 일치해야 함** | 같은 설정으로 돌았는지 |
| `plan.content_sha256` | 따로 보고 | 2026-09-18 이름 변경으로 달라짐 |
| `generated_at` | 무시 | 시각 |
| `execution_timing_seconds` | 무시 | 벽시계, 매 실행 다름 |
| `runtime_provenance` | 무시 | 인터프리터·기계 식별 |

## 절차 1 — 콘솔이 스스로 재현되는가

가장 먼저 할 일이고 30분이면 끝난다. 같은 코호트로 콘솔을 **두 번** 돌린다.

1. 콘솔을 열고 실제 폴더를 지정한다.
2. 설정 적용 → 후보 탐색 → 후보 선택 → 영역 지정 → 모델 적격성 평가 →
   영역마다 모델 확정 → 최종 분석 실행 → 새 폴더에 분석 결과 저장.
3. 콘솔을 다시 시작하고 **같은 선택을 반복**해 다른 폴더에 저장한다.
4. 두 매니페스트를 비교한다.

```
VERDICT: the science is identical
```

이것이 나와야 한다. 여기서 실패하면 자료 문제가 아니라 콘솔 문제이므로 그 자리에서
멈춘다. 합성 코호트로 이 절차를 실행해 확인했다.

## 절차 2 — 전환 이전 산출물과 대조

이것이 본 검증이다. 보관 중인 이전 산출물과 같은 코호트·같은 선택으로 콘솔을
돌려 비교한다.

옛 acceptance 기록에 남아 있는 코호트를 쓰는 것이 가장 좋다. 이전 표면의 실제
화면 검증에 쓰인 자료이고 선택까지 기록되어 있다.

```
D:/Google/KAIST/_CCM/SERS/NIR/20260826/Au/CPA/SPOTA1
ASC 9개 · 전위 −0.40~+0.40 V · 탐색 및 공통 피팅 영역 1960~2060 cm⁻¹
발견된 후보 3개를 체크해 하나의 영역으로 묶고 모델 평가
```

**해석 규칙**

- `records`와 `regions`가 일치하고 `plan.content_sha256`만 다르면 → **통과**다.
  그 차이는 provenance 키 철자 변경이며 재현 실패가 아니다.
  ([`PANEL_MIGRATION_PLAN.md`](PANEL_MIGRATION_PLAN.md)의 해시 불연속 기록 참조)
- `regions`가 다르면 → **입력이 다르다.** 도구가 어느 필드인지 이름으로 짚어준다.
  탐색 범위, 후보 선택, 병합 여부, 확정한 모델 순으로 확인한다.
- `records`가 다르면 → 같은 자료가 아니거나 admission이 다르다.

## CLI를 심판으로 쓸 수 없는 이유

가장 자연스러워 보이는 방법은 콘솔이 쓴 plan을 CLI에 넣어 대조하는 것이다.
**이 방법은 동작하지 않는다.** 실제로 시도해 확인했다.

CLI는 plan provenance에 `speed_profile`을 요구하는데(`SERS data analysis local.py`
의 frozen runtime provenance 검사), 콘솔과 Tk 모두 그 필드를 쓰지 않는다. 콘솔이
쓴 plan에는 CLI가 요구하는 7개 중 이 하나만 없다.

```
ERROR: Analysis plan is missing frozen runtime provenance: speed_profile.
```

그리고 **plan에 필드를 끼워 넣어 우회할 수 없다.** 저장된 `content_sha256`이
payload에서 다시 계산되어 대조되므로, 한 글자라도 손대면 로드 단계에서 거부된다.

```
ERROR: Invalid analysis plan: ResolvedAnalysisPlan content_sha256 mismatch.
```

이 거부는 바람직한 성질이다. 산출물을 손으로 고칠 수 없다는 뜻이기 때문이다.
`tests/test_provenance_key_rename.py`가 이 동작을 고정한다.

CLI와 대조하고 싶다면 plan을 주입하지 말고 **CLI를 처음부터 같은 조건으로**
돌린 뒤 `regions`만 비교해야 한다. plan은 provenance가 달라 어차피 다르다.

## 보관 산출물은 왜 안전한가

이름 변경이 옛 산출물을 깨지 않는 이유는 검사를 건너뛰기 때문이 **아니다.**
검증 경로는 해시를 실제로 다시 계산한다. 옛 산출물이 통과하는 이유는 **payload가
그대로 실려 저장 당시와 같은 값으로 해시되기 때문**이다. 이름 변경은 새 실행이
무엇을 **쓰는지**를 바꿨을 뿐, 어떤 payload가 어떻게 **해시되는지**를 바꾸지
않았다.

## 아직 남은 것

potential-response 경로는 이 절차에 포함되지 않았다. 실행에 역할·모델 설정
JSON이 필요하고 합성 자료로는 의미 있는 검증이 되지 않는다. 실제 자료와 실제 설정
JSON으로 별도 확인이 필요하다.
