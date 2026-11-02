# Andor SIF → ASC

`SERS_analysis`는 선택한 폴더와 하위 폴더에 ASC가 전혀 없으면 SIF를 찾아 ASC로 변환한 뒤 분석합니다. 이미 ASC가 하나라도 있으면 기존 ASC 입력 경로를 그대로 사용하며 SIF를 자동 변환하지 않습니다. 분석 전에 같은 환경에 `sif_parser`를 설치하세요.

```powershell
python -m pip install "sif_parser>=0.3.6,<0.4"
```

프로젝트를 설치하는 경우에는 선택 의존성 `pip install -e ".[sif]"`도 사용할 수 있습니다. 자동 변환은 일부 파일이 실패하면 결과를 분석 폴더에 게시하지 않고 분석을 중단합니다.

## Panel에서 계속 진행하기

자료 입력 화면의 **SIF 변환 설정 (ASC 없는 폴더)**을 펼칩니다.

- 단위를 이미 확인했다면 **파장 (nm)** 또는 **Raman shift (cm⁻¹)**를 선택하고 자료를 다시 불러옵니다. 여기 파장의 기본 `auto`는 SIF 기록값을 사용합니다.
- 같은 측정의 독립적인 Solis ASC가 있다면 보정축을 **자동**으로 두고 **원본 Solis ASC 폴더**를 지정합니다. 원본 ASC는 SIF 입력 폴더와 같은 상대 경로·파일명을 가져야 합니다(`_sig.asc`도 지원).
- ASC가 이미 있으면 이 설정으로 재변환하거나 덮어쓰지 않습니다.

`CalibrationUnits` 필드가 없더라도 보정계수는 존재할 수 있습니다. 단위의 명시적 선택 또는 대응 ASC 대조로 진행할 수 있으므로 이 필드의 부재 자체가 변환기 수정이나 변환을 금지하는 조건은 아닙니다.

## 단일 파일과 폴더 일괄 변환

저장소 디렉터리에서 실행합니다. 경로에 공백이 있으면 따옴표로 묶으세요.

```powershell
# 먼저 원시 보정축이 nm인 것을 장비에서 확인한 경우
python -m sers_core.sif_to_asc "C:\data\sample.sif" --sif-axis nm -o "C:\data\converted"
python -m sers_core.sif_to_asc "C:\data\SIF_folder" --sif-axis nm -o "C:\data\ASC_folder"

# 원시 보정축이 이미 Raman shift (cm⁻¹)인 것을 확인한 경우
python -m sers_core.sif_to_asc "C:\data\SIF_folder" --sif-axis raman -o "C:\data\ASC_folder"

# 같은 파일의 Solis ASC와 대조해 단위 자동 판정
python -m sers_core.sif_to_asc "C:\data\SIF_folder" --reference-dir "C:\data\Solis_ASC" -o "C:\data\ASC_folder"
```

폴더는 기본적으로 하위 폴더까지 검색하며 상대 폴더 구조를 유지합니다. `--no-recursive`는 지정 폴더만 검색합니다. `-o`를 생략하면 입력 폴더 옆에 이름이 `_ASC`로 끝나는 출력 폴더를 만듭니다. 결과 폴더를 분석 입력으로 선택하세요. 기존 ASC는 덮어쓰지 않고 건너뜁니다.

SIF마다 오류를 기록하고 다음 파일을 계속 처리합니다. **일부 파일만 성공할 수 있으므로** 명령의 오류 요약과 JSON manifest에서 모든 SIF의 결과를 검토한 후 ASC 폴더를 분석하세요. 오류가 남은 폴더를 선택하면 ASC가 이미 존재하므로 누락된 SIF가 자동으로 재변환되지는 않습니다. `--dry-run`으로 실제 쓰기 전 보정과 입력을 점검할 수 있습니다.

## 축과 여기 파장

기본 `--sif-axis auto`는 명시적인 원시 보정 단위 메타데이터 또는 대응 Solis ASC와의 유일한 일치로 단위를 판정합니다. 숫자 크기나 표시용 축 레이블만으로 원시 보정축의 단위를 추측하지 않습니다. 두 근거가 없으면 확인된 단위를 `--sif-axis nm` 또는 `--sif-axis raman`으로 지정하세요. 기존 SIF–ASC 검증 자료로 확인할 수 있으면 장비를 다시 조작할 필요가 없습니다. 예를 들어 표시축은 Raman shift여도 내부 보정 다항식은 nm일 수 있습니다. 단위를 잘못 지정하면 수치가 생성되더라도 물리적으로 잘못된 결과입니다.

참조 자동 판정은 단일 프레임의 전체 축과 강도를 대조합니다. nm 해석(기록된 또는 명시된 여기 파장 사용)과 Raman 해석 중 하나만 일치해야 하며, 축 차이 허용값은 0.005 cm⁻¹, 강도 비교 허용값은 상대 10⁻⁶·절대 10⁻⁶입니다. 이는 파일 대조의 허용값이며 장비 정확도는 아닙니다. 점 개수나 강도가 다르거나 해석이 모호하면 출력하지 않습니다. 판정 근거와 참조 파일 SHA-256은 manifest에 기록하며, 한 파일의 판정을 다른 파일에 자동 전파하지 않습니다. 참조 기반 다중 프레임 단위 판정은 지원하지 않으므로 해당 단위를 명시해야 합니다.

원시 축이 nm이면 기록된 `RamanExWavelength`를 기본 사용하며, 값이 없으면 확인된 여기 파장을 `--laser-nm 633.3`처럼 명시해야 합니다. 필요한 경우 명시값은 SIF 값을 덮어씁니다. 변환식은

\[
\Delta\tilde\nu\;(\mathrm{cm}^{-1})=10^7\left(\frac{1}{\lambda_{\mathrm{exc}}\;(\mathrm{nm})}-\frac{1}{\lambda_{\mathrm{scattered}}\;(\mathrm{nm})}\right).
\]

633.3 nm는 여기 파장으로 사용하는 기준값이며 분광기 파장축 자체의 교정이 아닙니다. 예전에 확인한 CPA 측정 SIF에는 633.26 nm가 기록되어 있었습니다. 같은 산란 파장에서 633.3 nm를 적용하면 633.26 nm 기준보다 Raman shift가 약 1.0 cm⁻¹ 낮아집니다. Solis 출력과 일치시키려면 기록된 실험 설정을 사용하고, 재처리 시에는 사용 기준을 manifest에서 확인하세요. 원시 축이 이미 Raman shift이면 여기 파장 변환을 다시 적용하지 않습니다.

## 프레임, 메타데이터와 검증

기본 `--frames separate`는 프레임을 합치지 않고 각각 두 열(파수 cm⁻¹, 강도)의 ASC로 저장합니다. 다중 프레임은 원래 파일 이름 뒤에 `_frame0001`, `_frame0002` 등을 붙입니다. `--frames first`, `mean`, `sum`은 명시적으로 요청할 때만 사용하며, 평균과 합계는 프레임별 축이 같아야 합니다. FVB가 아닌 여러 CCD 행은 기본적으로 거부합니다. 실제 측정 의미를 확인한 경우에만 `--vertical mean` 또는 `--vertical sum`을 지정하세요.

결과 폴더의 `sif_to_asc_manifest*.json`에는 원본 경로와 SHA-256, 프레임 정보, 가능한 SIF 메타데이터, 보정축 단위의 근거, 사용된 여기 파장, 파일별 성공·실패·경고 및 출력 검증 결과가 기록됩니다. 기존 manifest는 덮어쓰지 않습니다. ASC는 기존 분석 로더로 다시 읽어 축과 강도를 대조합니다. 출력은 축 순서에 맞춰 정렬되며 보간, baseline 보정, despiking, 정규화는 하지 않습니다.

Solis에서 같은 이름으로 독립 저장한 ASC가 있다면 `--reference-dir "C:\data\solis_asc"`로 1프레임의 자동 단위 판정과 결과 비교를 할 수 있습니다. 이미 명시된 단위에 대한 출력 비교는 보조 검증이며 장비별 보정의 정확도를 보증하지 않습니다. 실측 CPA SIF는 이 경로에서 nm로 자동 판정됐고, 1,650개 강도값이 모두 일치했으며 Raman 축 최대 차이는 0.00099052 cm⁻¹였습니다. 그 밖의 장비·측정 모드, 다중 프레임, 수직 방향을 합산한 측정에 대해서는 해당 원본 SIF와 Solis ASC로 별도 확인해야 합니다.
