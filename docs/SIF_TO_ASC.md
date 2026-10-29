# Andor SIF → ASC

`SERS_analysis`는 선택한 폴더와 하위 폴더에 ASC가 전혀 없으면 SIF를 찾아 ASC로 변환한 뒤 분석합니다. 이미 ASC가 하나라도 있으면 기존 ASC 입력 경로를 그대로 사용하며 SIF를 자동 변환하지 않습니다. 분석 전에 같은 환경에 `sif_parser`를 설치하세요.

```powershell
python -m pip install "sif_parser>=0.3.6,<0.4"
```

프로젝트를 설치하는 경우에는 선택 의존성 `pip install -e ".[sif]"`도 사용할 수 있습니다. SIF 변환에 실패하면 파일별 이유를 확인하고 원시 축 단위와 여기 파장을 확인한 뒤 아래 명령으로 수동 변환하세요. 자동 변환은 일부 파일이 실패하면 결과를 분석 폴더에 게시하지 않고 분석을 중단합니다.

## 단일 파일과 폴더 일괄 변환

저장소 디렉터리에서 실행합니다. 경로에 공백이 있으면 따옴표로 묶으세요.

```powershell
# 먼저 원시 보정축이 nm인 것을 장비에서 확인한 경우
python -m sers_core.sif_to_asc "C:\data\sample.sif" --sif-axis nm -o "C:\data\converted"
python -m sers_core.sif_to_asc "C:\data\SIF_folder" --sif-axis nm -o "C:\data\ASC_folder"

# 원시 보정축이 이미 Raman shift (cm⁻¹)인 것을 확인한 경우
python -m sers_core.sif_to_asc "C:\data\SIF_folder" --sif-axis raman -o "C:\data\ASC_folder"
```

폴더는 기본적으로 하위 폴더까지 검색하며 상대 폴더 구조를 유지합니다. `--no-recursive`는 지정 폴더만 검색합니다. `-o`를 생략하면 입력 폴더 옆에 이름이 `_ASC`로 끝나는 출력 폴더를 만듭니다. 결과 폴더를 분석 입력으로 선택하세요. 기존 ASC는 덮어쓰지 않고 건너뜁니다.

SIF마다 오류를 기록하고 다음 파일을 계속 처리합니다. **일부 파일만 성공할 수 있으므로** 명령의 오류 요약과 JSON manifest에서 모든 SIF의 결과를 검토한 후 ASC 폴더를 분석하세요. 오류가 남은 폴더를 선택하면 ASC가 이미 존재하므로 누락된 SIF가 자동으로 재변환되지는 않습니다. `--dry-run`으로 실제 쓰기 전 보정과 입력을 점검할 수 있습니다.

## 축과 여기 파장

기본 `--sif-axis auto`는 원시 보정 단위를 확실히 식별할 수 있을 때만 진행합니다. 숫자 크기나 표시용 축 레이블만으로 원시 보정축의 단위를 추측하지 않습니다. 단위가 불명확하거나 축이 픽셀인 경우 중단하므로, 장비 설정과 Solis에서 **원시 보정축**을 확인한 후 `--sif-axis nm` 또는 `--sif-axis raman`을 명시하세요. 예를 들어 표시축은 Raman shift여도 내부 보정 다항식은 nm일 수 있습니다. 단위를 잘못 지정하면 수치가 생성되더라도 물리적으로 잘못된 결과입니다.

원시 축이 nm이면 기록된 `RamanExWavelength`를 기본 사용하며, 값이 없으면 확인된 여기 파장을 `--laser-nm 633.3`처럼 명시해야 합니다. 필요한 경우 명시값은 SIF 값을 덮어씁니다. 변환식은

\[
\Delta\tilde\nu\;(\mathrm{cm}^{-1})=10^7\left(\frac{1}{\lambda_{\mathrm{exc}}\;(\mathrm{nm})}-\frac{1}{\lambda_{\mathrm{scattered}}\;(\mathrm{nm})}\right).
\]

633.3 nm는 여기 파장으로 사용하는 기준값이며 분광기 파장축 자체의 교정이 아닙니다. 예전에 확인한 CPA 측정 SIF에는 633.26 nm가 기록되어 있었습니다. 같은 산란 파장에서 633.3 nm를 적용하면 633.26 nm 기준보다 Raman shift가 약 1.0 cm⁻¹ 낮아집니다. Solis 출력과 일치시키려면 기록된 실험 설정을 사용하고, 재처리 시에는 사용 기준을 manifest에서 확인하세요. 원시 축이 이미 Raman shift이면 여기 파장 변환을 다시 적용하지 않습니다.

## 프레임, 메타데이터와 검증

기본 `--frames separate`는 프레임을 합치지 않고 각각 두 열(파수 cm⁻¹, 강도)의 ASC로 저장합니다. 다중 프레임은 원래 파일 이름 뒤에 `_frame0001`, `_frame0002` 등을 붙입니다. `--frames first`, `mean`, `sum`은 명시적으로 요청할 때만 사용하며, 평균과 합계는 프레임별 축이 같아야 합니다. FVB가 아닌 여러 CCD 행은 기본적으로 거부합니다. 실제 측정 의미를 확인한 경우에만 `--vertical mean` 또는 `--vertical sum`을 지정하세요.

결과 폴더의 `sif_to_asc_manifest*.json`에는 원본 경로와 SHA-256, 프레임 정보, 가능한 SIF 메타데이터, 보정축 단위의 근거, 사용된 여기 파장, 파일별 성공·실패·경고 및 출력 검증 결과가 기록됩니다. 기존 manifest는 덮어쓰지 않습니다. ASC는 기존 분석 로더로 다시 읽어 축과 강도를 대조합니다. 출력은 축 순서에 맞춰 정렬되며 보간, baseline 보정, despiking, 정규화는 하지 않습니다.

Solis에서 같은 이름으로 독립 저장한 ASC가 있다면 `--reference-dir "C:\data\solis_asc"`를 추가해 1프레임 결과를 비교할 수 있습니다. 이 비교는 보조 검증이며 장비별 보정의 정확도를 보증하지 않습니다. 실측 CPA 단일 프레임 FVB 외의 장비·측정 모드, 다중 프레임, 수직 방향을 합산한 측정에 대해서는 해당 원본 SIF와 Solis ASC로 별도 확인해야 합니다.
