# 브라우저 콘솔 사용자 흐름

SERS Panel은 현재 유일한 활성 대화형 UI다(`"SERS data analysis local.py" --gui`도 Panel을 실행하며, 기존 Tk GUI는 `--gui --legacy-tk` 동결 레거시로만 남아 있다). 저장소 루트에서 Panel을 시작한다.

```powershell
.\.venv-panel\Scripts\python.exe "SERS data analysis panel.py"
```

화면은 기본으로 영어이며, 한국어 화면은 `--lang ko`로 실행한다(아래 굵은
글씨는 영어 화면의 버튼 이름이고 괄호 안은 한국어 화면의 이름이다).

이 콘솔에는 A/B/C 작업 공간 전환이 없다. 아래 여섯 단계는 왼쪽 단계 목록으로
하나씩 본다. 코호트 적용과 결과 검토 승인 뒤에는 화면이 다음 단계로 넘어가고,
그 밖에는 아래쪽 **Next: …** 버튼을 쓴다. 언제든 앞 단계로 돌아갈 수 있다.
단계를 바꿔 보는 일은 분석을 실행하거나 승인하지 않으며 입력한 값도 지우지
않는다. 다음 단계가 잠겨 있으면 버튼 옆에 무엇을 먼저 마쳐야 하는지 표시된다.

한 단계에서 채워진(primary) 버튼은 지금 할 일 하나뿐이고, 나머지는 기본 모양이다.
단계 목록의 상태 문구는 `Open`·`Done` 같은 막연한 단어 대신 `Ready to review
models`, `Final analysis done`처럼 무엇이 어떤 상태인지 적는다. 상태는 색만으로
구분하지 않고 글을 함께 둔다.

## 1 · 자료·코호트

여러 실험 폴더를 비교하려면 **Analysis mode**(분석 모드)에서 **Multiple
datasets**(여러 자료)를 고른다. 그 흐름은 아래 [여러 자료 비교](#여러-자료-비교)에
따로 정리했다. 아래 순서는 **Single dataset**(단일 자료) 모드다.

1. ASC 파일 또는 폴더 경로를 입력하거나 서버 로컬 파일 브라우저에서 하나를
   고른다. 브라우저의 현재 폴더 자체를 쓰려면 그 폴더 안으로 들어간 뒤
   **Use this folder**(이 폴더 사용)를 누른다.
2. 탐색 범위, 배경 보정 및 필요한 전처리 설정을 검토하고 **Apply settings · load
   data**(설정 적용 · 자료 불러오기)를 누른다.
3. admission ledger에서 포함/제외 파일, 경로, 이유와 공통 관측 범위를 확인한다.
   제외 파일이 있으면 해당 ledger를 명시적으로 인정한다.
4. 여러 실험이 있을 때는 하나의 cohort를 골라 **Apply selected cohort**(선택한
   코호트 적용)를 누른다.
   서로 다른 cohort나 같은 이름의 다른 SPOT을 자동으로 합치지 않는다.

OCV는 인가 전위 0 V가 아니다. 기록의 전위와 OCV 표시는 별도로 확인한다.

### Folder shortcuts and saved default

The file browser opens in step 1. **Parent folder** moves above the current
browse root; **Go to default** returns to the saved location. In single mode,
**Use this folder** selects the displayed directory without loading it. In
multiple mode, **Add this folder** admits that directory without requiring a
two-list selection.

Expand **Default folder**, enter an existing directory and press **Save default**,
or press **Use current folder as default**. New sessions use this preference
before `SERS_DATA_ROOT`; saving it does not change loaded records. Invalid paths
leave the previous preference intact. A removed saved directory falls back to
`SERS_DATA_ROOT`, then `G:\내 드라이브\KAIST\_CCM\SERS\NIR`. The preference also
sets the potential-response source and the parent of the `output` folders for
results, potential-response packages and comparisons. The preference belongs
to the server's OS user, not an individual browser tab.

### OCV folders and peak errors

A dedicated ancestor folder named exactly `OCV` (case-insensitive, with outer
whitespace ignored) identifies reference spectra even when their filenames omit
OCV. A name merely containing OCV does not. An explicit applied-potential token
in a file under an OCV folder is conflicting metadata: it remains ambiguous and
non-applied, never an inferred 0 V.

For OCV-only fitting, load the folder in single-dataset mode and use the normal
candidate, region and model-review steps. The final pipeline fits each reference
individually, outside applied-potential objectives and slopes. Step 4 shows
**OCV / reference peak errors** with individual model-conditional centre standard
errors and descriptive repeat statistics. Repeats are kept separate by source,
SPOT, region, model/component and material metadata. Sample SD requires at least
two usable centres; failed or withheld centres are counted separately. Blank
uncertainties are unavailable, not zero. These statistics are neither calibrated
accuracy nor independent-electrode uncertainty.

## 2 · 배경 제거·SPOT 평균

cohort를 적용하면 후보 탐색을 하기 전에도 설정된 방법으로 보정된 개별 기록과
선택 SPOT 평균을 볼 수 있다. 이 화면의 보정/평균 그림은 피팅 입력을 바꾸지
않는다.

- 개별 **보정 기록**을 골라 보정 상태와 경고를 확인한다.
- 포함할 물리적 SPOT을 체크한다. SPOT 내부 반복을 먼저 평균하고 SPOT에는 같은
  가중치를 사용한다. 한 SPOT만 있으면 SPOT 간 SD는 사용할 수 없다.
- **SPOT mean display**(SPOT 평균 표시 방식)에서 보정, 원 강도 또는 끝점 표시를
  선택한다. 원 강도와 끝점 표시는 표시 전용이다.
- 필요하면 **Build the selected SPOT mean figure**(선택한 SPOT 평균 그림 만들기)와
  아카이브 다운로드를 사용한다.

후보 탐색 뒤에는 같은 보정 그림과 평균 그림에 후보 위치가 표시된다. 표시용
보간은 피팅 좌표나 원자료를 대체하지 않는다.

## 3 · 후보·영역

1. **Find candidates in the selected cohort**(선택 코호트에서 후보 탐색)를 실행한다.
2. 후보 표에서 후보를 체크하고 **Make regions**(영역 만들기) 상자에서 방법을 고른다.
   - **Add as new regions**(새 영역으로 추가): 기존 영역은 두고, 묶지 않으면 후보마다
     영역이 하나씩 생긴다.
   - **Add one wide region · selected peaks + margin**(넓은 영역 하나로 추가): 선택
     피크의 관측 FWHM 구간에 여유를 더한 global fitting 영역 하나. 여유 폭 칸은 이
     방법을 고를 때만 보인다.
   - **Add a manual range (no candidates)**(직접 범위로 추가): 후보 없이 시작·끝
     파수로 정한다.
   - **Start over · replace all regions**(처음부터 다시 · 모든 영역 교체): 기존 영역을
     지우고 새로 만든다. 지우기 전에 한 번 더 누르도록 묻는다.
3. 미리보기에서 만들어질 영역 이름(R1 …), 범위, 포함 후보와 기존 영역과의 겹침
   여부를 확인한 뒤 **Create R…**(… 만들기)를 누른다. 미리보기는 실제 선택과 같은
   규칙으로 계산된다.
4. 겹치면 만들기 버튼이 꺼지고 해결 방법이 그 자리에 나온다. 체크한 후보끼리 겹치면
   **Group the selected candidates into one region and create**(선택 후보를 한 영역으로
   묶어 만들기), 기존 영역과 겹치면 **Merge into one region**(한 영역으로 묶기)을 쓴다.
   이미 영역에 속한 후보는 다시 선택할 수 없다.
   **Make regions for all candidates**(모든 후보로 영역 만들기)는 체크 없이 찾은 후보
   전부로 영역을 다시 만든다. 기본 영역 창이 닿는 가까운 피크는 한 다중 피크 영역으로
   묶이고, 4단계는 N개 후보 영역에서 1..N 성분을 두 함수형으로 비교한다. 기존 영역이
   있으면 한 번 더 누르도록 묻는다.
5. 직접 범위나 넓은 영역의 여유 폭은 실제 관측 범위를 검토한 뒤 사용한다.

## 4 · 모델 피팅·결과 검토

단계 맨 위의 4.1–4.4 진행 표시가 지금 할 일(Now)과 남은 일(Waiting)을 보여 주고,
그 아래 요약이 영역 수와 `model decisions k/n done`을 알려 준다.
4단계 경고의 의미와 선택 재분석 방법은 [FIT_WARNINGS.md](FIT_WARNINGS.md)에 정리되어 있다.

1. **Assess models**(모델 피팅 평가)로 각 영역의 모델 평가를 실행한다. 결과는 각 모델의 최소 chi-square 해와
   AICc 권장 정보를 표시하며, 경고가 있는 유한한 피팅도 검토할 수 있다.
2. 영역마다 카드 하나에 그 영역의 모델 비교표와 확정 버튼이 함께 있다. 표를 보고
   **Confirm model · R1**(모델 확정 · R1)처럼 분석자가 모델을 확정하거나
   **Accept all recommended models**(권장 모델 모두 수락)로 남은 영역의 권장 모델을
   수락한다. 확정한 카드는 **Recommended model**(권장 모델)과 **Analyst decision**(분석자
   결정) 두 줄로 접히고, **Change decision · R1**(결정 변경 · R1)로 다시 열 수 있다.
   다시 열어도 기존 확정은 그대로다.
   Optional: after confirming a model, enter a name for each peak in its region
   card and press **Apply peak names** before final fitting. Names annotate fixed
   model component slots and appear in result tables and potential-summary plots.
   Blank entries retain the default labels. A model change clears the names;
   names do not establish chemical identity.
3. 모든 영역이 확정되면 **Run final analysis**(최종 분석 실행)를 누른다. 아직 실행할
   수 없으면 버튼 아래에 이유가 나온다(예: **Confirm a model for R2 first.**). 실행할
   수 있으면 `Ready to fit: …`처럼 몇 개 영역의 확정 모델을 피팅하는지 나온다.
4. 갤러리와 기록별 성분 결과에서 영역, 기록, SPOT, 인가 전위, 중심, 높이,
   면적, FWHM, chi-square 및 경고를 확인한다. 실패한 기록은 별도 ledger에 남는다.
5. **Prepare result review evidence (no refit)**(결과 검토 근거 준비)로 A 결과와 근거
   reference를 준비하고 **Approve current result and evidence review**(현재 결과·근거
   검토 승인)를 누른다.

## 5 · 전위별 정리 (+ 선택 joint 피팅)

**Summary by potential**(전위별 요약)은 원자료 기록·전위·영역·성분 행 수를 맨 위에
보여 주고, 첫 영역의 전위별 그림을 바로 연다. 다른 영역이나 그림 종류는 선택만
바꾸며 다시 피팅하지 않는다. 같은 전위의 서로 다른 기록은 별도로 유지하며 OCV는
인가 전위 궤적에 넣지 않는다. 요약만 필요하면 바로 6단계로 넘어간다.

joint 피팅은 아래 **Optional · joint fit across potentials**(선택 · 전위 전체 joint 피팅)
카드에서만 시작한다. **Start joint fit from the confirmed regions**(확정한 영역으로 joint
피팅 시작)를 누르면 A에서 승인된 원자료/cohort로 C 원자료를 검토하고, 카드 안에
5.1–5.5 진행 표시가 나타난다.

1. **1 · Raw data and candidates**(원자료와 후보): 관측 원 스펙트럼을 확인한다. 기록
   표, 후보 표, 검토 식별값은 **Details**에 접혀 있다.
2. **2 · Component roles**(성분 역할): 확정한 영역의 성분마다 역할 카드(예:
   **R1 · Component 1**)가 하나씩 있다. 후보와 경계를 확인하고 **Reviewer
   (required)**(검토자)를 입력한다. 수동 역할에는 근거도 입력한다. 카드 아래 점검
   상자가 적용 전에 남은 일(예: 검토자 누락, 관측 창 밖의 CC 창)을 적용 경로와 같은
   검사로 알려 준다. CC 창과 중심·폭의 전위 의존 방식은 고급 설정에 있다. 저장한
   설정 파일 적용과 설정 내려받기는 **Settings files**(설정 파일)에 있다.
3. **3 · Approve and run**(승인과 실행): 역할·설정을 적용한 뒤 현재 C 검토본을 승인해야
   실행할 수 있다.
4. **4 · Joint result**(joint 결과): 그림 종류마다 접힌 상자로 보여 주며 첫 그림만
   펼쳐져 있다. 모형별 표와 감사 기록은 **Details**에 있다.
5. **5 · Result and evidence review**(결과·근거 검토): 근거를 준비한 뒤 승인한다.

지금 할 일의 버튼만 강조된다. A 영역, 결정 또는 원자료가 바뀌면 연결된 C 승인과
결과는 더 이상 유효하지 않다.

## 6 · 그림·데이터 승인·저장

맨 위의 6.1–6.3 진행 표시와 그 아래 한 줄이 지금 할 일을 알려 준다. 4단계의
결과·근거 검토(4.4)를 승인해야 그림을 준비할 수 있다.

1. **6.1 · Prepare figure and CSV**(그림·CSV 준비): 그림 종류, 영역, record/component와
   물리 크기를 선택해 **Prepare selected figure · CSV (no refit)**(선택 그림·CSV 준비)를
   누른다. 준비가 끝나면 이 부분은 한 줄 요약으로 접히고, **Edit figure or size**(그림·
   크기 수정)로 다시 연다. 오른쪽에 준비된 그림과 그림 ID, 파일, CSV 행 수가 나온다.
2. **6.2 · Final approval**(최종 승인): 먼저 "This approval binds"(이 승인에 묶이는
   것) 상자에서 승인·저장되는 그림, 정확한 CSV, 새 폴더에 저장될 파일 목록을 읽고,
   별도 보고서·출판 패키지(다른 저장 방식)가 이 패키지가 아니라는 설명을 확인한다.
   그 아래 칸에 아직 없는 새 저장 폴더(입력 자료 폴더 밖)를 적고 **Approve figure ·
   CSV · new folder (final approval)**(그림·CSV·새 폴더 최종 승인)를 누른다.
3. **6.3 · Save**(저장): **Save approved PDF · PNG · CSV package**(승인한 PDF·PNG·CSV
   패키지 저장)로 저장한다. 저장 위치는 상태줄에 나온다.

저장은 다시 피팅하거나 다시 렌더링하지 않으며, 기존 출력 폴더를 덮어쓰지 않는다.
그림 종류·영역·기록·크기를 바꾸면 6.1부터, 저장 폴더만 바꾸면 6.2부터 다시 한다.
joint 결과가 있을 때만 **A result** / **Joint fit** 전환이 나타난다. C도 결과·근거
검토, 그림/CSV 준비, 새 목적지 승인, 저장을 독립적으로 거친다. A 승인은 C 저장
승인이 아니다. 일반 결과 저장과 민감도 분석은 **Other save options**(다른 저장 방식)
접기에 있으며 검토 승인 경로를 대신하지 않는다.

## 여러 자료 비교

**Multiple datasets**(여러 자료) 모드에서는 확정한 코호트마다 독립된 검토
상태가 하나씩 생기고, 2·3·4단계에 코호트별 탭(`날짜 | 금속 | 분자 | 폴더`)이
놓인다. 코호트를 합치지 않으며, 요청 JSON을 직접 쓸 필요도 없다.

**1단계 · 자료 고르기**

1. 경로를 알면 **Dataset folder (server-local)**(자료 폴더 (서버 로컬))에
   입력하고 **Add folder**(폴더 추가)를 누른다. 찾아야 하면 **Browse server
   folders**(서버 폴더 찾아보기) 카드에서 폴더를 하나 이상 체크하고 **Add
   selected folders**(선택한 폴더 추가)를 누른다. 폴더는 하나씩 차례로
   불러오며, 이미 추가한 폴더와 겹치는 폴더는 이유와 함께 거부된다.
2. **Cohorts and references to compare**(비교할 코호트와 참조)에 항목마다
   `날짜 · 금속 (unconfirmed) · 분자 · 기록 수 · cohort/reference` 한 줄이
   생긴다. 전체 폴더 경로와 원래 ID는 **Folder and ID**(폴더와 ID)를 펼쳐
   본다. 폴더 이름에서 읽은 금속은 확인된 메타데이터가 아니다.
3. 비교할 항목을 체크하고 **Confirm comparison membership**(비교 구성 확정)을
   누른다. 확정 뒤 체크를 바꾸면 다시 확정할 때까지 다음 단계와 실행이 막힌다.

이미 저장한 비교는 같은 1단계의 **Saved comparison folder**(저장된 비교 폴더)에
경로를 넣고 **Load saved comparison**(저장된 비교 불러오기)로 연다. 원자료를
열거나 다시 피팅하지 않고, 불러오면 5단계로 넘어간다. 불러오기나 실행이
거부되면 머리 띠에 **Comparison error**(비교 오류)가 뜬다.

**2단계 · 공통 설정**

2·3·4단계 맨 위에는 **코호트 선택 바**가 있다. 현재 코호트(분자 · 금속 · 날짜),
`k of n`, 이 단계에서의 상태와 결정이 필요한 코호트 수를 보여 주고, **Previous
cohort**(이전 코호트)·**Next cohort**(다음 코호트), 모든 코호트와 상태를 나열한 선택
상자, 끝났거나 실행 중인 코호트를 건너뛰며 한 바퀴 도는 **Next cohort needing a
decision**(결정이 필요한 다음 코호트)이 있다. 바와 코호트 탭은 함께 움직이며 바
자체는 어떤 계산도 시작하지 않는다.

**Preprocessing settings · all cohorts**(전처리 설정 · 모든 코호트) 상자에서 탐색
범위, 배경 보정, 스크리닝 값을 한 번 정하고 **Apply to all cohorts**(모든 코호트에
적용)를 누른다. 값은 코호트마다 자기 설정 양식을 거쳐 제출되므로 단일 자료 모드와
같은 검사를 받는다. 작업 중인 코호트가 하나라도 있으면 어느 코호트도 바꾸지 않는다.
**Range**(범위 설정)는 **Auto**(자동)와 **Manual**(직접 지정) 중에서 직접 고른다.
Auto에서는 경계 칸이 숨고 코호트별로 적용된 탐색 범위와 관측 범위가 읽기 전용으로
나온다. Manual에서는 **Candidate search start/end**(후보 탐색 시작·끝)를 직접
쓰며, 이 경계는 관측 범위나 5단계 공통 창과 다르다. 코호트 탭은 **Preprocessing
settings · this cohort**(이 코호트 전처리 설정)와 **Spectrum preview · this
cohort**(이 코호트 스펙트럼 미리보기)로 나뉜다. 한 코호트만 다르게 하려면 앞쪽의
접힌 **Per-cohort override**(코호트별 개별 설정) 카드를 연다. 미리보기에서 SPOT
선택을 바꿔도 표시되는 평균만 바뀌고 피팅 입력은 바뀌지 않는다.

**3단계 · 후보와 영역**

1. **Find candidates in all cohorts**(모든 코호트에서 후보 탐색)를 누른다.
   이미 후보가 있는 코호트는 건너뛰며, 다시 탐색하려면 그 코호트 탭에서 한다.
2. 한 코호트 탭에서 단일 모드와 같은 방법으로 영역을 만든다.
3. 그 탭을 연 채로 **Copy regions to other cohorts of the same molecule**(같은
   분자의 다른 코호트로 영역 복사)를 누른다. 분자 이름이 똑같은 다른 코호트에서
   복사한 범위 안에 있는 그 코호트의 후보로 영역을 만든다. 범위 안에 후보가 없을
   때만 같은 범위를 직접 범위 영역으로 추가한다. 겹치는 영역이 있거나, 이미 모델을
   평가했거나, 후보가 없는 코호트는 이유를 적고 건너뛴다. 기존 영역은 바꾸지
   않는다. 직접 범위로 추가된 영역은 직접 범위 영역용 모델 집합으로 평가된다.

일괄 동작의 결과는 버튼 아래 목록에 코호트마다 `Applied`, `Started`, `Copied`,
`Accepted`, `Skipped`, `Failed`와 이유로 남는다.

**4단계 · 모델 확정과 실행** (3단계가 끝나야 열린다)

1. **Assess models in all cohorts**(모든 코호트 모델 평가)를 누른다. 영역이
   정해진 코호트만 각 탭의 설정으로 평가한다.
2. **Accept recommended models where unambiguous**(명확한 권장 모델만 수락)를
   누른다. 결정하지 않은 영역이 모두 명확한 코호트만 수락한다. 명확하다는 것은
   권장 모델이 있고 자동 확정을 막는 경고가 없다는 뜻이다. 그렇지 않은 영역은
   **Needs your decision**(결정이 필요한 항목)에 `Not automatic:` 뒤 코드(예:
   `near_crossing`)와 함께 나오며, 그 코호트 탭에서 직접 확정해야 한다. 이
   버튼은 누르기 전에 수락될 코호트 수, 결정이 필요한 코호트 수, 아직 준비되지
   않은 코호트 수를 보여 준다.
3. **Per-cohort model decisions**(코호트별 모델 확정) 아래 **New comparison
   output folder**(새 비교 저장 폴더)에는 작업 공간의
   `output/comparisons/comparison-YYYYMMDD-HHMMSS` 새 경로가 미리 들어 있다.
   바꿀 수 있지만 이미 있는 폴더는 쓸 수 없다. 모든 영역이 확정되면 **Fit
   reviewed cohorts independently**(검토한 코호트 독립 피팅)를 누른다. 그 위의
   준비 요약이 피팅 준비가 된 코호트, 결정이나 앞 단계가 필요한 코호트, 실행 중이거나
   오류·미적용 설정이 있는 코호트, 따로 다루는 참조의 수를 세며, 실행 전에는 아무것도
   피팅하지 않는다. 실행 중에는 **Cancel comparison**(비교 취소)이나 머리 띠의
   **Cancel**로 멈춘다. 코호트 탭의 **Cancel this cohort's operation only**(이
   코호트 작업만 취소)는 그 코호트의 작업만 멈춘다.

**5단계 · Comparison results**(비교 결과)

실행이 끝나거나 저장된 비교를 불러오면 자동으로 열린다. 위에서 아래로 요약
(코호트별 독립 분석, 합산 추정 없음, 결과가 있는 코호트·없는 코호트·참조 줄 수), 보기
선택과 비교 개요, 접힌 상세 그림, 코호트 표, 참조 줄(없으면 `No reference data`), 분자별
공통 창 요약, 접힌 창 상세와 전체 기록이 차례로 나온다. **Metal folder group**(금속
폴더 그룹)은 상세 그림에만 적용되며 코호트나 공통 창을 바꾸지 않는다. 분자 선택은
**Side by side · one molecule** 탭 안에만 있고, 나머지 세 탭(**C slopes (region-window
C)**, **Model-centre slopes (fitted centres)**, **Mean shape**)은
그룹의 모든 분자를 그린다. 다시 피팅하거나 코호트를 합치지 않는다.

비교 개요에는 위치·이동·스펙트럼 모양과 같은 구성을 담은 PNG 내려받기가 있다.
**Region / 피크 대응 및 Au 기준**을 열어 자료마다 Region과 전체
candidate/component 키를 직접 고른다. 같은 금속 안에서도 Au/Ag 사이에서도
가능하며 화학적 대응을 자동 추정하지 않는다. 0 mV 기록 중심 범위는 읽기용이고
전체 ID는 선택지에 남는다. 미선택·유효하지 않은 선택은 이유와 함께 미대응으로 남는다.

**공통 Au 0 mV 스펙트럼 기준**에서 Au 코호트·Region·피크를 따로 고른다.
정확히 인가 0.0 V인 반복 측정을 Au SPOT 안에서 먼저 평균한 뒤, SPOT 평균들을
같은 가중치로 평균한 기준 하나를 모든 선택 자료의 중심에서 뺀다. Au를 숨겨도
기준은 바뀌지 않는다. 기준이 없거나 모호하면 이동을 보류하며 OCV로 대체하지
않는다. SD는 고정 기준 조건부 SPOT 간 기술적 퍼짐이며 기준 불확도를 전파하지
않는다. 이 스펙트럼 기준은 전극 기준과 다르며 전극 기준 메타데이터는 미확인이다.

**추가 비교 플롯 → 공통 전압 · Au/Ag 겹쳐 보기**는 선택한 Au/Ag 자료를 한 축에
겹쳐 표시한다. 표시 중인 모든 자료에 실제 측정값이 있는 전압만 사용하며, 선택한
Region/피크와 공통 Au 0 mV 기준을 유지한다. 점은 자료별 평균, 오차막대는 SPOT 간
표본 SD이고 선은 평균점 연결이다. 보간하거나 기울기를 새로 피팅하지 않는다.
Au와 Ag가 모두 선택되어야 하며, 공통 전압이나 선택 피크가 없으면 이유를 표시한다.

모양은 선택한 Region별 원래 격자 패싯이며 실제 y축이 0..1이다. 관측 실선과
피팅 점선은 각각 독립 최소-최대 변환하고 관측 SD도 같은 배율로 변환한다.
음영은 표시에서만 0..1로 자르며 상수·누락 곡선은 사용 불가로 남긴다.
전위 색상 범위는 숨김 여부를 적용하기 전 전체 비교 결과에서 정하고 폴더별
관측/피팅 스펙트럼에도 전달하므로 같은 전위의 색이 유지된다. 전위 표시는 mV,
파수 표시는 소수 한 자리지만 저장 값의 V 단위와 정밀도는 바꾸지 않는다.
일반 새로 고침은 위젯과 선택을 유지한다. 개요의 Area 카드·다운로드와 별도
Relative A(V) 상세 탭은 제거되며 저장된 A 값과 기존 나란히 보기 수량은 유지된다.

**6단계**는 여러 자료 모드에서 쓰지 않는다. 비교 결과는 4단계 실행이 새 폴더에
저장한다. joint 피팅과 검토된 출판 저장은 단일 자료 모드에서 한다. 단일 자료
모드 4단계의 **Compare cohorts**(코호트 비교) 탭은 그대로 남아 있다.

수량 정의와 CLI는 [MULTICOHORT.md](MULTICOHORT.md)에 있다.

The Run path fits each requested cohort once, independently, then recomputes
region-window C/A and dependent quantities from the retained native corrected
observations using the selected-region intersection for each literal molecule.
This reprojection does not refit. Loading or rendering a saved comparison is
source-free replay and does not open raw spectra. When a window cannot be
formed, C/A is unavailable with a reason. Model-centre slopes and shape retain
the existing fit results. OCV and non-electrochemical references remain
separate reference rows, never applied potential 0 V. The comparison is
descriptive and does not pool data or grant publication approval.

## 상태와 오류

- 입력이나 cohort를 다시 적용하면 해당 입력에 의존하는 후보, 모델 결정, 결과와
  저장 승인이 폐기될 수 있다. 저장되지 않은 최종 A 결과를 바꾸려면 확인을 한 번
  더 요구한다.
- 계산 중에는 취소를 요청할 수 있다. 취소가 끝나고 공개 상태가 갱신될 때까지 새
  실행이나 저장을 시도하지 않는다.
- 경고와 제외 사유는 화면의 세부 정보에서 확인한다. 경고가 있다고 해서 source,
  cohort, 후보 역할 또는 과학적 해석을 자동으로 바꾸지 않는다.
- 경로는 Panel 서버가 실행 중인 컴퓨터의 경로이며 브라우저 업로드가 아니다.
