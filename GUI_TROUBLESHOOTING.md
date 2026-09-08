# SERS Analysis GUI 문제 해결 가이드

## 🔍 GUI가 보이지 않을 때

### 1️⃣ **첫 번째 시도: Widget Manager 활성화**

노트북에서 다음 셀을 실행하세요:

```python
# Colab widget manager 활성화
from google.colab import output
output.enable_custom_widget_manager()

import ipywidgets as widgets
print(f"ipywidgets version: {widgets.__version__}")

# 간단한 테스트 위젯
test_widget = widgets.IntSlider(description='Test', min=0, max=10, value=5)
display(test_widget)
```

**결과:**
- ✅ 슬라이더가 보이면 → ipywidgets가 정상 작동
- ❌ 슬라이더가 안 보이면 → 다음 단계로

---

### 2️⃣ **두 번째 시도: 런타임 재시작**

1. 메뉴: `런타임` → `런타임 다시 시작`
2. 모든 셀을 처음부터 다시 실행
3. GUI 셀 실행

---

### 3️⃣ **세 번째 시도: ipywidgets 재설치**

```python
!pip uninstall -y ipywidgets widgetsnbextension jupyterlab-widgets
!pip install ipywidgets==8.1.5

# 런타임 재시작 필요
```

런타임 재시작 후 다시 시도하세요.

---

### 4️⃣ **네 번째 시도: 대체 GUI 로딩 방법**

```python
import importlib
import sers_core.gui as gui_mod

# 강제 리로드
importlib.reload(gui_mod)

# Widget manager 명시적 활성화
from google.colab import output
output.enable_custom_widget_manager()

# GUI 실행
NIR_ROOT = '/content/drive/MyDrive/KAIST/_CCM/SERS/NIR'
app = gui_mod.launch_nir_selector_gui(NIR_ROOT)

# 명시적 display
from IPython.display import display
display(app)
```

---

## 🐛 일반적인 문제들

### **문제 1: "Output widgets are not supported in Colab"**

**해결:**
```python
from google.colab import output
output.enable_custom_widget_manager()
```
이 코드를 GUI 실행 **전에** 반드시 실행하세요.

---

### **문제 2: GUI가 로드되었지만 화면이 비어있음**

**원인:** 셀 출력이 접혀있을 수 있음

**해결:**
1. 셀 왼쪽의 출력 영역을 클릭하여 확장
2. 위로 스크롤하여 위젯 찾기

---

### **문제 3: "module 'ipywidgets' has no attribute 'IntSlider'"**

**원인:** ipywidgets 버전 문제

**해결:**
```python
!pip install --upgrade ipywidgets
```

런타임 재시작 필요

---

## ✅ 정상 작동 확인

GUI가 정상적으로 로드되면 다음과 같이 표시됩니다:

```
============================================================
🚀 Launching SERS Analysis GUI...
📦 Version: 2026-02-24-metacognitive-v8
============================================================

✅ Colab widget manager enabled

[여기에 GUI 위젯이 표시됨]

✅ GUI loaded successfully!
```

---

## 📞 추가 도움

위 방법들로도 해결되지 않으면:

1. Colab 노트북 URL 확인
2. 브라우저 콘솔 (F12) 에러 메시지 확인
3. 브라우저 캐시 삭제 후 재시도
4. 다른 브라우저에서 시도 (Chrome 권장)

---

## 🚀 빠른 시작 템플릿

문제없이 시작하려면 이 순서대로:

```python
# Cell 1: Setup
import os
import sys
from pathlib import Path
from google.colab import drive, output

# Mount drive
drive.mount('/content/drive', force_remount=False)

# Enable widgets
output.enable_custom_widget_manager()

# Set project directory
os.chdir('/content/drive/MyDrive/.SERS_analysis')
if '/content/drive/MyDrive/.SERS_analysis' not in sys.path:
    sys.path.insert(0, '/content/drive/MyDrive/.SERS_analysis')

print("✅ Setup complete")
```

```python
# Cell 2: Import and check
import importlib
import sers_core
import sers_core.gui as gui_mod

importlib.reload(gui_mod)
importlib.reload(sers_core)

from sers_core import GUI_VERSION
print(f"Loaded GUI_VERSION: {GUI_VERSION}")
```

```python
# Cell 3: Launch GUI
from IPython.display import display

NIR_ROOT = '/content/drive/MyDrive/KAIST/_CCM/SERS/NIR'
app = gui_mod.launch_nir_selector_gui(NIR_ROOT)
```

이 순서대로 실행하면 GUI가 정상적으로 표시됩니다! 🎉
