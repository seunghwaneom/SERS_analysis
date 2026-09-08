from __future__ import annotations

import re

DATE_DIR_RE = re.compile(r"^\d{8}$")
METAL_DIR_RE = re.compile(r"^(Au|Ag|Cu)([^a-zA-Z].*)?$", re.IGNORECASE)
SPOT_DIR_RE = re.compile(r"^SPOT\s*[A-Z]\d*$", re.IGNORECASE)
