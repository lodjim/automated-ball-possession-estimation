"""Automated ball possession estimation in football."""
import os
from pathlib import Path

for name, subdir in [("YOLO_CONFIG_DIR", "yolo"), ("MPLCONFIGDIR", "mpl")]:
    os.environ.setdefault(name, str(Path(".cache", subdir).resolve()))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
