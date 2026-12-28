"""Kosto Lab — 科斯托蘭尼量化選股實驗室.

Architecture (deliberately different from Alpha Radar V22):
  GitHub Actions (data + heavy research)  ->  Parquet store  ->  wide date x ticker panel
  -> vectorised factor library (技術/籌碼/基本/科斯托蘭尼)  -> pool tests  -> IC-IR hierarchical weights
  -> tranche (overlapping) backtester  -> research bundle (.npz)  -> Streamlit (seconds-level re-tuning)
"""
__version__ = "3.52.0"
APP_NAME = "Kosto Lab 科斯托蘭尼量化選股實驗室"

from .release import guard as _guard  # noqa: E402  v3.51.0 更新只傳了一部分就先停下來說清楚，不要讓新舊模組混著跑

_guard()
