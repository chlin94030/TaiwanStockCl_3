"""v3.49.6：Yahoo 來源改為 App 預設關閉。舊測試用假連線測解析與重試，這裡代表「使用者已確認」；預設關閉的行為由 test_v3496_quotes.py 另外測。"""
import os

os.environ.setdefault("KOSTO_YAHOO", "1")
