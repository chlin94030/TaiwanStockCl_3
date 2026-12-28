"""3.47 瀏覽器驗收（Chromium；不是 iOS 實機）。

1. 離線單檔：360／390／430／768／820／1024／1180／1400 寬、直橫兩向沒有非預期橫捲；首屏可分辨示範；
   各面向的結論與理由可見；設定頁顯示帳號空間；加密備份→錯密碼拒絕→正確密碼預覽「沒有需要匯入的內容」（重匯不重複）。
2. 本機預覽伺服器（node mobile/scripts/preview.mjs）＋模擬登入標頭：A 帳號存的持股，切到 B 帳號看不到；
   回到 A 仍在；清除後兩個帳號都不殘留。這只驗程式的隔離路徑，真實登入要在部署環境另驗（P0-04 待現場確認）。
用法：python verification/browser_347.py [--shots 資料夾]
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OFFLINE = ROOT / "KOSTO_348_Offline.html"
SHOTS = Path(sys.argv[sys.argv.index("--shots") + 1]) if "--shots" in sys.argv else None
WIDTHS = [(360, 800), (390, 844), (430, 932), (768, 1024), (820, 1180), (1024, 768), (1180, 820), (1400, 960), (844, 390)]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def offline(browser):
    for w, h in WIDTHS:
        tab = browser.new_page(viewport=dict(width=w, height=h), locale="zh-TW", offline=True)
        errors = []
        tab.on("pageerror", lambda e: errors.append(str(e)[:180]))
        tab.set_default_timeout(8000)
        tab.goto(OFFLINE.as_uri())
        tab.locator("header").wait_for()
        assert "示範" in tab.locator(".banner").inner_text(), "首屏要能分辨示範"
        assert tab.locator(".faces dt").count() >= 3, "每個標的列出各面向的結論與理由"                    # 3.52.0：原本是「加分最多／扣分最多」一行，改成和桌面相同的面向表
        for name in ["今日", "排名", "組合", "驗效", "設定"]:
            tab.locator("nav").get_by_role("button", name=name, exact=True).click()
            assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), (w, h, name)
            nav = tab.locator("nav").bounding_box()
            assert nav and nav["height"] > 20
            if SHOTS and (w, h) in [(390, 844), (1024, 768)] and name in ("今日", "設定"):
                tab.screenshot(path=str(SHOTS / f"{w}x{h}_{name}.png"))
        assert "本機檔案（無帳號）" in tab.locator("main").inner_text()
        assert not errors, errors
        print(w, h, "PASS viewport, demo banner, pro/con, settings space")
        tab.close()
    # 加密備份與還原預覽（離線檔，local 空間）
    tab = browser.new_page(viewport=dict(width=390, height=844), locale="zh-TW", offline=True, accept_downloads=True)
    tab.set_default_timeout(15000)
    tab.goto(OFFLINE.as_uri())
    tab.locator("header").wait_for()
    tab.locator("nav").get_by_role("button", name="組合", exact=True).click()
    tab.locator("#hold").fill("2330,6,半導體")
    tab.get_by_role("button", name="套用並儲存").click()
    tab.locator("nav").get_by_role("button", name="設定", exact=True).click()
    tab.get_by_role("button", name="加密備份全部本機資料").click()
    tab.locator("#pw1").fill("kosto-test-pass")
    tab.locator("#pw2").fill("kosto-test-pass")
    with tab.expect_download() as d:
        tab.get_by_role("button", name="產生加密備份").click()
    path = Path(d.value.path())
    blob = json.loads(path.read_text())
    assert blob["format"] == "kosto-backup" and "2330" not in path.read_text(), "備份內容需加密"
    tab.get_by_role("button", name="從備份還原（先預覽）").click()
    tab.locator("#bpw").fill("wrong-password")
    tab.locator("#bfile").set_input_files(str(path))
    tab.locator("#err").get_by_text("密碼錯誤或檔案損壞").wait_for()
    tab.locator("#bpw").fill("kosto-test-pass")
    tab.locator("#bfile").set_input_files([])
    tab.locator("#bfile").set_input_files(str(path))
    tab.get_by_text("沒有需要匯入的內容").wait_for()
    if SHOTS:
        tab.screenshot(path=str(SHOTS / "restore_preview.png"))
    print("PASS encrypted backup, wrong password refused, re-import adds nothing")
    tab.close()


def spaces(browser):
    port = free_port()
    proc = subprocess.Popen(["node", "scripts/preview.mjs", "--port", str(port)], cwd=ROOT / "mobile",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=.2).close()
                break
            except OSError:
                time.sleep(.1)
        ctx = browser.new_context(viewport=dict(width=390, height=844), locale="zh-TW",
                                  extra_http_headers={"oai-authenticated-user-id": "tester-a"})
        tab = ctx.new_page()
        tab.set_default_timeout(10000)
        url = f"http://127.0.0.1:{port}/"
        tab.goto(url)
        tab.locator("header").wait_for()
        tab.locator("nav").get_by_role("button", name="組合", exact=True).click()
        tab.locator("#hold").fill("2330,6,半導體")
        tab.get_by_role("button", name="套用並儲存").click()
        tab.locator("nav").get_by_role("button", name="設定", exact=True).click()
        a_label = tab.locator("main").inner_text()
        assert "登入帳號" in a_label
        ctx.set_extra_http_headers({"oai-authenticated-user-id": "tester-b"})
        tab.reload()
        tab.locator("header").wait_for()
        tab.locator("#toast").get_by_text("已切換到另一個帳號").wait_for()
        tab.locator("nav").get_by_role("button", name="組合", exact=True).click()
        assert tab.locator("#hold").input_value() == "", "B 帳號不能看到 A 的持股"
        ctx.set_extra_http_headers({"oai-authenticated-user-id": "tester-a"})
        tab.reload()
        tab.locator("header").wait_for()
        tab.locator("nav").get_by_role("button", name="組合", exact=True).click()
        assert tab.locator("#hold").input_value() == "2330,6,半導體", "回到 A 帳號資料仍在"
        tab.locator("nav").get_by_role("button", name="設定", exact=True).click()
        tab.get_by_role("button", name="清除此裝置的 KOSTO 資料").click()
        tab.get_by_role("button", name="確認永久清除").click()
        tab.locator("header").wait_for()
        left = tab.evaluate("Object.keys(localStorage).filter(k=>k.startsWith('kosto34')).filter(k=>!k.endsWith(':last')&&!k.endsWith(':market'))")
        assert not [k for k in left if ":account:" in k or ":log:" in k or ":fav" in k], left
        tab.locator("header").wait_for()
        r = tab.request.get(url + "api/close?s=TW&t=2330", headers={"oai-authenticated-user-id": ""})
        print("PASS space isolation A/B, reset leaves no account data; whoami status", r.status)
        ctx.close()
    finally:
        proc.terminate()


if __name__ == "__main__":
    if SHOTS:
        SHOTS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pl:
        b = pl.chromium.launch(headless=True, executable_path=os.environ.get("KOSTO_CHROMIUM") or None)
        print("Chromium", b.version)
        offline(b)
        spaces(b)
        b.close()
