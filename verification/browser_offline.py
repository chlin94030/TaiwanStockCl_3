"""Optional local UI acceptance. Use Playwright with installed Chromium (see docs/v346)."""
from pathlib import Path
import os
from playwright.sync_api import sync_playwright
project=Path(__file__).resolve().parents[1]
with sync_playwright() as pl:
    browser=pl.chromium.launch(headless=True,executable_path=os.environ.get("KOSTO_CHROMIUM") or None)
    print('Chromium',browser.version)
    for w,h in [(360,800),(390,844),(820,1180),(1180,820),(1400,960)]:
        tab=browser.new_page(viewport=dict(width=w,height=h),locale='zh-TW',offline=True)
        errors=[]
        tab.set_default_timeout(6500)
        tab.on("pageerror",lambda e:errors.append(str(e)[:180]))
        tab.goto((project/'KOSTO_348_Offline.html').as_uri())
        tab.locator("header").wait_for()
        for name in ['今日','排名','組合','驗效','設定']:
            tab.locator("nav").get_by_role('button',name=name,exact=True).click()
            assert tab.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),(w,name)
            assert "示範" in tab.locator("body").inner_text()
            if os.environ.get("KOSTO_RENDER_TO") and w in [390,820] and name in ['今日','排名']:
                tab.screenshot(path=str(Path(os.environ["KOSTO_RENDER_TO"])/(str(w)+name+'.png')))
        tab.locator("header").get_by_role('button',name="更新資料",exact=True).click()
        assert "本機檔案版" in tab.locator("dialog").inner_text()
        assert tab.locator('[data-do=fetch]').count()==0
        tab.locator('#file').set_input_files(str(project/'docs/daily/DEMO_TW.csv'))
        tab.locator('dialog').wait_for(state='hidden')
        tab.locator("nav").get_by_role('button',name='排名',exact=True).click()
        tab.locator('#q').fill('TW01')
        assert "雲河實業甲" in tab.locator('#ranks').inner_text()
        tab.locator("nav").get_by_role('button',name='驗效',exact=True).click()
        assert tab.locator('[data-do=seal]').count()==0
        assert not errors,errors
        print(w,h,"PASS navigation, viewport, CSV, search, demo cannot be sealed")
        tab.close()
    browser.close()

