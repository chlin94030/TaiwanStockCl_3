"""3.50.0 攝影棚：每個產業、每一頁都真的有照片；照片跟著名單走；字在照片上讀得到；照片沒上傳時退回向量插圖。"""
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from kosto import art, chainmap, openers, paper, photo as F, plates as PL, supply

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
OFFICIAL = ("水泥工業 食品工業 塑膠工業 紡織纖維 電機機械 電器電纜 玻璃陶瓷 造紙工業 鋼鐵工業 橡膠工業 汽車工業 半導體業 電腦及週邊設備業 光電業 通信網路業 電子零組件業 電子通路業 資訊服務業 其他電子業 "
            "建材營造業 航運業 觀光餐旅 金融保險業 貿易百貨業 油電燃氣業 化學工業 生技醫療業 綠能環保 數位雲端 運動休閒 居家生活 文化創意業 農業科技業").split()


def _size(p: Path) -> tuple[int, int]:
    b = p.read_bytes()[:40]
    assert b[:4] == b"RIFF" and b[8:12] == b"WEBP", p.name
    if b[12:16] == b"VP8X":
        return 1 + int.from_bytes(b[24:27], "little"), 1 + int.from_bytes(b[27:30], "little")
    if b[12:16] == b"VP8L":
        v = int.from_bytes(b[21:25], "little")
        return (v & 0x3FFF) + 1, ((v >> 14) & 0x3FFF) + 1
    return tuple(x & 0x3FFF for x in struct.unpack("<HH", b[26:30]))


# ------------------------------------------------------------------ 檔案
def test_every_sector_group_and_page_has_a_real_photo():
    idx = F.index()
    need = {f"s_{k}" for k in F.ALT} | {f"p_{k}" for k in F.PAGE_ALT} | {f"x_{k}" for k in ("man", "dog", "run", "sun", "moon", "cloud", "dark", "drop", "bolt", "bow")}
    assert need == set(idx), need ^ set(idx)
    assert {p.stem for p in F.DIR.glob("*.webp")} == set(idx)                                             # 沒有多餘、也沒有漏登記的圖
    for k in need:
        p = F.DIR / f"{k}.webp"
        w, h = _size(p)
        assert p.stat().st_size < 160_000, (k, p.stat().st_size)
        assert (w, h) == (1600, 900) if k[0] != "x" else (w, h) == (idx[k]["w"], idx[k]["h"]), k
    assert sum(p.stat().st_size for p in F.DIR.glob("*.webp")) < 5_000_000
    used = {x for v in F.SECTOR.values() for x in v} | set(F.GROUP.values()) | set(F.LAYER.values()) | {"solids"}
    assert used <= set(F.ALT) and set(F.ALT) - used <= set(), set(F.ALT) - used
    assert set(F.PAGE_ALT) == set(openers.PAGES) | {"cover"}


def test_every_official_industry_and_supply_group_is_mapped():
    for s in OFFICIAL:
        assert F.scene_of("", s) != "solids", s
    assert F.scene_of("", "其他") == F.scene_of("", "沒看過的產業") == "solids"
    assert set(F.GROUP) == set(supply.SUBGROUPS) and set(F.LAYER) == {x[0] for x in supply.LAYERS}
    assert F.scene_of("2330", "半導體業") == "semi" and F.scene_of("2454", "半導體業") == "chip_design" and F.scene_of("3017", "電腦及週邊設備業") == "thermal"      # 細族群比官方產業別準
    assert F.scene_of("2603", "航運業") == "shipping"


# ------------------------------------------------------------------ 選圖
def test_a_sheet_repeats_a_photo_only_when_the_industry_has_no_other():
    r = F.scenes([{"t": "", "sector": "半導體業"}] * 4 + [{"t": "", "sector": "航運業"}] * 2)
    assert [x[0] for x in r] == ["semi", "chip_design", "tray", "semi", "shipping", "shipping"] and [x[1] for x in r] == [False, False, False, True, False, True]
    assert F.scenes([{"t": "", "sector": "光電業"}], "panel")[0][0] == "lens"                              # 封面用過的那張讓給封面
    assert F.scenes([{"t": "", "sector": "航運業"}], "shipping")[0] == ("shipping", False)


def test_the_cover_industry_is_the_one_holding_the_most_money():
    rows = [{"t": "1", "name": "甲", "sector": "鋼鐵工業", "w": .19}, {"t": "2", "name": "乙", "sector": "航運業", "w": .17}, {"t": "3", "name": "丙", "sector": "航運業", "w": .15}]
    x = F.lead(rows)
    assert (x["sector"], x["n"], x["scene"]) == ("航運業", 2, "shipping") and x["w"] == pytest.approx(.32)
    assert F.lead([{**r, "w": None} for r in rows])["sector"] == "航運業"                                  # 沒有權重就看檔數
    assert F.lead([]) is None
    src = APP[APP.index("def today_status"):APP.index("def sheet_rows")]
    assert "PH." not in src and "p_cover" not in src and "TD.crowd(" in src                              # v3.58.0 改成第一張卡的第三格「三份合計最集中」； 3.52.0 使用者要求拿掉首頁大照片：最集中的產業改用一句話講（facets.tally）


def test_sheet_shows_every_pick_in_rank_order_with_its_weight():
    w = [.19, .17, .15, .13, .12, .1, .08, .06]
    rows = [{"t": str(1100 + i), "name": f"<b>{i}", "sector": s, "w": q, "why": "動能"} for i, (q, s) in enumerate(zip(w, OFFICIAL))]
    h = F.sheet(rows, "2026-10-23")
    assert re.findall(r"<i>(\d)</i>", h) == list("12345678") and "<b><b>" not in h and re.findall(r"占名單 (\d+)%", h) == [f"{100 * q:.0f}" for q in w]
    assert "8 檔，8 個產業" in h and F.NOTE in h and h.count("loading='lazy'") == 8 and "class='x s1'" in h
    assert all(f"stock?s={r['t']}'" in h for r in rows) and h.count(" big'") == 1
    assert "class='x s4'" in F.sheet(rows[:4]) and " big'" not in F.sheet(rows[:4]) and F.sheet([]) == ""


# ------------------------------------------------------------------ 讀得到
def _lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def test_text_over_photos_keeps_enough_contrast():
    for k, v in F.index().items():
        if "st" not in v:
            continue
        t = _lum("#ffffff" if v["ink"] == "w" else "#16171b")
        for c in v["st"]:
            a, b = sorted((t, _lum(c)), reverse=True)
            assert (a + .05) / (b + .05) >= 4.5, (k, c)
        assert 0 <= v["p1"] <= 100 and 0 <= v["p2"] <= 100
        assert len(v["st"]) == 9 and f"--c0:{v['st'][0]}" in F.bg(k)


def test_photos_carry_alt_text_and_are_labelled_as_imagery():
    for k in F.index():
        if k[0] != "x":
            assert len(F.alt(k)) >= 2 and F.alt(k) in F.wide(k) + F.crop(k)
    assert "不是公司的產品" in F.NOTE and "由程式算繪" in F.NOTE
    assert (F.DIR / "README.txt").read_text(encoding="utf-8").count("Blender") >= 1
    assert all((ROOT / "scripts" / "studio" / f).exists() for f in ("kit.py", "sectors.py", "pages.py", "shoot.py", "pack.py"))


# ------------------------------------------------------------------ 圖上的數字仍然是真的
def test_wooden_figures_keep_the_real_leash_and_terrain():
    r = np.random.default_rng(7)
    up = 15000 * np.cumprod(1 + np.r_[r.normal(0, .004, 300), np.full(60, .004)])
    dn = 15000 * np.cumprod(1 + np.r_[r.normal(0, .004, 300), np.full(60, -.004)])
    X = lambda s, k: float(re.search(rf"translate\(([\d.]+) [\d.]+\)'><image href='app/static/art/x_{k}", s)[1])            # noqa: E731
    a, i = PL.cover(up)
    b, j = PL.cover(dn)
    assert i["dist"] > .08 and X(a, "run") > X(a, "man") and j["dist"] < -.08 and X(b, "run") < X(b, "man")               # 高於均線狗在前面，低於均線狗在後面
    near = PL.cover(np.r_[np.full(300, 100.), np.full(60, 101.)])[0]
    assert "x_dog" in near and X(a, "run") - X(a, "man") > X(near, "dog") - X(near, "man")                                # 離均線越遠，牽繩越長
    assert "240 日均線" in a and "地面是加權指數最近 120 個交易日的走勢" in a


def test_weather_cover_uses_the_index_as_the_ground():
    y = list(np.linspace(100, 130, 60))
    s = art.cover(y, "rain", label="預估開盤 -0.8%", chg=-.008)
    assert "x_drop" in s and "x_cloud" in s and "x_dog" in s and "預估開盤 -0.8%" in s
    p = [float(v.split()[1]) for v in re.search(r"<path d='M([^']+)' fill='none'", s)[1].split(" L")]
    assert p[0] > p[-1] and all(a >= b - 1e-6 for a, b in zip(p, p[1:]))                                                  # 指數一路漲，地形就一路往上
    assert "x_moon" in art.cover(y, "sunny", night=True) and "x_sun" in art.cover(y, "sunny")


# ------------------------------------------------------------------ 缺檔、轉傳
def test_without_the_photo_folder_everything_falls_back_to_drawings(monkeypatch):
    monkeypatch.setattr(F, "index", lambda: {})
    h = openers.html("market")
    assert "<h1>大盤</h1>" in h and "app/static/art" not in h                                             # 3.52.0 頁首本來就沒有圖
    assert "app/static/art" not in PL.cover(np.linspace(100, 120, 400))[0] + art.cover(list(range(60)), "sunny") and F.strip([{"t": "1", "name": "a"}]) == "" == F.band("s_semi", "x")
    import pandas as pd
    assert "cm-layer np" in chainmap.overview_html(pd.DataFrame(columns=["r20", "x20", "n"]))
    s = APP.split("def today_status")[1].split("\ndef ")[0]
    assert "kq-cover" not in s and "art/" not in s and "app/static/art" not in openers.html("rebound")        # 3.52.0 首頁與頁首都不用照片，更新傳到一半也不會缺圖


def test_the_shared_morning_paper_carries_its_own_pictures():
    s = F.embed(art.cover(list(range(60)), "partly"))
    assert "app/static/" not in s and s.count("data:image/webp;base64,") >= 3
    assert "embed(" in Path(paper.__file__).read_text(encoding="utf-8")


def test_new_class_names_do_not_collide_with_older_styles():
    """做這一版時撞過一次名：新的照片列和舊的「分析依據」標籤列都叫 kq-strip，標籤被撐開。"""
    from kosto import mag, ui
    cut = mag.CSS.index("v3.50.0 攝影棚")
    old = ui.CSS_BODY + mag.CSS[:cut]
    new = set(re.findall(r"\.(kq-(?:im|ph|sheet|pics|leash|gh))\b(?![\w-])", mag.CSS[cut:]))
    assert new == {"kq-im", "kq-ph", "kq-sheet", "kq-pics", "kq-leash", "kq-gh"}
    assert not [c for c in new if re.search(rf"\.{c}(?![\w-])", old)]
