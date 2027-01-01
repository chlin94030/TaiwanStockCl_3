"""v3.57.0 先給重點：每一頁最上面三到四個重點，長說明收成一行，點了才展開。

使用者 2027-01-01：「大部分頁面太多解釋型文字，文字太多反而不知道重點在哪，請條列式重點」。
做法分兩層：
  strip()    每一頁自己的重點：一個大字（數字或結論）＋一句二十字以內的話。
  slim()     全站共用的規矩：灰色的說明文字超過 LONG 個字，就收成「第一句…」一行，內容一個字都不刪。
  chapters() 一個分頁裡有很多段時，第一段照樣攤開，後面每一段收成一行題目，點了才展開；內容一樣不刪。
警告（kq-warn、kq-pause）、表格、清單不收；連結和展開鈕裡面的字也不動。"""
from __future__ import annotations

import contextvars
import html as _h
import re
from functools import lru_cache
from html.parser import HTMLParser

LONG = 46                                                             # 手機一行約 23 個字，超過兩行就收起來
LEAD = 24
MUTED = {"kq-muted", "nt", "kq-note", "sc"}
KEEP = "keep"
NO_IN = {"a", "summary", "button", "label", "figcaption", "svg", "td", "th", "dt", "dd", "h1", "h2", "h3", "h4"}
BLOCK = {"div", "p", "ul", "ol", "li", "table", "tr", "td", "details", "section", "figure", "svg", "dl", "h1", "h2", "h3", "h4", "pre", "form", "iframe", "br"}
VOID = {"br", "img", "hr", "input", "path", "circle", "rect", "line", "meta", "link", "polyline", "polygon", "use", "stop", "ellipse", "source", "col", "wbr"}
_TAG = re.compile(r"<[^>]+>")
_CUT = re.compile(r"[。；：:！？]|（|，")


def seen(x: str) -> str:
    """畫面上看得到的字。"""
    return re.sub(r"\s+", " ", _h.unescape(_TAG.sub("", str(x)))).strip()


def lead(x: str, n: int = LEAD) -> str:
    """第一句（二十來字以內），當成收起來時的標題。"""
    t = seen(x)
    m = _CUT.search(t, 5)
    s = t[: m.start()] if m and m.start() <= n else t[:n]
    return s.strip(" ，、（(") + ("…" if len(s) < len(t) else "")


def fold(x: str, title: str | None = None, cls: str = "") -> str:
    """一行小字，點了展開。x 是 HTML。"""
    return f"<details class='ky-n{' ' + cls if cls else ''}'><summary>{_h.escape(title or lead(x))}</summary><div>{x}</div></details>"


class _Scan(HTMLParser):
    """找出可以收的段落：[(起, 迄, 內容起, 內容迄)]。只看灰色說明、裡面沒有別的區塊、外面不是連結或標題。"""

    def __init__(self, s: str):
        super().__init__(convert_charrefs=False)
        self.s, self.st, self.out = s, [], []
        self.line = [0]
        for i, c in enumerate(s):
            if c == "\n":
                self.line.append(i + 1)
        self.feed(s)

    def at(self) -> int:
        a, b = self.getpos()
        return self.line[a - 1] + b

    def handle_starttag(self, tag, attrs):
        if tag in VOID:
            if tag == "br":
                for q in self.st:
                    q[3] = True
            return
        c = set((dict(attrs).get("class") or "").split())
        if tag in BLOCK:
            for q in self.st:
                q[3] = True                                              # 裡面還有別的區塊：外層不是單純一段字
        i = self.at()
        shut = tag == "details" or any(q[5] for q in self.st) or any(q[0] in NO_IN for q in self.st)              # 已經收在摺疊裡的不再收一次
        self.st.append([tag, i, i + len(self.get_starttag_text()), False, bool(c & MUTED) and KEEP not in c and tag in ("div", "p"), shut])

    def handle_startendtag(self, tag, attrs):
        return

    def handle_endtag(self, tag):
        for k in range(len(self.st) - 1, -1, -1):
            if self.st[k][0] == tag:
                t, a, b, blk, ok, inside = self.st[k]
                del self.st[k:]
                i = self.at()
                if ok and not blk and not inside:
                    e = self.s.index(">", i) + 1
                    self.out.append((a, e, b, i))
                return


@lru_cache(maxsize=768)
def slim(s: str) -> str:
    """把 HTML 裡超過 LONG 個字的灰色說明收成一行；其他一律不動。解析失敗就原樣回傳。"""
    if not any(f"{k}" in s for k in ("kq-muted", "'nt'", '"nt"', "kq-note")):
        return s
    try:
        out, last = [], 0
        for a, e, b, i in sorted(_Scan(s).out):
            t = s[b:i]
            if a < last or len(seen(t)) <= LONG:
                continue
            out += [s[last:a], fold(s[a:e], lead(t))]
            last = e
        return "".join(out) + s[last:] if out else s
    except Exception:  # noqa: BLE001
        return s


def caption(t: str) -> str | None:
    """st.caption 的長說明：回傳收起來的版本（內容維持 Markdown）；不長就回傳 None。"""
    x = str(t)
    if len(seen(re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", x.replace("**", "")))) <= LONG:
        return None
    ti = lead(re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", x.replace("**", "").replace("`", "")))
    return f"<details class='ky-n cap'><summary>{_h.escape(ti)}</summary>\n\n{x}\n\n</details>"


# ------------------------------------------------------------------ 分段收起
_CH: contextvars.ContextVar = contextvars.ContextVar("kq_chapters", default=None)
_HD = "<div class='kq-h'>"
_PAIR = ("div", "details", "ul", "ol", "table", "section", "figure")


def pieces(s: str) -> list[tuple[str, str]]:
    """HTML 依 ui.section 的標題切段：[(標題, 內容)]，第一段沒有標題時標題是空字串。包在別的區塊裡的標題不切（切了版面會壞）。"""
    cut, last, bal = [0], 0, dict.fromkeys(_PAIR, 0)
    for m in re.finditer(re.escape(_HD), s):
        q = s[last: m.start()]
        for t in _PAIR:
            bal[t] += len(re.findall(rf"<{t}[\s>]", q)) - q.count(f"</{t}>")
        last = m.start()
        if not any(bal.values()):
            cut.append(m.start())
    ti = lambda q: seen(q.split("<span class='t'>", 1)[1].split("</span>", 1)[0]) if q.startswith(_HD) and "<span class='t'>" in q else ""      # noqa: E731
    return [(ti(q), q) for a, b in zip(cut, [*cut[1:], len(s)]) if (q := s[a:b]).strip()]


def label(t: str) -> str:
    """展開列的標題是 Markdown，特殊符號要跳脫。"""
    return re.sub(r"([\\`*_\[\]$~:#])", r"\\\1", t)


class chapters:
    """with KY.chapters("名稱")：前 open 段照樣攤開，之後每遇到一個 ui.section 標題就換一個展開列。
    只看最外層：標題在別的 with 區塊裡、或在另一個會自己重跑的 fragment 裡，照原樣畫，不收；fragment 要收，就在它自己裡面開一個。"""

    def __init__(self, key: str, open: int = 1, title: str = "想看更多"):                                    # noqa: A002
        self.key, self.open, self.title, self.n, self.box, self.ex, self.base, self.frag = key, open, title, 0, None, None, 0, None

    @staticmethod
    def depth() -> int:
        """現在在第幾層 with 裡。Streamlit 改版而讀不到時回 −1：不收，照原樣全部攤開。"""
        try:
            from streamlit.delta_generator_singletons import context_dg_stack
            return len(context_dg_stack.get())
        except Exception:  # noqa: BLE001
            return -1

    @staticmethod
    def fragment():
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            return getattr(get_script_run_ctx(suppress_warning=True), "current_fragment_id", None)
        except Exception:  # noqa: BLE001
            return None

    def __enter__(self):
        self.base, self.tok, self.frag = self.depth(), _CH.set(self), self.fragment()
        return self

    def __exit__(self, *e):
        for q in (self.ex, self.box):
            if q is not None:
                q.__exit__(None, None, None)
        self.ex = self.box = None
        _CH.reset(self.tok)
        return False

    def on(self, dg) -> bool:
        import streamlit as st
        return self.base >= 0 and dg is getattr(st, "_main", None) and self.fragment() == self.frag and self.depth() == self.base + (self.box is not None) + (self.ex is not None)

    def turn(self, t: str) -> bool:
        """遇到一個新的段落標題；回傳這一段是不是收起來的。"""
        import streamlit as st
        self.n += 1
        if self.n <= self.open:
            return False
        if self.ex is not None:
            self.ex.__exit__(None, None, None)
            self.ex = None
        if self.box is None:
            self.box = st.container(key=f"kq_more_{self.key}")
            self.box.__enter__()
            _RAW["markdown"](st._main, f"<p class='ky-mh'>{_h.escape(self.title)}</p>", unsafe_allow_html=True)
        self.ex = st.expander(label(t), expanded=False)
        self.ex.__enter__()
        return True


class within:
    """把 st.tabs 的一個分頁和 chapters 綁在一起：with 這個分頁，就同時分段收起。"""

    def __init__(self, tab, *a, **k):
        self.tab, self.ch = tab, chapters(*a, **k)

    def __enter__(self):
        self.tab.__enter__()
        self.ch.__enter__()
        return self.tab

    def __exit__(self, *e):
        self.ch.__exit__(*e)
        return self.tab.__exit__(*e)


def folded() -> bool:
    """現在寫的內容是不是已經在收起來的一段裡面：是的話，裡面的展開列就直接打開，不用點兩次。"""
    ch = _CH.get()
    return ch is not None and ch.ex is not None


_RAW: dict = {}


def install() -> bool:
    """整個 App 只在這裡套一次：所有灰色說明都走同一個規矩（包含分頁模組）。Streamlit 改版而套不上時，照原樣顯示，不影響功能。"""
    try:
        from streamlit.delta_generator import DeltaGenerator as G
        if getattr(G, "_kosto_slim", False):
            return True
        md, cp = G.markdown, G.caption

        _RAW["markdown"] = md

        def markdown(self, body, unsafe_allow_html=False, **kw):
            if not (unsafe_allow_html and isinstance(body, str)):
                return md(self, body, unsafe_allow_html=unsafe_allow_html, **kw)
            ch = _CH.get()
            if ch is None or _HD not in body or not ch.on(self):
                return md(self, slim(body), unsafe_allow_html=True, **kw)
            out = None
            for t, q in pieces(body):
                if t and ch.turn(t):
                    q = q.replace(_HD, "<div class='kq-h in'>", 1)            # 題目已經在展開列上，裡面只留副標
                out = md(self, slim(q), unsafe_allow_html=True, **kw)
            return out

        def cap(self, body, unsafe_allow_html=False, **kw):
            x = caption(body) if isinstance(body, str) else None
            return cp(self, body, unsafe_allow_html=unsafe_allow_html, **kw) if x is None else md(self, x, unsafe_allow_html=True)
        markdown.__doc__, cap.__doc__ = md.__doc__, cp.__doc__
        G.markdown, G.caption, G._kosto_slim = markdown, cap, True
        import streamlit as st
        st.markdown, st.caption = st._main.markdown if hasattr(st, "_main") else st.markdown, st._main.caption if hasattr(st, "_main") else st.caption
        return True
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ 重點列
def strip(items: list[tuple], cls: str = "") -> str:
    """三到四個重點。items＝[(大字, 一句話)] 或 [(大字, 一句話, 連結)] 或 [(大字, 一句話, 連結, 等級)]；等級 hot＝琥珀色、up／dn＝漲跌。空的不畫。"""
    xs = [(*q, "", "")[:4] for q in items if q and q[0] not in (None, "", "–")][:4]
    if not xs:
        return ""
    li = ""
    for a, b, href, lv in xs:
        t = f"<b class='{lv or ''}'>{a}</b><span>{b}</span>"
        li += f"<li>{f'<a href="{_h.escape(href)}" target="_self">{t}</a>' if href else t}</li>"
    return f"<ul class='ky{' ' + cls if cls else ''}' style='--n:{len(xs)}' aria-label='這一頁的重點'>{li}</ul>"


def agenda(rows: list[tuple]) -> str:
    """一張清單掃完整份內容：小標、結論、補充。rows＝[(小標, 結論, 補充, 顏色)]。"""
    li = "".join(f"<li class='{t}'><em>{_h.escape(a)}</em><b>{_h.escape(b)}</b><span>{_h.escape(c)}</span></li>" for a, b, c, t in rows)
    return f"<ul class='ky-ag'>{li}</ul>" if rows else ""


CSS = """
/* ================= v3.57.0 先給重點 ================= */
.stMarkdown :is(ul.ky,ol.ul-b,ul.rd-3,ul.rd-bs,.rd-ls ul,.rd-hb ul,.ul-t ul,.ul-b ul.wy) { width:100% !important; max-width:none !important; box-sizing:border-box; }
.stMarkdown ul.ky { list-style:none; display:grid; grid-template-columns:repeat(var(--n,3),minmax(0,1fr)); gap:0; margin:0 0 18px !important; padding:0 !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); overflow:hidden; } .ky > li { margin:0 !important; padding:13px 20px 13px !important; border-left:1px solid var(--line2); min-width:0; } .ky > li:first-child { border-left:0; } .ky li b { display:block; font-size:21px; font-weight:600; line-height:1.35; letter-spacing:-.01em; color:var(--strong); font-variant-numeric:tabular-nums; } .ky li b small { font-size:13px; font-weight:500; margin-left:3px; letter-spacing:0; } .ky li b.hot { color:var(--warn); } .ky li b.up { color:var(--up); } .ky li b.dn { color:var(--dn); } .ky li span { display:block; font-size:13px; line-height:1.5; color:var(--muted); } .ky li a { display:block; text-decoration:none !important; color:inherit !important; } @media (hover:hover) { .ky li:has(a):hover { background:var(--hover); } }
@media (max-width:760px) { .stMarkdown ul.ky { grid-template-columns:1fr; margin-bottom:14px !important; } .ky > li { padding:9px 16px !important; border-left:0; border-top:1px solid var(--line2); } .ky > li:first-child { border-top:0; } .ky > li, .ky > li > a { display:grid; grid-template-columns:minmax(84px,max-content) minmax(0,1fr); gap:0 14px; align-items:center; } .ky > li:has(a) { display:block; } .ky li b { font-size:17.5px; max-width:44vw; } .ky li span { font-size:13px; } }
.stMarkdown details.ky-n { margin:4px 0 8px; font-size:12.5px; line-height:1.7; color:var(--muted); } .stMarkdown details.ky-n > summary { list-style:none; cursor:pointer; display:inline-flex; align-items:center; gap:6px; max-width:100%; font-size:12.5px; line-height:1.6; color:var(--muted); padding:2px 0; } .ky-n > summary::-webkit-details-marker { display:none; } .ky-n > summary::before { content:''; flex:none; width:6px; height:6px; border-right:1.5px solid currentColor; border-bottom:1.5px solid currentColor; transform:rotate(-45deg); transition:transform .15s ease; margin:0 3px 0 1px; } .ky-n[open] > summary::before { transform:rotate(45deg); } .ky-n > summary:hover, .ky-n > summary:focus-visible { color:var(--accent); } .stMarkdown .ky-n[open] > :not(summary) { margin:2px 0 6px 16px !important; } .stMarkdown details.ky-n p { font-size:12.5px !important; line-height:1.7 !important; color:var(--muted) !important; }
.stMarkdown ul.ky-ag { list-style:none; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:0; width:100% !important; margin:0 0 16px !important; padding:0 !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); overflow:hidden; } .ky-ag > li { margin:0 0 -1px -1px !important; padding:12px 18px 13px !important; border-left:1px solid var(--line2); border-bottom:1px solid var(--line2); min-width:0; } .ky-ag em { display:block; font-style:normal; font-size:12px; line-height:1.5; color:var(--muted); } .ky-ag b { display:block; font-size:16px; font-weight:600; line-height:1.45; color:var(--strong); font-variant-numeric:tabular-nums; } .ky-ag .up b { color:var(--up); } .ky-ag .dn b { color:var(--dn); } .ky-ag .warn b { color:var(--warn); } .ky-ag span { display:block; font-size:12.5px; line-height:1.5; color:var(--muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
@media (max-width:900px) { .stMarkdown ul.ky-ag { grid-template-columns:1fr 1fr; } } @media (max-width:640px) { .stMarkdown ul.ky-ag { grid-template-columns:1fr; } .ky-ag > li { display:grid; grid-template-columns:76px minmax(0,1fr); gap:0 12px; align-items:baseline; padding:8px 16px !important; } .ky-ag b { font-size:15px; } .ky-ag span { display:none; } }
.st-key-kq_show [data-testid='stElementContainer'] { height:auto !important; flex:none !important; } .st-key-kq_show iframe { display:block; height:452px !important; } @media (max-width:640px) { .st-key-kq_show iframe { height:596px !important; } } .st-key-kq_dl { gap:8px !important; flex-wrap:wrap; }
.kq-h.in { margin:0 0 6px !important; padding:0 !important; border:0 !important; } .kq-h.in > .t, .kq-h.in > .s:empty { display:none !important; } .kq-h.in > .s { margin:0 !important; text-align:left !important; } .kq-h details.ky-n { margin:0; flex:0 1 auto; min-width:0; } .kq-h details.ky-n[open] { flex:1 0 100%; }
/* 想看更多：一行一題的清單 */
.stMarkdown p.ky-mh { margin:6px 0 2px !important; font-size:15px !important; font-weight:600; color:var(--strong) !important; }
[class*='st-key-kq_more_'] { gap:0 !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:12px 20px 6px; margin:4px 0 16px; }
[class*='st-key-kq_more_'] > [data-testid='stLayoutWrapper'] > [data-testid='stExpander'], [class*='st-key-kq_more_'] > [data-testid='stElementContainer'] > [data-testid='stExpander'], [class*='st-key-kq_more_'] > [data-testid='stExpander'] { margin:0 !important; }
[class*='st-key-kq_more_'] > * > .stExpander > details { border:0 !important; border-top:1px solid var(--line2) !important; border-radius:0 !important; background:transparent !important; box-shadow:none !important; } [class*='st-key-kq_more_'] > * > .stExpander > details > summary { padding:11px 2px !important; min-height:0 !important; } [class*='st-key-kq_more_'] > * > .stExpander > details > [data-testid='stExpanderDetails'] { padding:2px 0 16px !important; }
@media (max-width:640px) { [class*='st-key-kq_more_'] { padding:10px 14px 4px; } }
@media (max-width:380px) { .stApp .stExpander[data-testid='stExpander'] [data-testid='stExpanderDetails'] { padding-left:11px !important; padding-right:11px !important; } }
@media (prefers-reduced-motion:reduce) { .ky-n > summary::before { transition:none; } } @media print { .ky-n > :not(summary) { display:block !important; } }
"""
