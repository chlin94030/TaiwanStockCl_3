"""GitHub Releases as the data/results store (no git-history bloat), + workflow dispatch."""
from __future__ import annotations

import io
import os
import tarfile
from pathlib import Path

import requests

from .store import GROUPS

DATA_TAG = "kosto-data"
RESEARCH_TAG = "kosto-research"
SEALS_TAG = "kosto-seals"                                                  # v3.53.0 每天一個封存收件檔；和研究結果分開放，只准新增
API = "https://api.github.com"


def _headers(token: str | None, raw=False) -> dict:
    h = {"Accept": "application/octet-stream" if raw else "application/vnd.github+json",
         "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def fetch_asset(repo: str, tag: str, name: str, token: str | None = None, timeout: int = 120) -> bytes:
    """Download a release asset. Public repos work without a token; private repos need one."""
    if token:
        r = requests.get(f"{API}/repos/{repo}/releases/tags/{tag}", headers=_headers(token), timeout=30)
        r.raise_for_status()
        asset = next((a for a in r.json().get("assets", []) if a["name"] == name), None)
        if asset is None:
            raise FileNotFoundError(f"{tag}/{name} 不存在")
        r = requests.get(asset["url"], headers=_headers(token, raw=True), timeout=timeout)
        r.raise_for_status()
        return r.content
    r = requests.get(f"https://github.com/{repo}/releases/download/{tag}/{name}", timeout=timeout)
    if r.status_code == 404:
        raise FileNotFoundError(f"{tag}/{name} 不存在（私人 repo 需要 GITHUB_TOKEN）")
    r.raise_for_status()
    return r.content


def release_info(repo: str, tag: str, token: str | None = None) -> dict:
    r = requests.get(f"{API}/repos/{repo}/releases/tags/{tag}", headers=_headers(token), timeout=30)
    if r.status_code != 200:
        return {}
    j = r.json()
    return {"published_at": j.get("published_at"),
            "assets": {a["name"]: {"size": a["size"], "updated_at": a["updated_at"]} for a in j.get("assets", [])}}


def asset_mark(repo: str, tag: str, name: str, token: str | None = None) -> str:
    """v3.56.0 這個檔現在是哪一份：公開 repo 用下載網址的轉址（每次上傳都會換一個編號），不用 GitHub API。
    API 沒帶權杖時每個 IP 一小時只有 60 次，Streamlit 雲端很多 App 共用同一個 IP，常常查不到，App 就一直顯示昨天的資料。
    私人 repo 或轉址看不懂時才查 API；都不行回空字串。"""
    from urllib.parse import urlsplit
    u = f"https://github.com/{repo}/releases/download/{tag}/{name}"
    try:
        for _ in range(4):                                                 # repo 改過名字會先轉到新名字
            r = requests.head(u, allow_redirects=False, timeout=15)
            if r.status_code not in (301, 302, 303, 307, 308):
                break
            u = r.headers.get("Location", "")
            s = urlsplit(u)
            if s.netloc and s.netloc != "github.com":
                return s.path.rsplit("/", 1)[-1]
    except requests.RequestException:
        pass
    try:
        return str((release_info(repo, tag, token).get("assets", {}).get(name) or {}).get("updated_at") or "")
    except requests.RequestException:
        return ""


def upload_asset(repo: str, tag: str, path: str, token: str) -> None:
    """Upload (replace) a release asset with plain HTTPS — no gh CLI needed (local fallback runs).
    v3.55.0：先用暫名整個傳完，才刪舊的、改名。以前先刪再傳，傳到一半斷線就兩份都沒有；現在最壞是舊的還在。"""
    r = requests.get(f"{API}/repos/{repo}/releases/tags/{tag}", headers=_headers(token), timeout=30)
    if r.status_code == 404:
        r = requests.post(f"{API}/repos/{repo}/releases", headers=_headers(token), timeout=30,
                          json={"tag_name": tag, "name": tag, "body": "Kosto Lab store", "make_latest": "false"})
    r.raise_for_status()
    rel = r.json()
    name = Path(path).name
    part = f"{name}.part"
    old = {a["name"]: a["url"] for a in rel.get("assets", [])}
    if part in old:                                                        # 上一次沒做完的暫存檔
        requests.delete(old[part], headers=_headers(token), timeout=30)
    up = rel["upload_url"].split("{")[0]
    with open(path, "rb") as f:
        h = _headers(token)
        h["Content-Type"] = "application/octet-stream"
        q = requests.post(up, headers=h, params={"name": part}, data=f, timeout=600)
    q.raise_for_status()
    if q.json().get("size") not in (None, Path(path).stat().st_size):
        requests.delete(q.json()["url"], headers=_headers(token), timeout=30)
        raise OSError(f"{name} 上傳不完整，保留原來那一份")
    if name in old:
        requests.delete(old[name], headers=_headers(token), timeout=30).raise_for_status()
    requests.patch(q.json()["url"], headers=_headers(token), json={"name": name}, timeout=30).raise_for_status()


def list_assets(repo: str, tag: str, token: str | None = None) -> list[dict]:
    """這個 Release 的全部檔案（名稱、大小、GitHub 記的 created_at、digest）；沒有這個 Release 回空的。"""
    r = requests.get(f"{API}/repos/{repo}/releases/tags/{tag}", headers=_headers(token), timeout=30)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    out, p = [], 1
    while p < 12:
        q = requests.get(f"{API}/repos/{repo}/releases/{r.json()['id']}/assets", headers=_headers(token), params={"per_page": 100, "page": p}, timeout=30)
        q.raise_for_status()
        out += q.json()
        if len(q.json()) < 100:
            break
        p += 1
    return out


def upload_once(repo: str, tag: str, name: str, data: bytes, token: str) -> str:
    """只在還沒有同名檔時上傳。回傳 "ok"（我放進去了）或 "exists"（已經有了；不刪、不覆蓋）。"""
    r = requests.get(f"{API}/repos/{repo}/releases/tags/{tag}", headers=_headers(token), timeout=30)
    if r.status_code == 404:
        r = requests.post(f"{API}/repos/{repo}/releases", headers=_headers(token), timeout=30,
                          json={"tag_name": tag, "name": tag, "body": "KOSTO 每日封存收件檔：只新增、不覆蓋；時間以 GitHub 記的 created_at 為準", "make_latest": "false"})
    r.raise_for_status()
    h = _headers(token)
    h["Content-Type"] = "application/json"
    q = requests.post(r.json()["upload_url"].split("{")[0], headers=h, params={"name": name}, data=data, timeout=60)
    if q.status_code == 422:                                               # already_exists：另一個執行先放進去了
        return "exists"
    q.raise_for_status()
    return "ok"


def dispatch(repo: str, workflow_file: str, token: str, ref: str = "main", inputs: dict | None = None) -> None:
    r = requests.post(f"{API}/repos/{repo}/actions/workflows/{workflow_file}/dispatches",
                      headers=_headers(token), json={"ref": ref, "inputs": inputs or {}}, timeout=30)
    if r.status_code not in (200, 204):
        raise RuntimeError(f"啟動失敗 HTTP {r.status_code}: {r.text[:200]}")


def latest_runs(repo: str, token: str | None, n: int = 5, workflow: str | None = "pipeline.yml") -> list:
    """最近 n 次執行（新到舊）。v3.28：只看每日流程（pipeline.yml）——以前抓全部工作流程，盤前日報、美股、檢查用的執行會把真正的更新擠掉。"""
    r = None
    if workflow:
        r = requests.get(f"{API}/repos/{repo}/actions/workflows/{workflow}/runs", headers=_headers(token), params={"per_page": n}, timeout=30)
    if r is None or r.status_code != 200:
        r = requests.get(f"{API}/repos/{repo}/actions/runs", headers=_headers(token), params={"per_page": n}, timeout=30)
    if r.status_code != 200:
        return []
    return [{"name": x["name"], "status": x["status"], "conclusion": x["conclusion"], "created": x["created_at"],
             "updated": x.get("updated_at"), "event": x.get("event"), "url": x["html_url"]}
            for x in r.json().get("workflow_runs", [])]


# ------------------------------------------------------------------ group packs (used by Actions)
def pack(data_dir: str, group: str, out: str) -> str:
    data = Path(data_dir)
    with tarfile.open(out, "w:gz") as t:
        for ds in [*GROUPS[group], *(["_first"] if group == "misc" else [])]:      # v3.49.7 首次版本紀錄（kosto.firstseen）跟著 misc 一起保存
            d = data / "raw" / ds
            if d.is_dir():
                t.add(d, arcname=f"raw/{ds}")
        st = data / f"state_{group}.json"
        if st.is_file():
            t.add(st, arcname=st.name)
        for extra in ("SYNTHETIC_DEMO_DATA",):
            if (data / extra).is_file():
                t.add(data / extra, arcname=extra)
    return out


def unpack(data_dir: str, archive: str) -> None:
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as t:
        members = [m for m in t.getmembers() if not (m.name.startswith("/") or ".." in Path(m.name).parts)]
        t.extractall(data_dir, members=members)


def token_from_env() -> str | None:
    return os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")


def bytes_io(b: bytes) -> io.BytesIO:
    return io.BytesIO(b)
