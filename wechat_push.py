#!/usr/bin/env python3
"""Push the generated WeChat article HTML to the Official Account draft box.

Requirements:
  - A `.env` file in this directory containing:
        WX_APPID=...
        WX_APPSECRET=...
  - The current egress IP must be added to:
        微信公众号后台 -> 设置与开发 -> 基本配置 -> IP白名单

What it does:
  1. Obtains an access_token.
  2. Extracts base64 `data:image/...` images from the HTML, uploads each unique
     image via `cgi-bin/media/uploadimg`, and replaces its `src` with the
     returned WeChat CDN URL. Uploaded URLs are cached in `.wechat_cache.json`
     so repeat runs do not re-upload the same formula images.
  3. Uploads the cover image as a permanent material (`material/add_material`)
     to obtain `thumb_media_id`.
  4. Calls `cgi-bin/draft/add` to create a draft (it does NOT publish).

Usage:
    python wechat_push.py
    python wechat_push.py --html doc/grpo_math_wechat.html --title "GRPO 数学推导（详细版）"
    python wechat_push.py --dry-run      # resolve images/token check, no draft creation

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import re
import string
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = "https://api.weixin.qq.com"
BASE_DIR = Path(__file__).resolve().parent
DATA_URI_RE = re.compile(r'src=(["\'])(data:image/(?:png|jpeg|jpg|gif);base64,[^"\']+)\1')
MIME_TO_EXT = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "gif": "gif"}


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def http_json(url: str, payload: dict | None = None, timeout: int = 30) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data is not None else "GET"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8"))


def post_multipart(
    url: str, field: str, filename: str, content: bytes, content_type: str, timeout: int = 60
) -> dict:
    boundary = "----WeChatBoundary" + "".join(
        random.choices(string.ascii_letters + string.digits, k=20)
    )
    chunks = [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode(),
        f"Content-Type: {content_type}\r\n\r\n".encode(),
        content,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    body = b"".join(chunks)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8"))


def get_access_token(env: dict[str, str]) -> str:
    appid = env.get("WX_APPID", "")
    secret = env.get("WX_APPSECRET", "")
    if not appid or not secret:
        raise RuntimeError("missing WX_APPID / WX_APPSECRET in .env")
    url = API + "/cgi-bin/token?" + urllib.parse.urlencode(
        {"grant_type": "client_credential", "appid": appid, "secret": secret}
    )
    data = http_json(url, timeout=20)
    if "access_token" in data:
        return data["access_token"]
    if data.get("errcode") == 40164:
        print(
            "ERROR: current IP is not in the WeChat IP whitelist.\n"
            f"  {data.get('errmsg')}\n"
            "  Add the IP above in 公众号后台 -> 设置与开发 -> 基本配置 -> IP白名单",
            file=sys.stderr,
        )
    raise RuntimeError(f"failed to get access_token: {json.dumps(data, ensure_ascii=True)}")


def upload_inline_image(token: str, data_uri: str) -> str:
    mime = data_uri.split(";", 1)[0].split("/", 1)[1]
    ext = MIME_TO_EXT.get(mime, "png")
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    last: object = None
    for attempt in range(5):
        try:
            url = API + "/cgi-bin/media/uploadimg?" + urllib.parse.urlencode(
                {"access_token": token}
            )
            data = post_multipart(url, "media", f"formula.{ext}", raw, f"image/{mime}", timeout=45)
            if "url" in data:
                return data["url"]
            last = data
            if data.get("errcode") in (-1, 45009, 45011):
                time.sleep(1.5 * (attempt + 1))
                continue
            break
        except Exception as exc:  # noqa: BLE001
            last = repr(exc)
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"image upload failed: {json.dumps(last, ensure_ascii=True) if isinstance(last, dict) else last}")


def upload_cover(token: str, cover_path: Path) -> str:
    if not cover_path.exists():
        raise RuntimeError(f"cover image not found: {cover_path}")
    url = API + "/cgi-bin/material/add_material?" + urllib.parse.urlencode(
        {"access_token": token, "type": "image"}
    )
    content_type = "image/png" if cover_path.suffix.lower() == ".png" else "image/jpeg"
    data = post_multipart(url, "media", cover_path.name, cover_path.read_bytes(), content_type)
    if "media_id" not in data:
        raise RuntimeError(f"cover upload failed: {json.dumps(data, ensure_ascii=True)}")
    return data["media_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Push WeChat-formatted HTML to Official Account draft box")
    parser.add_argument("--html", default=str(BASE_DIR / "doc/grpo_math_wechat.html"))
    parser.add_argument("--env", default=str(BASE_DIR / ".env"))
    parser.add_argument("--cache", default=str(BASE_DIR / ".wechat_cache.json"))
    parser.add_argument("--cover", default=str(BASE_DIR / "doc/grpo_math_wechat_cover.png"))
    parser.add_argument("--title", default="GRPO 数学推导（详细版）")
    parser.add_argument("--author", default="Foolegend")
    parser.add_argument(
        "--digest",
        default="从 KL 正则化 RL 目标出发，推导策略梯度、组内相对优势、GRPO/PPO 代理目标与 KL 惩罚的估计方式。",
    )
    parser.add_argument(
        "--source-url",
        default="https://github.com/Foolegend/FoolModel/blob/release-foolmode-v1/doc/grpo_math.md",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="do not upload/create draft; just validate")
    args = parser.parse_args()

    html_path = Path(args.html)
    env = load_env(Path(args.env))
    cache_path = Path(args.cache)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    html = html_path.read_text(encoding="utf-8")
    m = re.search(r"<body[^>]*>(.*)</body>", html, re.S | re.I)
    content = m.group(1).strip() if m else html

    srcs = []
    seen = set()
    for _, src in DATA_URI_RE.findall(content):
        if src not in seen:
            seen.add(src)
            srcs.append(src)
    print(f"html: {html_path}")
    print(f"unique inline images: {len(srcs)}")

    token = get_access_token(env)

    def cache_key(src: str) -> str:
        return hashlib.sha256(src.encode("utf-8")).hexdigest()

    url_map: dict[str, str] = {}
    todo: list[str] = []
    for src in srcs:
        key = cache_key(src)
        if key in cache:
            url_map[src] = cache[key]
        else:
            todo.append(src)

    print(f"cached: {len(srcs) - len(todo)}  to upload: {len(todo)}")
    if args.dry_run:
        print("dry-run: no uploads and no draft creation")
        return

    lock = threading.Lock()
    errors: list[str] = []
    if todo:
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(upload_inline_image, token, src): src for src in todo}
            for fut in as_completed(futs):
                src = futs[fut]
                try:
                    url = fut.result()
                    with lock:
                        cache[cache_key(src)] = url
                        url_map[src] = url
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{exc} [{src[:60]}]")
                done += 1
                if done % 25 == 0 or done == len(todo):
                    cache_path.write_text(json.dumps(cache), encoding="utf-8")
                    print(f"  uploaded {done}/{len(todo)} errors={len(errors)}")
        if errors:
            raise RuntimeError("some images failed:\n" + "\n".join(errors[:5]))

    def repl(match: re.Match) -> str:
        quote, src = match.group(1), match.group(2)
        url = url_map.get(src)
        if not url:
            raise RuntimeError("missing uploaded url for image")
        return f"src={quote}{url}{quote}"

    content = DATA_URI_RE.sub(repl, content)
    if "data:image/" in content:
        raise RuntimeError("some data:image images were not replaced")

    thumb_media_id = upload_cover(token, Path(args.cover))
    print("cover uploaded, thumb_media_id ok")

    payload = {
        "articles": [
            {
                "title": args.title,
                "author": args.author,
                "digest": args.digest,
                "content": content,
                "content_source_url": args.source_url,
                "thumb_media_id": thumb_media_id,
                "need_open_comment": 0,
                "only_fans_can_comment": 0,
            }
        ]
    }
    url = API + "/cgi-bin/draft/add?" + urllib.parse.urlencode({"access_token": token})
    data = http_json(url, payload, timeout=90)
    if "media_id" not in data:
        raise RuntimeError(f"draft/add failed: {json.dumps(data, ensure_ascii=True)}")
    print(f"draft created: media_id={data['media_id']}")
    print("Done. Go to 公众号后台 -> 草稿箱 to preview/publish.")


if __name__ == "__main__":
    main()
