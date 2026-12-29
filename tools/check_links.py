"""Fail if a Colab badge or a relative link points at a file this repo does not have.

External URLs are checked with a short timeout. A connection error is a warning.
An HTTP 404 is a failure. Run from the repo root: python3 tools/check_links.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from http.client import RemoteDisconnected
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BADGE = re.compile(r"https://colab\.research\.google\.com/github/[^/]+/[^/]+/blob/[^/]+/([^\s)\"]+)")
REL = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
IMG = re.compile(r"src=\"([^\"]+)\"")
SKIP_EXT = ("http://", "https://", "mailto:")


def local_ok(path: str) -> bool:
    return (ROOT / path).exists()


def check_external(url: str) -> str | None:
    if any(url.startswith(p) for p in ("https://colab.research.google.com/",)):
        return None
    request = Request(url, method="GET", headers={"User-Agent": "sipp-link-check"})
    try:
        with urlopen(request, timeout=12) as response:
            if response.status >= 400:
                return f"{response.status} {url}"
    except HTTPError as exc:
        if exc.code == 404:
            if "github.io/ECE-SIPP-Python-ML" in url:
                print(f"warn: Pages is not published yet: {url}")
                return None
            return f"404 {url}"
        return None
    except (URLError, TimeoutError, RemoteDisconnected, ConnectionError):
        print(f"warn: could not reach {url}")
    return None


def main() -> int:
    failures = []
    externals = set()
    for path in ROOT.rglob("*"):
        if path.suffix.lower() not in {".md", ".ipynb"}:
            continue
        if any(part in {".git", "data", ".ipynb_checkpoints", "web", "node_modules", ".cache"} for part in path.parts):
            continue
        text = path.read_text(errors="ignore")
        for match in BADGE.findall(text):
            target = match.split("#")[0]
            if not local_ok(target):
                failures.append(f"{path.relative_to(ROOT)} badge missing file {target}")
        # Relative links are most meaningful in markdown. Notebooks store JSON.
        if path.suffix.lower() != ".md":
            continue
        for raw in REL.findall(text) + IMG.findall(text):
            link = raw.strip().split()[0]
            if link.startswith(SKIP_EXT):
                if link.startswith("http"):
                    externals.add(link)
                continue
            if link.startswith("#") or link.startswith("mailto:"):
                continue
            target = (path.parent / link.split("#")[0]).resolve()
            if not target.exists():
                failures.append(f"{path.relative_to(ROOT)} -> {link}")
    for url in sorted(externals):
        problem = check_external(url)
        if problem:
            failures.append(problem)
    if failures:
        print("Broken links:")
        for item in failures:
            print(" -", item)
        return 1
    print(f"Links ok. Checked external URLs: {len(externals)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
