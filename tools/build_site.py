"""Build the static course site and the JupyterLite notebook lab.

Run from the repo root:
    python3 tools/build_site.py
Set SITE_BASE=/ECE-SIPP-Python-ML/ for the GitHub Pages build.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
CONTENTS = WEB / "lite-contents"
LITE_OUT = WEB / "lite-dist"
PUBLIC_MEDIA = WEB / "public" / "media"

SKIP_DIRS = {".git", "web", "node_modules", "__pycache__", ".ipynb_checkpoints", "dist", ".jupyterlite.doit.db"}

PYODIDE_VERSION = "314.0.8"
PYODIDE_TARBALL = f"pyodide-{PYODIDE_VERSION}.tar.bz2"
PYODIDE_URL = f"https://github.com/pyodide/pyodide/releases/download/{PYODIDE_VERSION}/{PYODIDE_TARBALL}"


def rewrite_notebook_images(src: Path, dest: Path) -> None:
    """Point notebook markdown images at the Lite files folder.

    The notebook app URL is /lite/notebooks/, so a relative assets/ path
    would otherwise 404.
    """
    import json
    import re

    nb = json.loads(src.read_text())
    folder = src.parent.name
    pattern = re.compile(r"!\[([^\]]*)\]\((?!https?://)([^)]+)\)")

    def repl(match):
        target = match.group(2)
        if target.startswith("../"):
            resolved = (Path(folder) / target).as_posix()
            # collapse ..
            parts = []
            for bit in resolved.split("/"):
                if bit == "..":
                    if parts:
                        parts.pop()
                elif bit not in ("", "."):
                    parts.append(bit)
            resolved = "/".join(parts)
        else:
            resolved = f"{folder}/{target}"
        return f"![{match.group(1)}](../files/{resolved})"

    for cell in nb["cells"]:
        if cell.get("cell_type") != "markdown":
            continue
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        updated = pattern.sub(repl, source)
        cell["source"] = updated.splitlines(keepends=True)
    dest.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


def copy_contents() -> None:
    if CONTENTS.exists():
        shutil.rmtree(CONTENTS)
    CONTENTS.mkdir(parents=True)
    for path in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_dir():
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        rel = path.relative_to(ROOT)
        dest = CONTENTS / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)


def copy_media() -> None:
    if PUBLIC_MEDIA.exists():
        shutil.rmtree(PUBLIC_MEDIA)
    for folder in [
        "0_Introduction", "1_Foundations", "2_Supervised_ML", "3_Unsupervised_ML",
        "4_Deep_Learning", "5_NLP", "6_OpenCV", "7_Time_Series",
        "8_Reinforcement_Learning", "9_Robotics", "10_Applications", "Projects",
    ]:
        src = ROOT / folder
        dest = PUBLIC_MEDIA / folder
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def pyodide_archive() -> Path:
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    dest = cache / PYODIDE_TARBALL
    if not dest.exists():
        import urllib.request
        print("downloading", PYODIDE_URL)
        urllib.request.urlretrieve(PYODIDE_URL, dest)
    return dest


def build_lite() -> None:
    if LITE_OUT.exists():
        shutil.rmtree(LITE_OUT)
    jupyter = shutil.which("jupyter") or str(Path.home() / ".local/bin/jupyter")
    env = os.environ.copy()
    user_jupyter = Path.home() / ".local/share/jupyter"
    env["JUPYTER_PATH"] = os.pathsep.join(
        [str(user_jupyter), env.get("JUPYTER_PATH", "")]
    ).rstrip(os.pathsep)
    env["JUPYTERLITE_PYODIDE_URL"] = str(pyodide_archive())
    # JupyterLite already reads sys.prefix. Passing that same folder again
    # makes the build abort on a duplicated extension task.
    default_extensions = (Path(sys.prefix) / "share/jupyter/labextensions").resolve()
    extension_paths = []
    user_extensions = (Path.home() / ".local/share/jupyter/labextensions").resolve()
    if user_extensions.exists() and user_extensions != default_extensions:
        extension_paths.append(str(user_extensions))
    command = [
        jupyter, "lite", "build",
        "--contents", str(CONTENTS),
        "--output-dir", str(LITE_OUT),
        "--lite-dir", str(WEB / "lite-config"),
    ]
    for path in extension_paths:
        command.append(f"--FederatedExtensionAddon.extra_labextensions_path={path}")
    subprocess.check_call(command, cwd=ROOT, env=env)
    # Keep the kernel on the bundled Pyodide, even if a later settings merge drops the URL.
    config_path = LITE_OUT / "jupyter-lite.json"
    config = __import__("json").loads(config_path.read_text())
    settings = config["jupyter-config-data"].setdefault("litePluginSettings", {})
    kernel = settings.setdefault("@jupyterlite/pyodide-kernel-extension:kernel", {})
    kernel["pyodideUrl"] = "./static/pyodide/pyodide.mjs"
    config_path.write_text(__import__("json").dumps(config, indent=2) + "\n")


def build_astro() -> None:
    npm = shutil.which("npm")
    if not (WEB / "node_modules").exists():
        subprocess.check_call([npm, "install"], cwd=WEB)
    env = os.environ.copy()
    subprocess.check_call([npm, "run", "build"], cwd=WEB, env=env)
    dest = WEB / "dist" / "lite"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(LITE_OUT, dest)


def main() -> int:
    copy_contents()
    copy_media()
    build_lite()
    build_astro()
    print("site:", WEB / "dist")
    return 0


if __name__ == "__main__":
    sys.exit(main())
