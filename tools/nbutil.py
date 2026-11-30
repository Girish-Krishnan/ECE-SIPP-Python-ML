"""Small helper that turns a list of cells into a notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def write_notebook(path: Path, cells: list[tuple[str, str]]) -> None:
    notebook = new_notebook()
    built = []
    for kind, source in cells:
        source = source.strip("\n") + "\n"
        if kind == "md":
            built.append(new_markdown_cell(source))
        elif kind == "code":
            built.append(new_code_cell(source))
        else:
            raise ValueError(kind)
    notebook.cells = built
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, path)
    print("wrote", path)
