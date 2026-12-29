// Execute each course notebook inside Pyodide on Node.
// This catches browser breakage. It is not a style check.
import { loadPyodide } from "pyodide";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";

const root = new URL("..", import.meta.url).pathname;

function notebooks(dir, found = []) {
  for (const name of readdirSync(dir)) {
    if (name === "web" || name === "node_modules" || name === ".git") continue;
    const path = join(dir, name);
    if (statSync(path).isDirectory()) notebooks(path, found);
    else if (name.endsWith(".ipynb")) found.push(path);
  }
  return found;
}

function clean(source) {
  return source
    .split("\n")
    .filter((line) => !line.trim().startsWith("%") && !line.trim().startsWith("!"))
    .join("\n");
}

const pyodide = await loadPyodide();
await pyodide.loadPackage([
  "numpy", "pandas", "matplotlib", "scipy", "scikit-learn",
  "opencv-python", "pillow", "nltk", "statsmodels", "micropip", "ipython",
]);
const micropip = pyodide.pyimport("micropip");
await micropip.install(["seaborn", "ipywidgets", "gymnasium", "imageio"]);

pyodide.FS.mkdir("/repo");
pyodide.FS.mount(pyodide.FS.filesystems.NODEFS, { root }, "/repo");
await pyodide.runPythonAsync(`
import os, sys, types
sys.platform = "emscripten"
if "/repo" not in sys.path:
    sys.path.insert(0, "/repo")
os.chdir("/repo")
import matplotlib
matplotlib.use("Agg")
import micropip
piplite = types.ModuleType("piplite")
async def _install(packages):
    await micropip.install(packages)
piplite.install = _install
sys.modules["piplite"] = piplite
`);

const only = process.argv.slice(2);
const files = notebooks(root).filter((path) => only.length === 0 || only.some((bit) => path.includes(bit)));
let failed = 0;
for (const file of files) {
  const nb = JSON.parse(readFileSync(file, "utf8"));
  const rel = relative(root, file);
  process.stdout.write(`run ${rel}\n`);
  try {
    await pyodide.runPythonAsync(`
import os
os.chdir("/repo")
`);
    for (const cell of nb.cells) {
      if (cell.cell_type !== "code") continue;
      const source = clean(Array.isArray(cell.source) ? cell.source.join("") : cell.source);
      if (!source.trim()) continue;
      await pyodide.runPythonAsync(source);
    }
    process.stdout.write(`ok ${rel}\n`);
  } catch (err) {
    failed += 1;
    process.stdout.write(`FAIL ${rel}\n${err}\n`);
  }
}
if (failed) process.exit(1);
