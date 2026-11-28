"""Build the static, in-browser version of HomeWise AI (Streamlit running on Pyodide via stlite).

    python browser_demo/build.py            # writes browser_demo/dist/  (index.html, app.zip, README.md, app/static/)

Run it with the pinned requirements (it needs XGBoost 3.x to read the committed model). The output is a plain static
site; it is published as a free *static* Hugging Face Space.

What it contains, and why:
* The production model, with its XGBoost member converted to ``src.xgb_numpy.NumpyXGBRegressor``: the browser's
  XGBoost (2.1.4) cannot read the committed XGBoost 3.x model. ``verified_models.json`` records the largest
  difference between the converted model's prices in the browser and the original model's prices with the pinned
  libraries, over all 2,919 Kaggle homes (``verify_models.py``); the build stops unless it is below ``TOLERANCE_USD``.
  The candidate models in ``models/candidates`` are not used by the app at run time and are not shipped.
* No Kaggle CSVs: Kaggle's rules do not allow redistributing them. The app downloads them in the browser from a
  public copy whose MD5 must match the competition files (``src/data_loader.py``, ``BROWSER_MIRROR_URLS``).
* Three.js from ``static/`` copied to ``app/static/`` so the 3D scenes load it from the same site.
* ``HOMEWISE_BROWSER_DEMO=1`` turns on the browser-demo behaviour: banner, no SHAP pages or SHAP sections (SHAP cannot
  run in the browser and nothing is approximated), no AI Experiment Lab (training).
"""
from __future__ import annotations

import io
import json
import pickle
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = HERE / "dist"
TOLERANCE_USD = 0.01  # largest accepted price difference, in dollars

# Pyodide's own builds (scikit-learn 1.8.0, NumPy 2.4, pandas 3.0, pyarrow for pandas' string columns in the pickle)
# plus pure-Python wheels from PyPI.
REQUIREMENTS = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyyaml", "joblib", "pyarrow", "pyodide-http",
                "plotly==7.1.0", "seaborn==0.13.2"]
ENV = {"HOMEWISE_BROWSER_DEMO": "1"}
SKIP_PREFIXES = ("tests/", "notebooks/", "scripts/", "docs/", ".github/", "browser_demo/", "data/raw/", "models/",
                 "static/")
SKIP_FILES = {"Dockerfile", ".dockerignore", ".gitignore", ".python-version", "requirements.txt", "requirements-dev.txt"}
MODEL = "models/homewise_model.joblib"

SPACE_README = """---
title: HomeWise AI
emoji: 🏠
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Explainable house-price valuation running in your browser
---

Browser-only demo of [HomeWise AI](https://github.com/aarushagrawal267-maker/homewise-ai): the Streamlit app runs on
Pyodide (WebAssembly) via stlite. Built with `browser_demo/build.py`. Research and educational prototype trained on
historical sales from Ames, Iowa (2006–2010); not an appraisal.
"""


def converted_model_bytes() -> bytes:
    """The committed model, pickled with every XGBRegressor replaced by its NumPy equivalent."""
    sys.path.insert(0, str(ROOT))
    import joblib
    from xgboost import XGBModel

    from src.xgb_numpy import NumpyXGBRegressor, restore

    class Pickler(pickle.Pickler):
        def reducer_override(self, obj):
            if isinstance(obj, XGBModel):
                try:
                    conv = NumpyXGBRegressor.from_xgboost(obj)
                except Exception:  # unfitted template inside an ensemble: never used for prediction
                    conv = NumpyXGBRegressor()
                return restore, (dict(conv.__dict__),)
            return NotImplemented

    buf = io.BytesIO()
    Pickler(buf, protocol=5).dump(joblib.load(ROOT / MODEL))
    return buf.getvalue()


def main() -> None:
    verified = json.loads((HERE / "verified_models.json").read_text())
    diff = verified["max_abs_diff_usd"]["homewise_model"]
    if diff is None or diff >= TOLERANCE_USD:
        raise SystemExit(f"The converted model is not verified (max difference {diff}); not building.")
    # Files git tracks, plus new files it does not ignore (so a build before committing ships the same files).
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
                             check=True, capture_output=True, text=True).stdout.split()

    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True)
    with zipfile.ZipFile(DIST / "app.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in tracked:
            if rel.startswith(SKIP_PREFIXES) or rel in SKIP_FILES or rel.endswith(".md"):
                continue
            zf.write(ROOT / rel, rel)
        zf.writestr(MODEL, converted_model_bytes())
        zf.writestr("models/browser_verified.json", json.dumps(verified, indent=2))
        zf.writestr("data/raw/.gitkeep", "")

    html = (HERE / "index.html").read_text()
    html = html.replace("__REQUIREMENTS__", json.dumps(REQUIREMENTS)).replace("__ENV__", json.dumps(ENV))
    (DIST / "index.html").write_text(html)
    (DIST / "README.md").write_text(SPACE_README)
    shutil.copytree(ROOT / "static", DIST / "app" / "static")
    print(f"Built {DIST} (converted production model; max verified price difference ${diff:.2g})")


if __name__ == "__main__":
    main()
