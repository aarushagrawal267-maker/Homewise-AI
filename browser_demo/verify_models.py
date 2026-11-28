"""Predict sale prices with models/homewise_model.joblib (and each ensemble member, on the log scale) for all 2,919
Kaggle homes (train + test).

Run it with the pinned desktop libraries on the committed model, and inside the browser runtime
(browser_demo/verify.html) on the converted model that build.py ships, then compare the two JSON files. The largest
price difference goes into browser_demo/verified_models.json.

    python browser_demo/verify_models.py <project root> <out.json>
"""
import json
import os
import sys
import warnings

root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
os.chdir(root)
warnings.simplefilter("ignore")

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

X = pd.concat([pd.read_csv("data/raw/train.csv").drop(columns=["SalePrice"]), pd.read_csv("data/raw/test.csv")],
              ignore_index=True)
bundle = joblib.load("models/homewise_model.joblib")
model = bundle["model"]
res = {"sklearn": sklearn.__version__, "n": len(X), "pred": {"homewise_model": [float(v) for v in model.predict(X)]}}
ens = model.regressor_
for (name, _), member in zip(ens.estimators, ens.estimators_):
    res["pred"][f"member_{name}_log"] = [float(v) for v in member.predict(X)]
with open(out, "w") as fh:
    json.dump(res, fh)
