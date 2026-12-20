"""Check that every library in the project actually runs on this machine's CPU.

Some ML wheels are compiled for newer CPU instruction sets (for example AVX2). On an
older CPU they fail with "Illegal instruction" the first time real work is done, not at
import time. Each check below therefore runs a tiny real computation in a separate
process, so one crash cannot hide the results of the others.

Usage:
    uv run python scripts/check_env.py
"""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

CHECKS: dict[str, str] = {
    "numpy": """
import numpy as np
a = np.random.default_rng(0).random((300, 300))
assert np.isfinite((a @ a).sum())
print(np.__version__)
""",
    "pandas": """
import pandas as pd
df = pd.DataFrame({"x": range(1000)})
assert df["x"].sum() == 499500
print(pd.__version__)
""",
    "scikit-learn": """
import numpy as np, sklearn
from sklearn.ensemble import RandomForestRegressor
X = np.random.default_rng(0).random((200, 5)); y = X.sum(axis=1)
RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y).predict(X)
print(sklearn.__version__)
""",
    "xgboost": """
import numpy as np, xgboost as xgb
X = np.random.default_rng(0).random((200, 5)); y = X.sum(axis=1)
xgb.XGBRegressor(n_estimators=20, tree_method="hist").fit(X, y).predict(X)
print(xgb.__version__)
""",
    "lightgbm": """
import numpy as np, lightgbm as lgb
X = np.random.default_rng(0).random((200, 5)); y = X.sum(axis=1)
lgb.LGBMRegressor(n_estimators=20, verbose=-1).fit(X, y).predict(X)
print(lgb.__version__)
""",
    "torch": """
import torch
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(10, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
loss = model(torch.randn(64, 10)).pow(2).mean()
loss.backward()
print(torch.__version__)
""",
    "onnxruntime": """
import numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto, helper
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 3])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 3])
graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", [x], [y])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
out = sess.run(None, {"x": np.array([[-1.0, 0.0, 2.0]], dtype=np.float32)})[0]
assert out.tolist() == [[0.0, 0.0, 2.0]]
print(ort.__version__)
""",
    "xgboost->onnx": """
import numpy as np, onnxmltools, onnxruntime as ort, xgboost as xgb
from onnxmltools.convert.common.data_types import FloatTensorType
X = np.random.default_rng(0).random((200, 5)).astype(np.float32); y = X.sum(axis=1)
model = xgb.XGBRegressor(n_estimators=20, max_depth=3).fit(X, y)
onx = onnxmltools.convert_xgboost(model, initial_types=[("input", FloatTensorType([None, 5]))])
sess = ort.InferenceSession(onx.SerializeToString(), providers=["CPUExecutionProvider"])
pred = sess.run(None, {"input": X})[0].ravel()
assert np.allclose(pred, model.predict(X), atol=1e-4)
print("conversion matches")
""",
    "fastapi": """
import fastapi, uvicorn
from fastapi.testclient import TestClient
app = fastapi.FastAPI()
@app.get("/ping")
def ping():
    return {"ok": True}
assert TestClient(app).get("/ping").json() == {"ok": True}
print(fastapi.__version__)
""",
}


def cpu_flags() -> str:
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return "unknown (no /proc/cpuinfo)"
    flags = next(
        (line.split(":", 1)[1].split() for line in text.splitlines() if line.startswith("flags")),
        [],
    )
    return " ".join(f for f in ("sse4_2", "avx", "avx2", "avx512f") if f in flags) or "none"


def main() -> int:
    print(f"Python  {platform.python_version()}  ({sys.executable})")
    print(f"CPU     {platform.processor() or platform.machine()}  |  SIMD flags: {cpu_flags()}\n")

    failures = 0
    for name, code in CHECKS.items():
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
        )
        if result.returncode == 0:
            print(f"  OK    {name:15s} {result.stdout.strip().splitlines()[-1]}")
        else:
            failures += 1
            # Negative return code = killed by a signal; SIGILL (-4) means "Illegal instruction".
            reason = "illegal CPU instruction" if result.returncode == -4 else "error"
            detail = (result.stderr.strip().splitlines() or ["(no output)"])[-1]
            print(f"  FAIL  {name:15s} {reason}: {detail}")

    print()
    if failures:
        print(
            f"{failures} check(s) failed. Paste this output so the affected package can be pinned."
        )
        return 1
    print("All checks passed: this machine can run the whole project.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
