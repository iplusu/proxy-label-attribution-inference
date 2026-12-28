"""Repeat the registered analysis from the frozen labels in a temporary copy and compare it with out/summary.json."""
import json, math, shutil, subprocess, sys, tempfile
from pathlib import Path

R = Path(__file__).resolve().parent


def same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-4)
    return a == b


with tempfile.TemporaryDirectory() as t:
    w = Path(t) / "w"
    shutil.copytree(R, w, ignore=shutil.ignore_patterns("out"))
    subprocess.run([sys.executable, "-B", str(w / "g2_guideline.py"), "--run"], check=True)
    x, y = ((d / "out/summary.json").read_bytes() for d in (w, R))
print("byte-identical" if x == y else "equal within tolerance" if same(json.loads(x), json.loads(y)) else sys.exit("MISMATCH"))
