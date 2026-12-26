"""Rebuild summary.json from out/raw.jsonl with the frozen summarize() and branch() functions (no estimation on SST-2).
  PILOT_DIR=external/pilot python -B followup/g1_rerun/recompute.py"""
import json
from pathlib import Path
import g1_lambda as g

H = Path(__file__).resolve().parent
rows = [json.loads(l) for l in open(H / "out/raw.jsonl")]
s = g.summarize(rows); b, c = g.branch(s)
assert {"branch": b, "conditions": {k: bool(v) for k, v in c.items()}, "summary": s} == json.load(open(H / "out/summary.json"))
print("summary.json reproduced:", b, sum(c.values()), "of", len(c))
