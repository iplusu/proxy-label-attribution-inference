"""Assemble the original pilot layout: external/pilot (sealed inputs) + followup/pilot_overlay, copied to a new directory.
  python -B followup/make_workdir.py /tmp/pilot_work      (run fetch_sst2.py first)"""
import pathlib, shutil, sys
R = pathlib.Path(__file__).resolve().parent.parent; w = pathlib.Path(sys.argv[1])
assert not w.exists(), "target exists"
assert (R / "external/pilot/data/sst2_items.csv").exists(), "run fetch_sst2.py first"
shutil.copytree(R / "external/pilot", w); shutil.copytree(R / "followup/pilot_overlay", w, dirs_exist_ok=True)
print("ready:", w)
