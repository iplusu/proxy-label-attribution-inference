#!/usr/bin/env python3
"""Re-run the sealed evaluation or the SST-2 smoke arm from this repository without editing sealed files.

The files in sealed_eval/ are byte-identical to the sealed run (MANIFEST.json lists their SHA-256).
They were run in place and contain absolute paths of the original machine. This wrapper loads the
sealed source unchanged, points those two path constants at external/ in this repository, and executes it.
In `eval` mode the sealed manifest check therefore still compares every sealed file, external input,
and recorded environment. The `smoke` mode runs the sealed smoke script, which does not check the manifest itself.

  python -B replay.py eval  --out /tmp/replay.json   # ~5-7 min; then: cmp /tmp/replay.json sealed_eval/eval_results.json
  /usr/bin/python3 -B replay.py smoke --out-dir /tmp/smoke   # ~1.5-3 min; compare with sealed_eval/sst2_smoke_results.json
"""
import argparse, json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent
SEALED, EXT = ROOT / 'sealed_eval', ROOT / 'external'
PILOT_RE = re.compile(r"^PILOT = (pathlib\.Path\('[^']*'\))$", re.M)   # the one absolute path in each sealed script
ORIG_LEADER = "HERE.parent.parent / 'leader_checks'"


def load(name, run_dir):
    src = (SEALED / name).read_text()
    found = PILOT_RE.findall(src)
    assert len(found) == 1, 'unexpected sealed source'
    src = src.replace(found[0], f"pathlib.Path({str(EXT / 'pilot')!r})")
    src = src.replace(ORIG_LEADER, f"pathlib.Path({str(EXT / 'leader_checks')!r})")
    return compile(src, str(run_dir / name), 'exec')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['eval', 'smoke'])
    ap.add_argument('--out'); ap.add_argument('--out-dir')
    a = ap.parse_args()
    if a.what == 'eval':
        assert a.out, '--out is required'
        seed = json.loads((SEALED / 'SEED.json').read_text())
        commits = [x for k, v in seed.items() if k.startswith('commit_') for x in ('--' + k.replace('_', '-'), v)]
        sys.argv = ['eval_harness.py', '--mode', 'replay', '--manifest-digest', seed['manifest_sha256'], *commits,
                    '--out', a.out]
        code = load('eval_harness.py', SEALED)          # HERE = sealed_eval/, so the manifest check reads the sealed files
        exec(code, {'__name__': '__main__', '__file__': str(SEALED / 'eval_harness.py')})
    else:
        assert a.out_dir, '--out-dir is required'
        d = pathlib.Path(a.out_dir); d.mkdir(parents=True, exist_ok=True)
        assert not (d / 'sst2_smoke_results.json').exists(), 'output exists; refusing to overwrite'
        sys.argv = ['sst2_smoke.py']
        code = load('sst2_smoke.py', d)                 # the smoke script writes next to its __file__
        exec(code, {'__name__': '__main__', '__file__': str(d / 'sst2_smoke.py')})


if __name__ == '__main__':
    main()
