#!/usr/bin/env python3
"""Fetch the two SST-2 text files referenced by the seal instead of redistributing them.

1. Downloads the SST-2 train split (Parquet) from the Hugging Face dataset `stanfordnlp/sst2` at a pinned revision.
2. Rebuilds the 8,000-item sample with the sealed `external/pilot/label_sst2.py` (`build_items`, fixed seed).
3. Checks both files against the SHA-256 values in `sealed_eval/MANIFEST.json`.

Run once before `replay.py`:  /usr/bin/python3 -B fetch_sst2.py   (needs pandas and pyarrow)
"""
import hashlib, json, pathlib, sys, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
PILOT = ROOT / 'external' / 'pilot'
REVISION = '8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb'   # dataset revision whose file matches the sealed hash
URL = f'https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{REVISION}/data/train-00000-of-00001.parquet'
PARQUET = PILOT / 'data' / 'data' / 'train-00000-of-00001.parquet'
ITEMS = PILOT / 'data' / 'sst2_items.csv'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    want = json.loads((ROOT / 'sealed_eval' / 'MANIFEST.json').read_text())['external']
    if not PARQUET.exists():
        PARQUET.parent.mkdir(parents=True, exist_ok=True)
        tmp = PARQUET.with_name(PARQUET.name + '.part')
        urllib.request.urlretrieve(URL, tmp)
        if sha(tmp) != want['pilot/data/data/train-00000-of-00001.parquet']:
            tmp.unlink()
            sys.exit(f'{PARQUET.name}: downloaded file differs from the sealed SHA-256; nothing was kept')
        tmp.replace(PARQUET)                            # moved into place only after the hash matches
    if sha(PARQUET) != want['pilot/data/data/train-00000-of-00001.parquet']:
        sys.exit(f'{PARQUET.name}: existing file differs from the sealed SHA-256; delete it and re-run')
    if not ITEMS.exists():
        src = (PILOT / 'label_sst2.py').read_text()     # sealed file, executed unchanged; only build_items() is called
        g = {'__name__': 'label_sst2', '__file__': str(PILOT / 'label_sst2.py')}
        exec(compile(src, str(PILOT / 'label_sst2.py'), 'exec'), g)
        g['build_items']()
    if sha(ITEMS) != want['pilot/data/sst2_items.csv']:
        sys.exit(f'{ITEMS.name}: SHA-256 differs from the sealed value')
    print('SST-2 inputs match the sealed SHA-256 values')


if __name__ == '__main__':
    main()
