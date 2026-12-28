"""Download the inputs that are not redistributed here (pinned revisions) and check them against SHA256SUMS."""
import hashlib, subprocess, urllib.request
from pathlib import Path

R = Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com/"
URLS = {
    "data/davidson.csv": RAW + "t-davidson/hate-speech-and-offensive-language/cb50f7e9eb855a99abc51423bf40df0e26d6fe30/data/labeled_data.csv",
    "data/hatexplain.json": RAW + "hate-alert/HateXplain/01d742279dac941981f53806154481c0e15ee686/Data/dataset.json",
    "data/hurtlex_EN.tsv": RAW + "valeriobasile/hurtlex/d4d5cf1199c09868486f978fcea58af0e8936a1e/lexica/EN/1.2/hurtlex_EN.tsv",
    "src/waseem2016.pdf": "https://aclanthology.org/N16-2013.pdf",
}
want = {name: h for h, name in (line.split("  ") for line in (R / "SHA256SUMS").read_text().splitlines())}
for name, url in URLS.items():
    p = R / name
    if not p.exists():
        b = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})).read()
        assert hashlib.sha256(b).hexdigest() == want[name], name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
p = R / "src/w_raw.txt"
if not p.exists():
    b = subprocess.check_output(["pdftotext", str(R / "src/waseem2016.pdf"), "-"])
    assert hashlib.sha256(b).hexdigest() == want["src/w_raw.txt"], "src/w_raw.txt: pdftotext output differs; the frozen file came from version 26.01.0"
    p.write_bytes(b)
for name, h in want.items():
    assert hashlib.sha256((R / name).read_bytes()).hexdigest() == h, name
print("inputs OK")
