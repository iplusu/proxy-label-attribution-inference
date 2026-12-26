"""Download the four WRENCH tasks (pinned revision) into data/ and check them against SHA256SUMS."""
import hashlib, urllib.request
from pathlib import Path

R = Path(__file__).resolve().parent
BASE = "https://huggingface.co/datasets/jieyuz2/WRENCH/resolve/d1185f6cfba8d5ace2a39229799cb3f1c136bf66/classification/"
for line in (R / "SHA256SUMS").read_text().splitlines():
    want, name = line.split("  ")
    if not name.startswith("data/"):
        continue
    p = R / name
    if not p.exists():
        b = urllib.request.urlopen(BASE + name[len("data/"):]).read()
        assert hashlib.sha256(b).hexdigest() == want, name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == want, name
print("WRENCH files OK")
