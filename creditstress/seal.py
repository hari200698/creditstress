from pathlib import Path
import json, hashlib

files = [
    "runs/real/model.json",
    "runs/real/report.json",
    "study/results.json",
    "study/pd.ubj",
    "study/severity.ubj",
    "audit.json",
    "replay.json",
    "comparison.json",
    "study.py",
    "audit.py",
    "risk.py",
    "serve.py",
    "replay.py",
    "compare.py",
    "unemployment.csv",
]
for name in files:
    p = Path(name)
    if p.suffix != ".ubj":
        p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
Path("manifest.json").write_text(
    json.dumps(
        {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}, indent=2
    ),
    newline="\n",
)
