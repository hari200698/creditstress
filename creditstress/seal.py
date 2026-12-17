"""Local consistency check. The reviewed Git commit remains the external reference."""
import hashlib
import json
from pathlib import Path


def checksum(path):
    data = path.read_bytes()
    if path.suffix not in {".png", ".ubj"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def in_repository():
    """True when this folder sits inside the full repository, whatever the folder is called."""
    parent = Path("..")
    return all((parent / name).exists() for name in
               (".github/workflows/checks.yml", "README.md", "METHODS.md", "infra/main.tf"))


def mismatches(manifest):
    current = inventory()
    return sorted(k for k in set(manifest) | set(current) if manifest.get(k) != current.get(k))


def inventory():
    patterns = ["*.py","*.txt","Dockerfile","*.sql","*.json","unemployment.csv",
                "runs/real/*.json","study/*.json","study/*.ubj","evidence/*.json",
                "../notebooks/*.ipynb","../notebooks/*.png","../infra/*.tf",
                "../infra/access.yaml","../infra/test_access.py","../.github/workflows/*.yml",
                "../RUNNING.md","../README.md","../METHODS.md","../PLATFORM.md","../REVIEW.md"]
    return {p.as_posix():checksum(p) for pattern in patterns for p in sorted(Path(".").glob(pattern))
            if p.name != "manifest.json" and (p.parts[0] != ".." or in_repository())}


if __name__ == "__main__":
    Path("manifest.json").write_text(json.dumps(inventory(), indent=2, sort_keys=True)+"\n",newline="\n")
