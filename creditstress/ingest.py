"""Project only the necessary issuance fields from Lending Club's compressed CSV."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile
import pandas as pd
from risk import FIELDS, features


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(archive, root):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    key = digest(archive)
    dest = root / key
    if dest.exists():
        doc = json.loads((dest / "source.json").read_text())
        if doc["source"] != key or any(
            digest(dest / path) != v for path, v in doc["parts"].items()
        ):
            raise ValueError("Input cache checksum mismatch")
        return dest
    with tempfile.TemporaryDirectory(dir=root) as temp, zipfile.ZipFile(archive) as z:
        stage = Path(temp) / "batch"
        stage.mkdir()
        files = [
            n for n in z.namelist() if "accepted" in n.lower() and n.endswith(".csv")
        ]
        if len(files) != 1:
            raise ValueError("Expected one accepted CSV")
        counts = dict(raw=0, footer=0, eligible=0)
        cols = ["id", "term", "issue_d", "loan_status"] + FIELDS
        with z.open(files[0]) as f:
            for i, d in enumerate(
                pd.read_csv(
                    f,
                    usecols=cols,
                    dtype={"id": "string"},
                    chunksize=100000,
                    low_memory=False,
                )
            ):
                counts["raw"] += len(d)
                footer = (
                    d.id.str.strip()
                    .str.lower()
                    .str.match(
                        r"^(total amount funded in policy code [12]: [0-9]+|loans that do not meet the credit policy)$",
                        na=False,
                    )
                    & d.issue_d.isna()
                    & d.term.isna()
                )
                counts["footer"] += int(footer.sum())
                d = d[~footer].copy()
                if d.empty:
                    continue
                if not d.id.str.fullmatch("[0-9]+").fillna(False).all():
                    raise ValueError(
                        str(
                            d[~d.id.str.fullmatch("[0-9]+").fillna(False)]
                            .id.head()
                            .tolist()
                        )
                    )
                d["id"] = d.id.astype("int64")
                d["vintage"] = pd.to_datetime(
                    d.pop("issue_d"), format="%b-%Y"
                ).dt.year.astype("int32")
                d["term"] = d.term.str.strip()
                for k in FIELDS:
                    d[k] = pd.to_numeric(d[k], errors="raise").astype("float64")
                d.to_parquet(stage / f"part-{i:03}.parquet", index=False)
                valid = (
                    d.term.eq("36 months")
                    & d.vintage.between(2007, 2018)
                    & d[FIELDS].notna().all(axis=1)
                    & d.dti.ge(0)
                    & d.annual_inc.ge(0)
                )
                reference = d.loc[valid, ["id", "vintage"] + FIELDS]
                features(reference)
                counts["eligible"] += len(reference)
                reference.to_parquet(stage / f"ref-{i:03}.parquet", index=False)
        doc = dict(
            source=key,
            counts=counts,
            parts={p.name: digest(p) for p in stage.glob("*.parquet")},
        )
        (stage / "source.json").write_text(json.dumps(doc, indent=2))
        stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(prepare(sys.argv[1], sys.argv[2]))
