"""Record the observed range of each input so the API rejects values the data never contained."""
import json
import sys
from pathlib import Path
from risk import FIELDS, features, read


def write(archive, folder):
    d = read(archive)
    valid = d[FIELDS].notna().all(axis=1) & d.dti.ge(0) & d.annual_inc.ge(0)
    frame = d.loc[valid, FIELDS].astype(float)
    features(frame)  # same validity rules as scoring
    model = json.loads((Path(folder) / "model.json").read_text())
    doc = dict(model=model["version"], rows=len(frame), years=[2007, 2018],
               fields={k: [float(frame[k].min()), float(frame[k].max())] for k in FIELDS})
    (Path(folder) / "bounds.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(doc)


if __name__ == "__main__":
    write(sys.argv[1], sys.argv[2])
