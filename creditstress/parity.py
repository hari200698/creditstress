"""Exercise the real artifact over HTTP and verify numerical parity."""

import json, sys, threading
from urllib.request import Request, urlopen
from pathlib import Path
from serve import service
import pandas as pd
from risk import monitor, FIELDS
from replay import independent as score
import numpy as np

root = Path("runs/real")
m = json.loads((root / "model.json").read_text())
server = None
if len(sys.argv) > 1:
    url = sys.argv[1]
else:
    server = service(root, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:" + str(server.server_port)
try:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        dict(
            zip(
                FIELDS,
                [
                    rng.integers(a, b, 10000)
                    for a, b in [
                        (1000, 30000),
                        (20000, 120000),
                        (660, 815),
                        (1, 38),
                        (6, 26),
                        (0, 6),
                    ]
                ],
            )
        )
    )
    body = json.dumps(df.to_dict("records")).encode()
    for route in ["health", "score", "monitor"]:
        with urlopen(
            Request(url + "/" + route, None if route == "health" else body), timeout=15
        ) as res:
            data = json.load(res)
        assert data["version"] == m["version"] and data["source"] == "USER CSV"
        if route == "score":
            np.testing.assert_allclose(data["pd"], score(m, df))
        if route == "monitor":
            assert data["psi"] == monitor(m, df)["psi"]
        print(route, "PASS", m["version"])
finally:
    if server:
        server.shutdown()
        server.server_close()
