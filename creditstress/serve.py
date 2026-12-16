import json, sys, os, hashlib
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import pandas as pd
from risk import FIELDS, score, monitor


def service(folder, port=8091):
    model, report = [
        json.loads((Path(folder) / (n + ".json")).read_text())
        for n in ["model", "report"]
    ]
    payload = {k: v for k, v in model.items() if k != "version"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[
        :12
    ]
    if (
        model["version"] != digest
        or model["features"] != FIELDS
        or report["passed"] is not True
        or model["source"] != report["source"]
        or model["version"] != report["version"]
        or report["test"]["auc"] <= 0.5
        or report["test"]["brier"] >= report["constant_brier"]
    ):
        raise ValueError("Failed gate or mismatched report")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, status=200):
            body = json.dumps(
                dict(version=model["version"], source=model["source"], **data),
                allow_nan=False,
            ).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self.reply(dict(status="ok"))
            self.reply(dict(error="Unknown route"), 404)

        def do_POST(self):
            if self.path not in ["/score", "/monitor"]:
                return self.reply(dict(error="Unknown route"), 404)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 4000000:
                    raise ValueError()
                rows = json.loads(self.rfile.read(size))
                if (
                    not isinstance(rows, list)
                    or not 1 <= len(rows) <= 10000
                    or any(
                        not isinstance(r, dict)
                        or set(r) != set(FIELDS)
                        or any(type(v) not in [int, float] for v in r.values())
                        for r in rows
                    )
                ):
                    raise ValueError()
                df = pd.DataFrame(rows)
                result = (
                    dict(pd=score(model, df).tolist())
                    if self.path == "/score"
                    else monitor(model, df)
                )
                if self.path == "/monitor" and len(rows) < 200:
                    result.update(
                        warning="Small batch: drift alerts suppressed", review=[]
                    )
                self.reply(result)
            except (ValueError, TypeError, OverflowError):
                self.reply(
                    dict(error="Expected array of valid numeric loans", fields=FIELDS),
                    400,
                )

    return HTTPServer((os.getenv("BIND", "127.0.0.1"), port), Handler)


if __name__ == "__main__":
    service(sys.argv[1]).serve_forever()
