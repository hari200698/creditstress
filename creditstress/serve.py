import json, sys, os, hashlib, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
    # Optional observed input ranges for this model, written by bounds.py from the archive.
    limits = None
    if (Path(folder) / "bounds.json").exists():
        doc = json.loads((Path(folder) / "bounds.json").read_text())
        if doc["model"] != model["version"] or set(doc["fields"]) != set(FIELDS):
            raise ValueError("bounds.json does not belong to this model")
        limits = doc["fields"]

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(10)
            super().setup()

        def reply(self, data, status=200):
            body = json.dumps(
                dict(version=model["version"], source=model["source"], **data),
                allow_nan=False,
            ).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client disconnected before the reply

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
                # Bounds for this historical product, applied before scoring.
                if (df.loan_amnt.gt(40000).any() or df.annual_inc.gt(61000000).any()
                        or df.dti.gt(999).any() or df.inq_last_6mths.gt(33).any()
                        or (df.inq_last_6mths % 1 != 0).any()):
                    raise ValueError("Outside scoreable range")
                if limits and any(
                    df[k].lt(lo).any() or df[k].gt(hi).any() for k, (lo, hi) in limits.items()
                ):
                    raise ValueError("Outside the range observed in the data")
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
            except (ValueError, TypeError, OverflowError, RecursionError):
                self.reply(
                    dict(error="Expected array of valid numeric loans", fields=FIELDS),
                    400,
                )

    return BoundedServer((os.getenv("BIND", "127.0.0.1"), port), Handler)


class BoundedServer(ThreadingHTTPServer):
    """One thread per connection, at most `limit` at once. Extra connections get 503."""

    daemon_threads = True
    limit = 32

    def __init__(self, address, handler):
        super().__init__(address, handler)
        self.slots = threading.BoundedSemaphore(self.limit)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


if __name__ == "__main__":
    service(sys.argv[1]).serve_forever()
