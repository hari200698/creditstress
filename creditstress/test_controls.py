import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from serve import service
from risk import FIELDS, metrics, distribution, score, monitor


class Controls(unittest.TestCase):
    def setUp(self):
        self.m, self.r = [
            json.loads(Path("runs/real", k + ".json").read_text())
            for k in ("model", "report")
        ]
        self.row = pd.DataFrame([[12000, 68000, 710, 16, 12, 1]], columns=FIELDS)

    def rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, obj in [("model", self.m), ("report", self.r)]:
                Path(tmp, name + ".json").write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                service(tmp, 0)

    def test_changed_coefficients(self):
        self.m["weights"][1] += 0.01
        self.rejected()

    def test_gate(self):
        self.r["passed"] = False
        self.rejected()

    def test_version(self):
        self.r["version"] = "wrong"
        self.rejected()

    def test_bad_baseline(self):
        self.r["constant_brier"] = 0
        self.rejected()

    def test_no_outcomes(self):
        augmented = self.row.assign(
            loan_status="Charged Off", recoveries=100, last_fico_range_low=350
        )
        np.testing.assert_equal(score(self.m, self.row), score(self.m, augmented))

    def test_auc_with_ties(self):
        y = np.array([1, 0, 0, 1, 1])
        p = np.array([0.9, 0.8, 0.6, 0.8, 0.5])
        a, b = p[y == 1, None], p[y == 0]
        self.assertAlmostEqual(metrics(y, p)["auc"], np.mean((a > b) + 0.5 * (a == b)))

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            score(self.m, self.row.assign(dti=np.nan))

    def test_distribution(self):
        a = distribution([1, 2, 2, 2, 3], [2, 3])
        np.testing.assert_allclose(a, np.array([1.5, 3.5, 1.5]) / 6.5)

    def test_loss(self):
        pd1 = score(self.m, self.row)[0]
        self.assertAlmostEqual(
            monitor(self.m, self.row)["loss_proxy"], 12000 * pd1 * self.m["severity"]
        )

    def test_reconciliation(self):
        o = json.loads(Path("audit.json").read_text())["original"]
        self.assertEqual(o["version"], self.m["version"])
        self.assertEqual(sum(b["n"] for b in o["deciles"]), o["metrics"]["rows"])
        for key in ("expected", "actual"):
            self.assertAlmostEqual(
                sum(b[key] for b in o["deciles"]),
                o["estimated" if key == "expected" else key],
                places=5,
            )


if __name__ == "__main__":
    unittest.main()
