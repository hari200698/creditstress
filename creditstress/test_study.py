"""Evidence checks run with core dependencies. Extra tests activate with XGBoost."""

import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from audit import matrix, shortfall


def load(path):
    return json.loads(Path(path).read_text())


class Evidence(unittest.TestCase):
    def setUp(self):
        self.data = load("study/results.json")
        self.audit = load("audit.json")

    def test_baselines(self):
        for yr, f in self.data["folds"].items():
            base = self.audit["folds"][yr]
            self.assertEqual(f["test"], base["test"])
            self.assertEqual(f["train"], base["train"])
            self.assertAlmostEqual(f["core"]["auc"], base["models"]["core"]["auc"])
            self.assertAlmostEqual(
                f["observed"], base["shortfall"]["observed"], places=3
            )
            self.assertAlmostEqual(
                f["severity"]["constant"]["estimate"],
                base["shortfall"]["predicted"]["core"],
                places=3,
            )

    def test_fixed_model(self):
        base = self.audit["original"]
        for v in self.data["frozen"]["severity"].values():
            self.assertAlmostEqual(
                v["estimate"] - v["signed_error"], base["actual"], places=3
            )
        self.assertAlmostEqual(
            self.data["frozen"]["severity"]["constant"]["estimate"],
            base["estimated"],
            places=3,
        )

    def test_replay_count(self):
        r = load("replay.json")
        self.assertEqual(r["version"], self.audit["original"]["version"])
        self.assertEqual(
            r["rows"],
            self.audit["original"]["metrics"]["rows"]
            + sum(self.audit["cohorts"][str(i)]["complete"] for i in range(2016, 2019)),
        )
        self.assertLessEqual(r["max_abs_pd_difference"], 1e-12)

    def test_principal_reconciliation(self):
        d = pd.DataFrame(
            dict(
                funded_amnt=[100, 100, 100],
                total_rec_prncp=[20, 90, 70],
                recoveries=[5, 15, 0],
                bad=[1, 1, 0],
            )
        )
        np.testing.assert_array_equal(shortfall(d), [75, 0, 0])

    def test_input_isolation(self):
        d = pd.DataFrame(
            [
                dict(
                    loan_amnt=10000,
                    annual_inc=55000,
                    fico_range_low=725,
                    dti=12,
                    int_rate=11,
                    inq_last_6mths=1,
                    revol_util=23,
                    installment=400,
                    open_acc=9,
                    total_acc=15,
                    delinq_2yrs=1,
                    pub_rec=0,
                    earliest_cr_line="Jan-2000",
                    issued=pd.Timestamp("2015-01-01"),
                    home_ownership="RENT",
                    purpose="credit_card",
                )
            ]
        )
        pd.testing.assert_frame_equal(
            matrix(d),
            matrix(
                d.assign(
                    total_rec_prncp=20,
                    paid="Jan-2016",
                    loan_status="Charged Off",
                    recoveries=5000,
                    bad=1,
                    last_fico_range_low=300,
                )
            ),
        )

    def test_manifest(self):
        for filename, digest in load("manifest.json").items():
            self.assertEqual(
                hashlib.sha256(Path(filename).read_bytes()).hexdigest(),
                digest,
                filename,
            )


@unittest.skipUnless(
    importlib.util.find_spec("xgboost"), "install research dependencies"
)
class Methods(unittest.TestCase):
    def test_fractional_mean(self):
        from study import ridge_fraction

        a = np.ones((4, 2))
        weights = np.array([1, 2, 3, 4])
        y = np.array([0.0, 0.3, 0.5, 1.0])
        np.testing.assert_allclose(
            ridge_fraction(a, y, weights, a), np.average(y, weights=weights)
        )

    def test_paired_resampling(self):
        from study import paired_months

        weights = np.arange(1, 13)
        interval = paired_months(weights * 0.25, pd.Series(range(12)), 1, weights)
        np.testing.assert_allclose(interval, [0.25, 0.25])

    def test_no_promotion_on_ties(self):
        from study import decisions

        data = load("study/results.json")
        self.assertEqual(data["gates"], decisions(data["folds"]))
        for fold in data["folds"].values():
            fold["tree"] = fold["core"]
            for name in ["fractional", "xgb"]:
                fold["severity"][name] = fold["severity"]["constant"]
        self.assertFalse(
            any(d["advance_to_review"] for d in decisions(data["folds"]).values())
        )

    def test_reload(self):
        import xgboost

        for task in ("pd", "severity"):
            model = xgboost.Booster()
            model.load_model("study/" + task + ".ubj")
            self.assertEqual(
                model.feature_names, load("audit.json")["inputs"]["expanded"]
            )
