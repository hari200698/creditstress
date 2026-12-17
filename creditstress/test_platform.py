import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json, os
import pandas as pd
import numpy as np
from aws_check import check_identity
from cloud_input import reconcile
from build_features import publish
from spark_engine import expression
from lifecycle import gate, select, batch
from bench import files, scalar
from risk import score, FIELDS


class Registry:
    def __init__(self):
        self.aliases = {"benchmark": "1"}

    def get_registered_model(self, name):
        return self

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = str(version)

    def get_model_version_by_alias(self, name, alias):
        return SimpleNamespace(version=self.aliases[alias])


def stub(client, ver):
    return (
        None,
        dict(version=str(ver)),
        dict(
            passed=True,
            evaluation="cohort",
            test=dict(
                rows=100,
                auc=0.7,
                observed=0.1,
                predicted=0.1,
                brier={"1": 0.12, "2": 0.10, "3": 0.13}[str(ver)],
            ),
        ),
    )


def fake():
    return pd.DataFrame(
        dict(
            id=[1, 2, 3],
            vintage=[2015, 2016, 2016],
            resolved=True,
            loan_amnt=10000.0,
            annual_inc=55000.0,
            fico_range_low=700.0,
            dti=8.0,
            int_rate=10.0,
            inq_last_6mths=2.0,
        )
    )


class Platform(unittest.TestCase):
    def test_cloud_identity(self):
        with self.assertRaises(ValueError):
            check_identity("arn:aws:iam::123456789012:root")
        check_identity("arn:aws:iam::123456789012:user/creditstress-runner")

    def test_cloud_reconcile(self):
        ref = {"2015": dict(loans=2, mean_pd=0.1, loss_proxy=100)}
        reconcile(ref, [(2015, 2, 0.1, 100)])
        with self.assertRaises(ValueError):
            reconcile(ref, [])
        with self.assertRaises(AssertionError):
            reconcile(ref, [(2015, 2, 0.2, 100)])

    def test_regression_rollback(self):
        c = Registry()
        with patch("lifecycle.bundle", stub):
            select(c, 1)
            select(c, 2)
            with self.assertRaises(ValueError):
                select(c, 3)
            self.assertEqual(c.aliases["active"], "2")
            select(c, 1, True)
            self.assertEqual(c.aliases["active"], "1")

    def test_partitions(self):
        with TemporaryDirectory() as tmp:
            d = fake()
            root = Path(tmp)
            a = publish(d, root, "a", "local")
            d.loc[0, "dti"] = 20
            b = publish(d, root, "b", "local")
            self.assertEqual(a["parts"]["2016"], b["parts"]["2016"])
            self.assertNotEqual(a["parts"]["2015"], b["parts"]["2015"])
            self.assertEqual(len(list(files(root))), 2)
            with self.assertRaises(ValueError):
                publish(pd.concat([d, d]), root, "x", "local")
            self.assertEqual(json.loads((root / "current.json").read_text()), b)
            next(files(root))[1].write_bytes(b"bad")
            with self.assertRaises(ValueError):
                list(files(root))

    def test_benchmark_evidence(self):
        for name in ["python", "spark"]:
            data = json.loads(Path("evidence", name + ".json").read_text())
            for row in data["measurements"]:
                self.assertLessEqual(row["max_abs_error"], 1e-12)
                self.assertEqual(len(row["seconds"]), 3)
                self.assertTrue(all(t > 0 for t in row["seconds"]))

    def test_synthetic_batch(self):
        c = Registry()
        c.aliases["active"] = "1"
        m = dict(
            version="synthetic",
            weights=[0] * 7,
            mean=[0] * 6,
            scale=[1] * 6,
            severity=0.5,
            reference={},
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            publish(fake(), root, "fixture", "local")
            old = Path.cwd()
            try:
                os.chdir(root)
                with patch("lifecycle.bundle", return_value=(None, m, None)):
                    result = batch(c, root)
                    self.assertEqual(result, batch(c, root))
                    self.assertEqual(result["rows"], 3)
                    self.assertEqual(result["years"][2016]["loss_proxy"], 5000)
            finally:
                os.chdir(old)

    def test_independent_formula(self):
        m = dict(
            version="synthetic",
            features=FIELDS,
            weights=[0.05] * 7,
            mean=[0] * 6,
            scale=[1] * 6,
        )
        np.testing.assert_allclose(scalar(fake(), m), score(m, fake()))
        with self.assertRaises(ValueError):
            expression(dict(m, scale=[0] * 6))


if __name__ == "__main__":
    unittest.main()
