import json
from pathlib import Path
import socket
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
import pandas as pd
from risk import FIELDS,score
from replay import independent
from serve import service
from lifecycle import gate


class Review(unittest.TestCase):
    def test_release_cohort(self):
        report = json.loads(Path('comparison.json').read_text())['candidates']['2009']
        self.assertTrue(gate(report,report))
        self.assertFalse(gate(dict(report,evaluation='other'),report))

    def test_equation(self):
        self.assertEqual(FIELDS, ['loan_amnt','annual_inc','fico_range_low','dti','int_rate','inq_last_6mths'])
        model = json.loads(Path('runs/real/model.json').read_text())
        frame = pd.DataFrame([[10000,64000,690,16,9,1],[11000,52000,680,18,11,2]],columns=FIELDS)
        np.testing.assert_allclose(score(model,frame),independent(model,frame),rtol=0,atol=1e-12)

    def test_http(self):
        server = service('runs/real',0)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            with socket.create_connection(('127.0.0.1',server.server_port),timeout=3) as slow:
                slow.sendall(b'POST /score HTTP/1.0\r\nContent-Length: 1000\r\n\r\n[')
                with urlopen(url+'/health',timeout=3) as r:
                    self.assertEqual(r.status,200)
                slow.sendall(b']'+b' '*998)
                slow.recv(1024)
            extreme = json.dumps([dict(zip(FIELDS,[10000,1,700,1000000,12,1000000]))]).encode()
            for payload in (b'['*2000+b']'*2000,extreme):
                with self.assertRaises(HTTPError) as err:
                    urlopen(Request(url+'/score',payload),timeout=3)
                self.assertEqual(err.exception.code,400)
                err.exception.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_decomposition(self):
        from reassessment import breakdown, split
        frame = pd.DataFrame(dict(bad=[1,1],funded_amnt=[100,100],total_rec_prncp=[20,90],
                                  recoveries=[5,15],issued=pd.to_datetime(['2009-01-01','2011-01-01']),
                                  paid=pd.to_datetime(['2012-01-01','2014-01-01'])))
        item = breakdown(frame)
        self.assertEqual(item['shortfall_share'],75/200)
        self.assertAlmostEqual(item['balance_share']-item['recovery_share'],item['shortfall_share'])
        self.assertEqual(len(split(frame,2015)),1)

    def test_revised_folds(self):
        data = json.loads(Path('study/reassessment.json').read_text())
        for year, fold in data['standard'].items():
            self.assertEqual(fold['test'],data['expanded_training'][year]['test'])
            tr,te = fold['training'],fold['test']
            self.assertAlmostEqual(fold['losses']['constant']['conditional_error'],
                                   te['funded_bad']*(tr['shortfall_share']-te['shortfall_share']),places=4)


    def test_training_and_outcome_isolation(self):
        from reassessment import analyze
        from audit import matrix
        rng = np.random.default_rng(7)
        dates = pd.date_range("2007-01-01","2015-12-01",freq="MS").repeat(20)
        n = len(dates)
        bad = np.tile([0,0,0,1,0],n//5)
        d = pd.DataFrame(dict(issued=dates,year=dates.year,paid=dates+pd.DateOffset(months=24),
            outside=False,bad=bad,funded_amnt=10000,loan_amnt=10000,annual_inc=60000,
            fico_range_low=rng.integers(620,810,n),int_rate=rng.uniform(5,20,n),
            dti=10,inq_last_6mths=1,revol_util=40,delinq_2yrs=0,open_acc=5,total_acc=10,
            pub_rec=0,earliest_cr_line="Jan-2000",purpose="other",home_ownership="RENT",
            installment=350,total_rec_prncp=np.where(bad,4000,10000),recoveries=0))
        before = analyze(d,matrix(d),2015,False)
        # A deliberately extreme change in the embargo window cannot affect the fold.
        d.loc[d.year.between(2011,2014),["bad","int_rate","recoveries"]] = [1,99,10000]
        self.assertEqual(before,analyze(d,matrix(d),2015,False))
        d.loc[d.year==2015,"recoveries"] = 1000
        changed = analyze(d,matrix(d),2015,False)
        self.assertEqual(before["pd"],changed["pd"])
        for model, result in before["losses"].items():
            self.assertAlmostEqual(changed["losses"][model]["portfolio_error"]-
                                   result["portfolio_error"],48000,places=5)


def synthetic_archive(folder):
    """A small accepted-loans ZIP with every column the training scripts read."""
    import zipfile
    rng = np.random.default_rng(11)
    months = pd.date_range("2007-01-01", "2015-12-01", freq="MS")
    issued = months.repeat(60)
    n = len(issued)
    rate = rng.uniform(6, 26, n)
    fico = rng.integers(640, 820, n).astype(float)
    bad = rng.random(n) < 1 / (1 + np.exp(-(-2.2 + 0.12 * (rate - 13) - 0.01 * (fico - 700))))
    amount = rng.integers(10, 350, n) * 100.0
    frame = pd.DataFrame(dict(
        id=np.arange(1, n + 1), issue_d=issued.strftime("%b-%Y"), term=" 36 months",
        loan_status=np.where(bad, "Charged Off", "Fully Paid"),
        loan_amnt=amount, funded_amnt=amount, annual_inc=rng.integers(25, 150, n) * 1000.0,
        fico_range_low=fico, dti=rng.uniform(0, 35, n).round(2), int_rate=rate.round(2),
        inq_last_6mths=rng.integers(0, 5, n).astype(float),
        total_rec_prncp=np.where(bad, amount * 0.3, amount), recoveries=np.where(bad, amount * 0.07, 0.0),
        last_pymnt_d=(issued + pd.DateOffset(months=20)).strftime("%b-%Y")))
    path = Path(folder) / "accepted.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("accepted_loans.csv", frame.to_csv(index=False))
    return path


class Fixes(unittest.TestCase):
    def test_release_needs_fingerprint(self):
        report = json.loads(Path('comparison.json').read_text())['candidates']['2009']
        bare = {k: v for k, v in report.items() if k != 'evaluation'}
        self.assertFalse(gate(bare, bare))

    def test_fingerprint_ignores_order_and_dtype(self):
        from risk import evaluation_fingerprint
        frame = pd.DataFrame(dict(id=['3', '1', '2'], loan_amnt=[1000, 2000, 3000], annual_inc=[5e4, 6e4, 7e4],
                                  fico_range_low=[700, 710, 720], dti=[10.5, 11, 12], int_rate=[9, 10, 11],
                                  inq_last_6mths=[0, 1, 2]))
        labels = np.array([1, 0, 0])
        base = evaluation_fingerprint(frame, labels)
        shuffled = frame.iloc[[2, 0, 1]].astype({k: float for k in FIELDS})
        self.assertEqual(base, evaluation_fingerprint(shuffled, labels[[2, 0, 1]]))
        self.assertNotEqual(base, evaluation_fingerprint(frame, np.array([0, 0, 0])))

    def test_benchmark_and_revision_share_cohort(self):
        from tempfile import TemporaryDirectory
        from risk import train, read
        from compare import prepare, train_revision
        with TemporaryDirectory() as tmp:
            archive = synthetic_archive(tmp)
            benchmark = train(archive, Path(tmp, 'model'))
            _, revision = train_revision(prepare(read(archive, extra=['last_pymnt_d'])), 2010)
        self.assertIsNotNone(benchmark['evaluation'])
        self.assertEqual(benchmark['evaluation'], revision['evaluation'])
        self.assertEqual(benchmark['test']['rows'], revision['test']['rows'])

    def test_scenarios_use_original_model(self):
        import os
        import shutil
        from tempfile import TemporaryDirectory
        from risk import train, read, score
        import compare
        old = Path.cwd()
        with TemporaryDirectory() as tmp:
            archive = synthetic_archive(tmp)
            train(archive, Path(tmp, 'runs/real'))
            try:
                os.chdir(tmp)
                raw = read(archive, extra=['last_pymnt_d'])
                compare.evaluate(raw)
                out = json.loads(Path('comparison.json').read_text())
                model = json.loads(Path('runs/real/model.json').read_text())
                d = compare.prepare(raw)
                g = d[d.year == 2015]
                expected = float(score(model, g) @ g.funded_amnt * model['severity'])
            finally:
                os.chdir(old)
        self.assertEqual(out['sensitivity']['model'], model['version'])
        base = [s for s in out['sensitivity']['scenarios']
                if s['odds_multiplier'] == 1 and abs(s['shortfall_fraction'] - model['severity']) < 1e-12]
        self.assertEqual(len(base), 1)
        self.assertAlmostEqual(base[0]['loss_proxy'], expected, places=4)

    def test_connection_limit(self):
        server = service('runs/real', 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f'http://127.0.0.1:{server.server_port}'
        stalled = []
        try:
            for _ in range(server.limit):
                s = socket.create_connection(('127.0.0.1', server.server_port), timeout=5)
                s.sendall(b'POST /score HTTP/1.0\r\nContent-Length: 1000\r\n\r\n[')
                stalled.append(s)
            import time
            time.sleep(0.5)
            extra = socket.create_connection(('127.0.0.1', server.server_port), timeout=5)
            extra.sendall(b'GET /health HTTP/1.0\r\n\r\n')
            self.assertTrue(extra.recv(100).startswith(b'HTTP/1.0 503'))
            extra.close()
            self.assertLessEqual(threading.active_count(), server.limit + 10)
            for s in stalled:
                s.close()
            stalled = []
            time.sleep(1)
            with urlopen(url + '/health', timeout=3) as r:
                self.assertEqual(r.status, 200)
        finally:
            for s in stalled:
                s.close()
            server.shutdown()
            server.server_close()

    def test_observed_bounds(self):
        import shutil
        from tempfile import TemporaryDirectory
        model = json.loads(Path('runs/real/model.json').read_text())
        with TemporaryDirectory() as tmp:
            for name in ('model.json', 'report.json'):
                shutil.copy(Path('runs/real', name), tmp)
            limits = dict(loan_amnt=[1000, 40000], annual_inc=[1000, 9e6], fico_range_low=[600, 850],
                          dti=[0, 999], int_rate=[5, 31], inq_last_6mths=[0, 33])
            Path(tmp, 'bounds.json').write_text(json.dumps(dict(model=model['version'], fields=limits)))
            server = service(tmp, 0)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            url = f'http://127.0.0.1:{server.server_port}/score'
            ok = dict(zip(FIELDS, [10000, 60000, 700, 15, 12, 1]))
            try:
                with urlopen(Request(url, json.dumps([ok]).encode()), timeout=3) as r:
                    self.assertEqual(r.status, 200)
                for key, value in [('int_rate', 99.9), ('annual_inc', 1), ('loan_amnt', 1)]:
                    with self.assertRaises(HTTPError) as err:
                        urlopen(Request(url, json.dumps([dict(ok, **{key: value})]).encode()), timeout=3)
                    self.assertEqual(err.exception.code, 400)
                    err.exception.close()
            finally:
                server.shutdown()
                server.server_close()
            Path(tmp, 'bounds.json').write_text(json.dumps(dict(model='other', fields=limits)))
            with self.assertRaises(ValueError):
                service(tmp, 0)


class Reproduction(unittest.TestCase):
    def test_model_ids_may_differ_but_coefficients_may_not(self):
        from reproduce import compare
        model = json.loads(Path('runs/real/model.json').read_text())
        ids = set()
        compare(model, dict(model, version='0123456789ab'), rtol=1e-12, atol=1e-15, ids=ids)
        self.assertEqual(ids, {(model['version'], '0123456789ab')})
        shifted = dict(model, weights=[w * (1 + 1e-9) for w in model['weights']])
        with self.assertRaises(AssertionError):
            compare(model, shifted, rtol=1e-12, atol=1e-15, ids=set())
        with self.assertRaises(AssertionError):
            compare(dict(model, source='USER CSV'), dict(model, source='FIXTURE'), ids=set())
