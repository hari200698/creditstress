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
