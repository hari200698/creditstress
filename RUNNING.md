# Running the local service

Start in the creditstress directory. The included model uses six numbers known at issuance. Interest rate and DTI are percentage points. The input is an array of up to 10,000 loans, with a 4 MB request limit.

~~~sh
docker build -t creditstress .
docker run --rm -p 127.0.0.1:8091:8091 -v "${PWD}/runs/real:/model:ro" creditstress
~~~

On Windows, real.cmd builds a temporary container on port 18091, runs a health check and verifies scoring and monitoring against 10,000 generated inputs. It stops the container afterward.

For a manual check of the service on port 8091, run this in a second Python session.

~~~python
import json
from urllib.request import Request, urlopen

loan = dict(loan_amnt=12000, annual_inc=68000, fico_range_low=710,
            dti=16, int_rate=12, inq_last_6mths=1)
body = json.dumps([loan]).encode()
request = Request("http://127.0.0.1:8091/score", body, {"Content-Type": "application/json"})
with urlopen(request) as response:
    print(json.load(response))
~~~

GET /health returns the loaded model version. POST /monitor takes the same input as /score and compares the batch against reference distributions using population stability index. The review threshold is 0.20. Batches smaller than 200 return a warning and suppress flags. Both limits are heuristics.

## Local experiments

Use python tracking.py to import the saved metrics and native bundles into MLflow. Every run adds 25 entries and updates research aliases. The API reads the files in runs/real independently. The SHA-256 manifest checks for accidental changes. Only use trusted artifacts.

Run python decision.py and python review.py for two offline HTML reports. The GitHub notebook covers the main findings without generating either file.

The odds scenarios in comparison.json also vary the shortfall fraction by five percentage points each way. The archived unemployment series is unused.

The local HTTP demo has a ten-second socket timeout. It rejects amounts over $40,000, incomes over $61 million, DTI above 999 and inquiry counts above 33 or nonintegral. These are input checks for this dataset. When runs/real/bounds.json is present (written by `python bounds.py ARCHIVE runs/real`), the API also rejects any value outside the range observed across eligible 2007–2018 loans. The server handles at most 32 connections at once and answers further connections with HTTP 503. Do not expose the development server publicly. The API has no authentication.

The static PSI reference diagnoses accumulated change. For 2017 and 2018 the training report also compares each year to the prior year with the original bin boundaries. Both triggered interest rate drift. DTI remained different from 2007-09 but did not cross the year-over-year threshold. Neither comparison establishes reduced predictive accuracy.
