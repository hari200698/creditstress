"""Render an offline, aggregate-only validation report."""

import json
from pathlib import Path

a = json.loads(Path("audit.json").read_text())
o = a["original"]
r = o["metrics"]
money = lambda n: f"${n/1e6:,.1f}M"


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{v}</th>" for v in headers.split("|"))
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
        )
        + "</tbody></table>"
    )


def plot():
    g = [
        '<svg viewBox="0 0 720 260" role="img" aria-label="Predicted and observed charge-off rates by risk decile">'
    ]
    for n in range(0, 36, 5):
        y = 225 - n * 5.6
        g.append(
            f'<text x="8" y="{y+4}">{n}%</text><path d="M45 {y}H710" stroke="#dae4e5"/>'
        )
    for row in o["deciles"]:
        x = 15 + 66 * row["decile"]
        g.append(f'<text x="{x-6}" y="248">{row["decile"]}</text>')
        for k, offset, color in [("pd", -19, "#193957"), ("rate", 1, "#008776")]:
            h = row[k] * 560
            g.append(
                f'<rect x="{x+offset}" y="{225-h}" width="18" height="{h}" fill="{color}"><title>{row[k]:.2%}</title></rect>'
            )
    return "".join(g) + "</svg>"


def fold_rows(metric):
    for year, f in a["folds"].items():
        yield [year, f"{f['train']:,}", f"{f['test']:,}"] + [
            f"{v[metric]:.4f}" for v in f["models"].values()
        ]


bridge = o["at_observed_chargeoffs"]
gap = o["estimated"] - o["actual"]
html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CreditStress | Independent checks</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:940px;padding:4vw;background:#fafaf7;color:#193957;font:16px/1.55 system-ui}}
h1{{font: bold clamp(30px,5vw,50px)/1.09 Georgia;max-width:780px}}h2{{margin:38px 0 8px;border-top:2px solid;padding-top:16px;font: bold 25px Georgia}}
small,b{{color:#006b60}}small{{letter-spacing:2px;font-weight:bold}}p{{max-width:780px}}
aside{{border-left:4px solid #008776;background:#e7f3ed;padding:16px}}
table{{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:9px;text-align:right;border-bottom:1px solid #ccd9dc}}td:first-child,th:first-child{{text-align:left}}th{{background:#193957;color:white}}svg{{width:100%;font:12px system-ui;fill:#193957}}section{{overflow:auto}}details{{margin:18px 0}}summary{{cursor:pointer;font-weight:bold}}
@media print{{body{{padding:0;font-size:12px}}table,svg,aside{{break-inside:avoid}}h2{{break-after:avoid}}}}
</style>
<small>CREDITSTRESS &nbsp; / &nbsp; VALIDATION NOTE &nbsp; / &nbsp; {o['version']}</small>
<h1>Why did a low charge-off forecast overstate losses by {money(gap)}?</h1>
<p>2015 Lending Club originations · {r['rows']:,} resolved 36-month loans · {money(o['exposure'])} funded</p>
<aside><b>Decision</b> &nbsp; Retain the six-input model as a research benchmark. Hold off on financial forecasting. Its constant severity assumption overstated portfolio shortfall by {gap/o['actual']:.1%} relative to the snapshot.</aside>
<h2>01 &nbsp; Reconciling the dollars</h2>
{table('Counterfactual|Shortfall|Change',[
['Model probabilities × training severity',money(o['estimated']),'—'],
['Observed charge-offs × training severity',money(bridge),'+'+money(bridge-o['estimated'])],
['Observed charge-offs × observed severity',money(o['actual']),'−'+money(bridge-o['actual'])]])}
<p>Training severity was {o['train_severity']:.2%} of original funded principal on charged-off loans. The 2015 share was {o['realized_severity']:.2%}. This sequential attribution depends on substitution order. Recoveries can continue after the file snapshot. Neither expenses nor discounting are included.</p>
<h2>02 &nbsp; Where the probabilities miss</h2>
<p>Mean prediction {r['predicted']:.2%} · observed {r['observed']:.2%} · ROC AUC {r['auc']:.4f} · Brier {r['brier']:.4f}</p>
<strong>■ Predicted</strong> &nbsp; <b>■ Observed</b> &nbsp; / &nbsp; ascending risk decile
{plot()}
<p>The highest-risk tenth accounted for {r['top_decile_capture']:.1%} of charge-offs. Calibration slope {r['slope']:.2f} (ideal 1) and intercept {r['intercept']:.2f} (ideal 0) suggest predictions were too compressed. The highest decile had a {o['deciles'][-1]['rate']:.1%} charge-off rate against {o['deciles'][-1]['pd']:.1%} predicted.</p>
<details><summary>Inspect all ten deciles</summary>{table('Decile|Loans|Predicted|Observed|Estimate|Snapshot',[[b['decile'],b['n'],f"{b['pd']:.2%}",f"{b['rate']:.2%}",money(b['expected']),money(b['actual'])] for b in o['deciles']])}</details>
<p>The {o['unresolved']} unresolved complete cases imply a {o['rate_bounds'][0]:.3%}–{o['rate_bounds'][1]:.3%} overall rate if none or all charge off. This bound excludes incomplete records.</p>
<h2>03 &nbsp; Does the model beat the issued interest rate?</h2>
<p>Four retrospective refits. Each uses origination dates at least 48 months before January of the scoring year and known last payment months preceding that January. All models use a fixed ridge penalty of 20. These refits differ from the deployed model above.</p>
<section><b>ROC AUC · higher is better</b>{table('Year|Train|Test|Rate only|Six inputs|Expanded|Expanded ex rate',fold_rows('auc'))}</section>
<section><br><b>Brier score · lower is better</b>{table('Year|Train|Test|Rate only|Six inputs|Expanded|Expanded ex rate',fold_rows('brier'))}</section>
<p>Issued pricing already captures much of the ranking signal. The six-input model beat price alone on AUC in 2014 and 2015 but fell behind in 2013. Adding ten features reduced AUC in every fold. The small 2012 training cohort warrants particular caution.</p>
<details open><summary>Paired Brier differences · expanded minus six inputs</summary>
{table('Year|Difference|2.5th percentile|97.5th percentile',[[y]+[f'{v:+.5f}' for v in [f['brier_delta'],*f['month_resampling_range']]] for y,f in a['folds'].items()])}
<p>5,000 paired resamples of 12 origination months per year, with replacement. Positive values favor the smaller model. These are sensitivity ranges conditional on fitted models. Serial dependence and training uncertainty limit inference.</p></details>
<h2>04 &nbsp; What the data can support</h2>
<p>Accepted loans only. Interest rates are known at issuance. This analysis cannot infer rejected applicants’ outcomes. Final statuses and recovery amounts are historical snapshots. Last payment is an imperfect proxy for label availability. The original model used 2014 outcomes to tune for 2015. All cohorts have been examined, so none represents an untouched prospective test.</p>
<p>Unemployment scenarios apply assumed odds increases. The rate level does not enter the fitted model. Use them for sensitivity analysis only. A forecasting study would need dated performance and recovery cash flows, historical macro releases and a future evaluation cohort.</p></html>"""
Path("CreditStress-Review.html").write_text(html, encoding="utf-8")
