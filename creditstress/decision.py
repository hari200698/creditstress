"""Regenerate a self-contained model risk memo from saved aggregate evidence."""

import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def dollars(n):
    return ("−" if n < 0 else "") + f"${abs(n)/1e6:,.2f}M"


def table(headers, rows):
    return (
        '<div class="wrap"><table><thead><tr>'
        + "".join("<th>" + v + "</th>" for v in headers.split("|"))
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + str(v) + "</td>" for v in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


labels = {"constant": "Constant", "fractional": "Fractional logit", "xgb": "XGBoost"}
results = load("study/results.json")
folds = results["folds"]
original = load("audit.json")["original"]
frozen = results["frozen"]["severity"]
replay = load("replay.json")
smallest = min(folds, key=lambda yr: folds[yr]["training_chargeoffs"])
constant_trees = [yr for yr, f in folds.items() if not any(f["mean_abs_shap"]["severity"].values())]
tree_frozen_gain = abs(frozen["constant"]["signed_error"]) - abs(frozen["xgb"]["signed_error"])
tree_rolling_wins = results["gates"]["xgb"]["dollar_wins"]
headline = (
    "A smaller loss error in 2015 didn’t hold up across vintages."
    if tree_frozen_gain > 1 and tree_rolling_wins < len(folds) / 2
    else "Severity models compared on the frozen 2015 cohort and four refits."
)
assert abs(original["estimated"] - frozen["constant"]["estimate"]) < 0.01


def bars():
    svg = [
        '<svg viewBox="0 0 760 333" role="img" aria-label="Signed error by severity model in millions of dollars">'
    ]
    for tick in [-40, -20, 0, 20, 40, 60, 80]:
        x = 290 + tick * 4.15
        svg.append(
            f'<path d="M{x} 18v286" stroke="#bec9cb" stroke-width="{2 if tick==0 else 0.6}"/><text x="{x}" y="325" text-anchor="middle">{tick}</text>'
        )
    for i, (yr, f) in enumerate(folds.items()):
        top = 25 + 72 * i
        svg.append(f'<text x="2" y="{top+29}" font-weight="bold">{yr}</text>')
        for j, (k, c) in enumerate(zip(labels, ["#173b54", "#00857b", "#b85825"])):
            amount = f["severity"][k]["signed_error"] / 1e6
            w = abs(amount) * 4.15
            x = 290 if amount >= 0 else 290 - w
            y = top + 17 * j
            anchor = "start" if amount >= 0 else "end"
            pos = x + w + 6 if amount >= 0 else x - 6
            svg.append(
                f'<rect x="{x}" y="{y}" width="{w}" height="12" fill="{c}"><title>{yr} {labels[k]} {amount:+.2f} million</title></rect><text x="{pos}" y="{y+11}" text-anchor="{anchor}">{amount:+.1f}</text>'
            )
    return "".join(svg) + "</svg>"


def explain(task):
    names = {
        "int_rate": "Issued rate",
        "inq_last_6mths": "Recent inquiries",
        "log_payment_burden": "Payment burden",
        "annual_inc": "Income",
        "fico_range_low": "FICO lower bound",
        "loan_amnt": "Loan amount",
    }
    values = folds["2015"]["mean_abs_shap"][task]
    top = sorted(values.items(), key=lambda pair: -pair[1])[:5]
    return "".join(
        f'<div class="item"><span>{names.get(k,k.replace("_"," "))}</span><i style="width:{42*v/top[0][1]}%"></i> {v:.3f}</div>'
        for k, v in top
    )


page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>CreditStress | Model decision</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f4ef;color:#173b54;font:16px/1.56 system-ui;font-variant-numeric:tabular-nums}}
main{{max-width:1000px;margin:auto;background:white;padding:5%}}header{{border-top:6px solid #173b54;border-bottom:1px solid #bdcaca;padding:16px 0}}
small{{letter-spacing:1.6px;font-weight:bold;color:#006e65}}h1,h2{{font-family:Georgia,serif;line-height:1.1}}
h1{{font-size:clamp(32px,4.4vw,54px);max-width:820px;margin:28px 0 18px}}h2{{font-size:30px;margin:34px 0 12px}}
p{{max-width:780px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:18px;margin:20px 0}}
.card{{padding:14px;background:#edf5f2;border-top:3px solid #00857b}}.card b{{display:block;font-size:29px}}.note{{color:#405968;font-size:14px}}section{{margin-top:30px;border-top:1px solid #b9c9cb}}
.wrap{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:9px;text-align:right;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}th{{background:#173b54;color:white}}td{{border-bottom:1px solid #dce4e2}}
svg{{width:100%;font:13px system-ui;fill:#173b54}}summary{{cursor:pointer;color:#006e65;font-weight:bold}}details{{margin:16px 0}}.item{{font-size:13px;margin:9px 0}}.item span{{display:inline-block;width:40%}}i{{display:inline-block;background:#00857b;height:10px}}
@media print{{main{{padding:0}}body{{font-size:13px}}svg,table,.grid{{break-inside:avoid}}h2{{break-after:avoid}}}}
</style></head><body><main><header><small>CREDITSTRESS &nbsp; / &nbsp; MODEL REVIEW &nbsp; · &nbsp; 36-MONTH LENDING CLUB LOANS</small></header>
<h1>{headline}</h1>
<p>The constant model is the reference. Compare the signed dollar errors below before deciding which model to investigate. The first column uses actual charge-offs. The second also includes charge-off forecasting error. Positive values indicate overestimation.</p>
{table("Original rolling year|Model|Actual charge-offs|Forecast charge-offs", [[yr,labels[name],dollars(v['conditional_error']),dollars(v['signed_error'])] for yr,f in folds.items() for name,v in f['severity'].items()])}
<p>These are the archived fixed-penalty comparisons. See study/reassessment.json for the revised training windows and scaled penalties.</p>
<div class="grid"><div class="card"><b>{sum(f['test'] for f in folds.values()):,}</b>Loans in four backtests</div><div class="card"><b>{sum(f['test_chargeoffs'] for f in folds.values()):,}</b>Charge-offs evaluated</div><div class="card"><b>{results['gates']['xgb']['dollar_wins']} / 4</b>Portfolio wins for tree severity</div></div>
<h2>01 &nbsp; Change only severity</h2>
<p>For the same {original['metrics']['rows']:,} loans, use the original probability of charge-off and vary the expected fraction of principal lost if charged off. The recorded principal shortfall was <b>{dollars(original['actual'])}</b>. The severity fits had just {results['frozen']['training_chargeoffs']} charged-off loans from 2007–09.</p>
{table('Severity|Weighted RMSE|Weighted MAE|Loss estimate|Overestimate',[[labels[k],f"{v['weighted_rmse']:.4f}",f"{v['weighted_mae']:.4f}",dollars(v['estimate']),dollars(v['signed_error'])] for k,v in frozen.items()])}
<p>Lowest frozen RMSE was {min(results['frozen']['severity'],key=lambda k: results['frozen']['severity'][k]['weighted_rmse'])}. A lower portfolio error can come from offsetting errors.</p>
<section><h2>02 &nbsp; Refit before each scoring year</h2>
<p>Each year uses its own six-input charge-off model, common to all three severity estimates. Loan issuance must precede the scoring year by at least 48 months. This changes the 2015 probability model and training population, so the direction of the error can change.</p>
<b>Estimated minus recorded principal shortfall ($ millions)</b>
<p>■ Constant &nbsp; <strong style="color:#00857b">■ Fractional logit</strong> &nbsp; <strong style="color:#b85825">■ XGBoost</strong></p>
{bars()}
<p class="note">Negative means underestimated losses. The smallest fit, {smallest}, had {folds[smallest]['training_chargeoffs']} training charge-offs. {("Severity trees with no splits, which return a constant: " + ", ".join(constant_trees) + ".") if constant_trees else ""}</p>
<details><summary>Show weighted severity RMSE and sample sizes</summary>
{table('Vintage|Train charge-offs|Test charge-offs|Constant|Fractional|Tree',[[y,f"{f['training_chargeoffs']:,}",f"{f['test_chargeoffs']:,}"]+[f"{v['weighted_rmse']:.5f}" for v in f['severity'].values()] for y,f in folds.items()])}
<p>RMSE and MAE weight each charge-off by funded principal. The denominator is original principal. This differs from exposure at the date of default. The evidence file contains paired month-resampling intervals for the change in weighted squared error.</p></details></section>
<section><h2>03 &nbsp; Does nonlinear scoring help?</h2>
{table('Vintage|Core AUC|Tree AUC|Core Brier|Tree Brier',[[y]+[f"{f[m][k]:.4f}" for k in ('auc','brier') for m in ('core','tree')] for y,f in folds.items()])}
<p>The tree improved AUC in {results['gates']['pd_tree']['auc_wins']} of {len(folds)} years and Brier in {results['gates']['pd_tree']['brier_wins']}. Both inputs and algorithm changed.</p>
<div class="grid"><div><b>Charge-off tree</b>{explain('pd')}</div><div><b>Severity tree</b>{explain('severity')}</div></div>
<p class="note">Mean absolute TreeSHAP contributions on the raw margin for 2,000 sampled 2015 loans. Additivity checked for both models. The issued rate reflects lender underwriting. Attribution describes the fitted trees and cannot establish causation.</p></section>
<section><h2>04 &nbsp; Serving and limits</h2>
<p>The local HTTP replay scored {replay['rows']:,} real records in {replay['score_calls']} batches. Maximum absolute deviation from offline probabilities was {replay['max_abs_pd_difference']:.2g}. The service also matched offline drift and shortfall calculations. Probabilities were checked against a separately written scoring equation. Drift and shortfall checks still share the monitoring code.</p>
<p>Research use only. The data contain accepted loans, final statuses and recoveries as of a snapshot. The original comparison uses hindsight. The rolling screens cannot guarantee historical label availability. Use dated recoveries and an unseen subsequent cohort before applying these estimates to financial decisions.</p></section>
<footer><small>MODEL {replay['version']} &nbsp; / &nbsp; LOCAL RESEARCH BUILD</small></footer></main></body></html>"""
Path("CreditStress-Decision.html").write_text(page, encoding="utf-8")
