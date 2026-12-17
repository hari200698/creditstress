SELECT id, vintage, loan_amnt, annual_inc, fico_range_low, dti, int_rate, inq_last_6mths,
       log1p(loan_amnt) AS log_amount, log1p(annual_inc) AS log_income,
       CASE WHEN loan_status IN ('Fully Paid','Charged Off') THEN true ELSE false END AS resolved
FROM issued
WHERE term='36 months' AND vintage BETWEEN 2007 AND 2018
  AND loan_amnt>0 AND annual_inc>=0 AND fico_range_low BETWEEN 300 AND 850
  AND dti>=0 AND int_rate BETWEEN 0 AND 100 AND inq_last_6mths>=0
