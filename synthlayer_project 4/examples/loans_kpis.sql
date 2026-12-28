-- name: Default rate by region
SELECT region, AVG(defaulted) AS default_rate FROM data GROUP BY region ORDER BY region;

-- name: Average loan amount by employment status
SELECT employment_status, AVG(loan_amount) AS avg_loan FROM data GROUP BY employment_status ORDER BY employment_status;

-- name: Share of loans by term
SELECT term_months, COUNT(*) * 1.0 / (SELECT COUNT(*) FROM data) AS share FROM data GROUP BY term_months ORDER BY term_months;

-- name: Average interest rate for low vs high credit scores
SELECT CASE WHEN credit_score < 600 THEN 'low' WHEN credit_score < 700 THEN 'mid' ELSE 'high' END AS band,
       AVG(interest_rate) AS avg_rate FROM data GROUP BY band ORDER BY band;

-- name: Total loan book
SELECT SUM(loan_amount) AS total_loans, AVG(annual_income) AS avg_income FROM data;
