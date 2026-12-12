-- Analytical SQL Queries for Customer Churn Prediction & Retention Strategy

-- 1. Customer Distribution and Segmentation (by Risk Category & Tenure Band)
SELECT
    p.risk_category,
    c.tenure_group,
    COUNT(*) AS customer_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_of_base,
    ROUND(AVG(c.monthly_charges), 2) AS avg_monthly_charges
FROM customers c
JOIN churn_predictions p ON c.customer_id = p.customer_id
GROUP BY p.risk_category, c.tenure_group
ORDER BY FIELD(p.risk_category, 'High', 'Medium', 'Low'), c.tenure_group;

-- 2. Overall & Segment Churn Rate Calculations
SELECT
    COUNT(*) AS total_customers,
    SUM(churn_flag) AS churned_customers,
    ROUND(AVG(churn_flag) * 100, 2) AS overall_churn_rate_pct,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_charges,
    ROUND(SUM(CASE WHEN churn_flag = 1 THEN monthly_charges ELSE 0 END), 2) AS churned_monthly_revenue
FROM customers;

-- 3. High-Risk Customer Identification (Top High-Risk Active/Existing Customers by Monthly Revenue)
SELECT
    c.customer_id,
    c.contract_type,
    c.tenure,
    c.internet_service,
    c.payment_method,
    c.monthly_charges,
    p.churn_probability,
    p.risk_category
FROM customers c
JOIN churn_predictions p ON c.customer_id = p.customer_id
WHERE p.risk_category = 'High'
ORDER BY p.churn_probability DESC, c.monthly_charges DESC
LIMIT 50;

-- 4. Contract-Wise Churn Analysis
SELECT
    c.contract_type,
    COUNT(*) AS total_customers,
    SUM(c.churn_flag) AS churned_customers,
    ROUND(AVG(c.churn_flag) * 100, 2) AS actual_churn_rate_pct,
    ROUND(AVG(p.churn_probability) * 100, 2) AS avg_predicted_churn_prob_pct,
    ROUND(AVG(c.monthly_charges), 2) AS avg_monthly_charges
FROM customers c
JOIN churn_predictions p ON c.customer_id = p.customer_id
GROUP BY c.contract_type
ORDER BY actual_churn_rate_pct DESC;

-- 5. Monthly Revenue at Risk (Segmented by Risk Category)
SELECT
    p.risk_category,
    COUNT(*) AS customer_count,
    ROUND(SUM(c.monthly_charges), 2) AS total_monthly_revenue,
    ROUND(SUM(c.monthly_charges * p.churn_probability), 2) AS expected_monthly_revenue_at_risk,
    ROUND(AVG(p.churn_probability) * 100, 2) AS avg_churn_probability_pct
FROM customers c
JOIN churn_predictions p ON c.customer_id = p.customer_id
GROUP BY p.risk_category
ORDER BY FIELD(p.risk_category, 'High', 'Medium', 'Low');
