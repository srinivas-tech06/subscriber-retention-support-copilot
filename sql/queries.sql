-- Q1: Revenue by plan (successful recharges only)
SELECT
    p.plan_name AS plan_name,
    SUM(r.amount_inr) AS revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS subscriber_count
FROM recharges AS r
INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.tenure_months,
    s.city,
    s.plan_id,
    s.churned
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id ASC;

-- Q3: Ranking subscribers within each city by total successful recharge amount
WITH subscriber_totals AS (
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_inr
    FROM recharges AS r
    INNER JOIN subscribers AS s
        ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT
    city,
    subscriber_id,
    total_inr,
    RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_inr DESC, subscriber_id ASC) AS row_num
FROM subscriber_totals
ORDER BY city ASC, row_num ASC;

-- Q4: Running total of successful recharges for subscriber TP00010
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date ASC, recharge_id ASC) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date ASC, recharge_id ASC;
