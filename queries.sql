-- name: revenue_by_category
SELECT category,
       COUNT(*) AS orders,
       SUM(revenue) AS revenue
FROM orders
GROUP BY category
ORDER BY revenue DESC;

-- name: top_customers
SELECT customer_id,
       COUNT(*) AS orders,
       SUM(revenue) AS revenue
FROM orders
GROUP BY customer_id
ORDER BY revenue DESC, customer_id ASC
LIMIT 5;

-- name: monthly_summary
SELECT substr(order_date, 1, 7) AS month,
       COUNT(*) AS orders,
       SUM(revenue) AS revenue,
       ROUND(SUM(revenue) * 1.0 / COUNT(*), 2) AS aov
FROM orders
GROUP BY month
ORDER BY month ASC;

-- name: late_by_courier_zone
SELECT courier,
       zone,
       COUNT(*) AS orders,
       SUM(delivered_late) AS late_orders,
       ROUND(SUM(delivered_late) * 100.0 / COUNT(*), 1) AS late_pct
FROM orders
GROUP BY courier, zone
ORDER BY courier ASC, zone ASC;
