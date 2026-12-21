-- Reproduction queries for the full partitioned dataset.
SELECT product_category, star_rating, COUNT(*) AS review_count,
  ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY product_category), 2) AS percentage
FROM dsoaws.final_project_parquet
GROUP BY product_category, star_rating ORDER BY product_category, star_rating;

-- Exact distinct counts.
SELECT product_category, COUNT(*) AS total_reviews,
  COUNT(DISTINCT customer_id) AS exact_unique_customers,
  COUNT(DISTINCT product_id) AS exact_unique_products,
  ROUND(AVG(star_rating), 2) AS avg_rating
FROM dsoaws.final_project_parquet
GROUP BY product_category ORDER BY total_reviews DESC;

-- Approximate distinct counts; compare Athena query runtime with preceding query.
SELECT product_category, COUNT(*) AS total_reviews,
  approx_distinct(customer_id) AS approx_unique_customers,
  approx_distinct(product_id) AS approx_unique_products,
  ROUND(AVG(star_rating), 2) AS avg_rating
FROM dsoaws.final_project_parquet
GROUP BY product_category ORDER BY total_reviews DESC;

SELECT product_category, COUNT(*) AS total_reviews,
  COUNT_IF(review_id IS NULL OR TRIM(review_id) = '') AS missing_review_ids,
  COUNT(review_id) - COUNT(DISTINCT review_id) AS duplicate_review_ids,
  COUNT_IF(review_body IS NULL OR TRIM(review_body) = '') AS missing_review_body,
  COUNT_IF(review_headline IS NULL OR TRIM(review_headline) = '') AS missing_headline,
  COUNT_IF(star_rating IS NULL OR star_rating NOT BETWEEN 1 AND 5) AS invalid_ratings,
  COUNT_IF(TRY_CAST(review_date AS DATE) IS NULL) AS invalid_dates
FROM dsoaws.final_project_parquet GROUP BY product_category;

SELECT product_category, YEAR(TRY_CAST(review_date AS DATE)) AS review_year,
  COUNT(*) AS total_reviews, ROUND(AVG(star_rating), 2) AS avg_rating
FROM dsoaws.final_project_parquet
WHERE TRY_CAST(review_date AS DATE) IS NOT NULL
GROUP BY product_category, YEAR(TRY_CAST(review_date AS DATE))
ORDER BY product_category, review_year;

SELECT product_category, ROUND(AVG(LENGTH(review_body)), 2) AS avg_characters,
  approx_percentile(LENGTH(review_body), 0.25) AS q1,
  approx_percentile(LENGTH(review_body), 0.50) AS median,
  approx_percentile(LENGTH(review_body), 0.75) AS q3,
  approx_percentile(LENGTH(review_body), 0.95) AS p95
FROM dsoaws.final_project_parquet
WHERE review_body IS NOT NULL AND LENGTH(TRIM(review_body)) > 0
GROUP BY product_category ORDER BY avg_characters DESC;

SELECT product_category, verified_purchase, star_rating, COUNT(*) AS review_count,
  ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY product_category, verified_purchase), 2)
    AS percentage
FROM dsoaws.final_project_parquet
GROUP BY product_category, verified_purchase, star_rating
ORDER BY product_category, verified_purchase, star_rating;
