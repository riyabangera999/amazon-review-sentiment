-- Use an empty S3 destination prefix. The deterministic 1% sample is by review ID.
-- The health category is stored as "Health & Personal Care" in the source.
CREATE TABLE dsoaws.final_project_sample
WITH (
  format = 'PARQUET',
  external_location = 's3://YOUR_BUCKET/final_project/sample/'
) AS
SELECT review_id, customer_id, product_id, product_category,
       review_headline, review_body, star_rating, review_date, verified_purchase
FROM dsoaws.final_project_parquet
WHERE review_id IS NOT NULL
  AND MOD(MOD(FROM_BIG_ENDIAN_64(XXHASH64(TO_UTF8(review_id))),10000)+10000,10000)<100;

SELECT product_category, COUNT(*) AS sample_size,
  COUNT_IF(star_rating IN (1, 2)) AS negative,
  COUNT_IF(star_rating = 3) AS neutral,
  COUNT_IF(star_rating IN (4, 5)) AS positive
FROM dsoaws.final_project_sample
GROUP BY product_category ORDER BY product_category;
