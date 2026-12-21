-- Reconstructed Athena queries for the original four-category workflow.
-- Replace YOUR_BUCKET with a bucket you control. Run one statement at a time.
-- The CTAS output prefix must be empty. Do not rerun into existing output.
CREATE DATABASE IF NOT EXISTS dsoaws;

CREATE EXTERNAL TABLE IF NOT EXISTS dsoaws.final_project_tsv (
  marketplace STRING,
  customer_id STRING,
  review_id STRING,
  product_id STRING,
  product_parent STRING,
  product_title STRING,
  product_category STRING,
  star_rating INT,
  helpful_votes INT,
  total_votes INT,
  vine STRING,
  verified_purchase STRING,
  review_headline STRING,
  review_body STRING,
  review_date STRING
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY '\t'
LINES TERMINATED BY '\n'
LOCATION 's3://YOUR_BUCKET/final_project/raw/'
TBLPROPERTIES ('compressionType'='gzip', 'skip.header.line.count'='1');

-- Benchmark the raw table and compare counts after conversion.
SELECT product_category, COUNT(*) AS review_count
FROM dsoaws.final_project_tsv
GROUP BY product_category ORDER BY review_count DESC;

CREATE TABLE dsoaws.final_project_parquet
WITH (
  format = 'PARQUET',
  external_location = 's3://YOUR_BUCKET/final_project/parquet/',
  partitioned_by = ARRAY['product_category']
) AS
SELECT marketplace, customer_id, review_id, product_id, product_parent,
       product_title, star_rating, helpful_votes, total_votes, vine,
       verified_purchase, review_headline, review_body, review_date,
       product_category
FROM dsoaws.final_project_tsv;

SELECT product_category, COUNT(*) AS review_count
FROM dsoaws.final_project_parquet
GROUP BY product_category ORDER BY review_count DESC;
