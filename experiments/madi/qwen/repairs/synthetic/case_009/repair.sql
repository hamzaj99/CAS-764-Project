WITH
"step_1" AS (
  SELECT *, CAST(NULLIF("reported_sales", '') AS DECIMAL) * 1000000.0 AS "revenue" FROM "source"
)
SELECT * FROM "step_1";
