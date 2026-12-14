WITH
"step_1" AS (
  SELECT *, CAST(NULLIF("headcount_k", '') AS DECIMAL) * 1000.0 AS "employees" FROM "source"
)
SELECT * FROM "step_1";
