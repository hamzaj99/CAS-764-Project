WITH
"step_1" AS (
  SELECT "company", "year", SUM(NULLIF("sales", '')::DECIMAL) AS "revenue" FROM "source" GROUP BY "company", "year"
)
SELECT * FROM "step_1";
