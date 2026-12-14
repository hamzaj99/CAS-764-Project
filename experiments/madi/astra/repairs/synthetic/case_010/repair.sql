WITH
"step_1" AS (
  SELECT *, CAST(NULLIF("book_assets", '') AS DECIMAL) * 1000000000.0 AS "assets" FROM "source"
)
SELECT * FROM "step_1";
