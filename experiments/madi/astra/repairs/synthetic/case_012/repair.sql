WITH
"step_1" AS (
  SELECT *, "sales_amount" AS "revenue" FROM "source" WHERE "market" IS NOT NULL AND "market" <> '' AND "market" = 'Canada'
)
SELECT * FROM "step_1";
