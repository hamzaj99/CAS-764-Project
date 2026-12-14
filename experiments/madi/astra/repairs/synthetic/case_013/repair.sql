WITH
"step_1" AS (
  SELECT *, "sales_amount" AS "revenue" FROM "source" WHERE "channel" IS NOT NULL AND "channel" <> '' AND "channel" = 'online'
)
SELECT * FROM "step_1";
