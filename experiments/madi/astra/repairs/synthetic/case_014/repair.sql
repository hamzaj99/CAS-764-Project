WITH
"step_1" AS (
  SELECT *, "asset_balance" AS "assets" FROM "source" WHERE "division" IS NOT NULL AND "division" <> '' AND "division" = 'consumer'
)
SELECT * FROM "step_1";
