package runstore

// UTC midnights define the date buckets. Both comparisons stop at the same
// time of day, so the unused tail of the prior final day is outside both.
// Keep bounds on the raw finish timestamp for indexed range scans.
const runAnalyticsPeriodsSQL = `
WITH bounds AS (
 SELECT ($3::timestamptz AT TIME ZONE 'UTC')::date + 1 AS hi
), periods AS (
 SELECT n=0 AS cur,
        ((hi-(n+1)*$4::int)::timestamp AT TIME ZONE 'UTC') AS lower_at,
        $3::timestamptz - n*$4::int*interval '24 hours' AS upper_at
 FROM bounds CROSS JOIN generate_series(0,1) n
)`
