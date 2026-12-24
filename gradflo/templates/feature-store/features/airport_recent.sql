-- How late flights have been leaving this airport over the last 3 hours,
-- worked out on the hour from what had already left.
WITH hours AS (
    SELECT DISTINCT origin, date_trunc('hour', left_at) + INTERVAL 1 HOUR AS known_at
    FROM departures
)
SELECT h.origin, h.known_at,
       avg(d.dep_delay) AS airport_delay_3h,
       count(*) AS airport_departures_3h
FROM hours h
JOIN departures d
  ON d.origin = h.origin AND d.left_at <= h.known_at AND d.left_at > h.known_at - INTERVAL 3 HOUR
GROUP BY h.origin, h.known_at
