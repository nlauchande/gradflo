-- How late this plane landed the last time, known once it is on the ground.
SELECT tailnum, landed_at, arr_delay AS plane_last_arr_delay
FROM arrivals
