-- Reproducible DuckDB query for the extracted telemetry snapshot.
SELECT
    sample,
    front_right_hip_target_rad,
    front_right_thigh_target_rad,
    front_right_shank_target_rad
FROM read_csv_auto('telemetry/front_right_target_positions.csv', header = true)
ORDER BY sample;
