from pathlib import Path

p = Path(r".\python\api.py")
s = p.read_text(encoding="utf-8")

marker = "        # NETCDF"

branch = """        # TURBIDITY FLATTENED SOURCE POINTS
        if dataset_name == "turbidity":
            from netCDF4 import Dataset

            with Dataset(filepath, "r") as nc:
                lat_var = nc.variables["latitude"]
                lon_var = nc.variables["longitude"]
                kd_var = nc.variables["Kd_490"]
                date_var = nc.variables["observation_date"]
                time_var = nc.variables["observation_time"]
                source_var = nc.variables["source_file"]

                total = len(lat_var)
                chunk_size = 1000000
                best_index = None
                best_distance = None

                for start in range(0, total, chunk_size):
                    end = min(start + chunk_size, total)

                    lats = np.asarray(lat_var[start:end], dtype=float)
                    lons = np.asarray(lon_var[start:end], dtype=float)

                    if requested_date is not None:
                        raw_dates = np.asarray(date_var[start:end])
                        date_strings = np.char.decode(
                            raw_dates, "utf-8", errors="ignore"
                        )
                        mask = date_strings == requested_date

                        if not np.any(mask):
                            continue

                        local_indices = np.flatnonzero(mask)
                        candidate_lats = lats[local_indices]
                        candidate_lons = lons[local_indices]
                    else:
                        local_indices = np.arange(end - start)
                        candidate_lats = lats
                        candidate_lons = lons

                    distances = (
                        (candidate_lats - latitude) ** 2
                        + (candidate_lons - longitude) ** 2
                    )

                    local_best = int(np.argmin(distances))
                    distance = float(distances[local_best])
                    actual_local_index = int(local_indices[local_best])
                    actual_index = start + actual_local_index

                    if best_distance is None or distance < best_distance:
                        best_distance = distance
                        best_index = actual_index

                if best_index is None:
                    if requested_date is not None:
                        raise HTTPException(
                            status_code=404,
                            detail=(
                                f"No observation available for dataset "
                                f"'turbidity' on requested date "
                                f"'{requested_date}'."
                            )
                        )

                    raise HTTPException(
                        status_code=404,
                        detail="No Turbidity source point is available."
                    )

                def turbidity_value(value):
                    if hasattr(value, "item"):
                        value = value.item()

                    if isinstance(value, bytes):
                        return value.decode("utf-8", errors="replace")

                    if isinstance(value, float) and not np.isfinite(value):
                        return None

                    return value

                actual_latitude = float(lat_var[best_index])
                actual_longitude = float(lon_var[best_index])

                result = {
                    "Kd_490": turbidity_value(kd_var[best_index]),
                    "latitude": actual_latitude,
                    "longitude": actual_longitude,
                    "observation_date": turbidity_value(
                        date_var[best_index]
                    ),
                    "observation_time": turbidity_value(
                        time_var[best_index]
                    ),
                    "source_file": turbidity_value(
                        source_var[best_index]
                    )
                }

                return {
                    "status": "success",
                    "dataset": "turbidity",
                    "selection": "nearest_actual_source_point",
                    "interpolation": False,
                    "requested_latitude": latitude,
                    "requested_longitude": longitude,
                    "actual_latitude": actual_latitude,
                    "actual_longitude": actual_longitude,
                    "result": result
                }

"""

if marker not in s:
    raise SystemExit("TARGET_NOT_FOUND_NO_CHANGE")

if "if dataset_name == \"turbidity\":" in s:
    raise SystemExit("TURBIDITY_BRANCH_ALREADY_EXISTS_NO_CHANGE")

p.write_text(s.replace(marker, branch + marker, 1), encoding="utf-8")

print("SARGAWATCH_RESULT=TURBIDITY_POINT_BRANCH_ADDED")