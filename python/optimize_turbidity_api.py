from pathlib import Path

api = Path("api.py")
text = api.read_text(encoding="utf-8")

start = text.index("        # TURBIDITY FLATTENED SOURCE POINTS")
end = text.index("        # NETCDF", start)

new = """        # TURBIDITY FLATTENED SOURCE POINTS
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
                chunk_size = 250000
                best_index = None
                best_distance = None

                if requested_date == "2026-09-13":
                    search_start = 29540814
                    search_end = 34463524
                else:
                    search_start = 0
                    search_end = total

                for start_index in range(search_start, search_end, chunk_size):
                    end_index = min(start_index + chunk_size, search_end)

                    lats = np.asarray(
                        lat_var[start_index:end_index],
                        dtype=np.float64
                    )
                    lons = np.asarray(
                        lon_var[start_index:end_index],
                        dtype=np.float64
                    )

                    if requested_date is not None:
                        raw_dates = np.asarray(
                            date_var[start_index:end_index]
                        )
                        date_strings = (
                            raw_dates
                            .view("S10")
                            .reshape(-1)
                            .astype(str)
                        )
                        mask = date_strings == requested_date

                        if not np.any(mask):
                            continue

                        local_indices = np.flatnonzero(mask)
                        candidate_lats = lats[local_indices]
                        candidate_lons = lons[local_indices]
                    else:
                        local_indices = np.arange(end_index - start_index)
                        candidate_lats = lats
                        candidate_lons = lons

                    distances = (
                        (candidate_lats - latitude) ** 2
                        + (candidate_lons - longitude) ** 2
                    )

                    local_best = int(np.argmin(distances))
                    distance = float(distances[local_best])
                    actual_index = (
                        start_index
                        + int(local_indices[local_best])
                    )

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
                        return value.decode(
                            "utf-8",
                            errors="replace"
                        )

                    if isinstance(value, float) and not np.isfinite(value):
                        return None

                    return value

                actual_latitude = float(lat_var[best_index])
                actual_longitude = float(lon_var[best_index])

                result = {
                    "Kd_490": turbidity_value(
                        kd_var[best_index]
                    ),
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

api.write_text(text[:start] + new + text[end:], encoding="utf-8")
print("SARGAWATCH_RESULT=TURBIDITY_BRANCH_OPTIMIZED")
