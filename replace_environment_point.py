from pathlib import Path

path = Path(r".\python\api.py")
text = path.read_text(encoding="utf-8")

start = text.index('@app.get("/environment/{dataset_name}/point")')
end = text.index("# ==========================================================", start)

old_function = text[start:end]

new_function = r'''@app.get("/environment/{dataset_name}/point")
def environment_point(
    dataset_name: str,
    latitude: float,
    longitude: float,
    date: str | None = None
):

    if dataset_name not in ENVIRONMENTAL_FILES:

        raise HTTPException(
            status_code=404,
            detail=f"Unknown environmental dataset: {dataset_name}"
        )

    # STEP 43.7: validate requested date format
    requested_date = validate_requested_date(date)

    try:

        filepath = get_environmental_file(
            dataset_name
        )

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )

    config = ENVIRONMENTAL_FILES[
        dataset_name
    ]

    try:

        # --------------------------------------------------
        # CHLOROPHYLL CSV
        # --------------------------------------------------

        if config["format"] == "csv":

            if requested_date is not None:
                raise HTTPException(
                    status_code=404,
                    detail="No source-backed observation date is available for dataset 'chlorophyll'. Date filtering cannot be performed safely."
                )

            df = pd.read_csv(filepath)

            if (
                "latitude" not in df.columns
                or
                "longitude" not in df.columns
            ):

                raise HTTPException(
                    status_code=500,
                    detail="Dataset does not contain latitude/longitude"
                )

            distances = (
                (df["latitude"] - latitude) ** 2
                +
                (df["longitude"] - longitude) ** 2
            )

            index = distances.idxmin()

            row = df.loc[index]

            result = {}

            for column in df.columns:

                value = row[column]

                if pd.isna(value):

                    result[column] = None

                else:

                    result[column] = (
                        value.item()
                        if hasattr(value, "item")
                        else value
                    )

            return {
                "status": "success",
                "dataset": dataset_name,
                "selection": "nearest_actual_source_point",
                "interpolation": False,
                "requested_latitude": latitude,
                "requested_longitude": longitude,
                "actual_latitude": float(row["latitude"]),
                "actual_longitude": float(row["longitude"]),
                "result": result
            }


        # --------------------------------------------------
        # TURBIDITY FLATTENED SOURCE POINTS
        # --------------------------------------------------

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

                # Search the complete actual source-backed turbidity dataset.
                # No hard-coded date or fixed row range is used.
                search_start = 0
                search_end = total

                for start_index in range(
                    search_start,
                    search_end,
                    chunk_size
                ):

                    end_index = min(
                        start_index + chunk_size,
                        search_end
                    )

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

                        candidate_lats = lats[
                            local_indices
                        ]

                        candidate_lons = lons[
                            local_indices
                        ]

                    else:

                        local_indices = np.arange(
                            end_index - start_index
                        )

                        candidate_lats = lats
                        candidate_lons = lons

                    distances = (
                        (candidate_lats - latitude) ** 2
                        +
                        (candidate_lons - longitude) ** 2
                    )

                    local_best = int(
                        np.argmin(distances)
                    )

                    distance = float(
                        distances[local_best]
                    )

                    actual_index = (
                        start_index
                        +
                        int(
                            local_indices[local_best]
                        )
                    )

                    if (
                        best_distance is None
                        or
                        distance < best_distance
                    ):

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

                    if isinstance(value, bytes):

                        return value.decode(
                            "utf-8",
                            errors="replace"
                        ).rstrip("\x00").strip()

                    if isinstance(value, np.ndarray):

                        if value.dtype.kind == "S":

                            parts = value.reshape(-1).tolist()

                            return b"".join(
                                part
                                for part in parts
                                if isinstance(part, bytes)
                            ).decode(
                                "utf-8",
                                errors="replace"
                            ).rstrip("\x00").strip()

                        if value.dtype.kind == "U":

                            return "".join(
                                value.reshape(-1).tolist()
                            ).rstrip("\x00").strip()

                        if value.size == 1:

                            value = value.reshape(-1)[0]

                    if hasattr(value, "item"):

                        value = value.item()

                    if isinstance(value, bytes):

                        return value.decode(
                            "utf-8",
                            errors="replace"
                        ).rstrip("\x00").strip()

                    if isinstance(value, float) and not np.isfinite(value):

                        return None

                    return value

                actual_latitude = float(
                    lat_var[best_index]
                )

                actual_longitude = float(
                    lon_var[best_index]
                )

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


        # --------------------------------------------------
        # NETCDF
        # --------------------------------------------------

        with xr.open_dataset(
            filepath,
            decode_times=False
        ) as ds:

            # --------------------------------------------------
            # STEP 43.7: EXACT OBSERVATION-DATE MATCHING
            # --------------------------------------------------

            observation_date = get_environmental_observation_date(
                dataset_name,
                ds
            )

            if requested_date is not None:

                if observation_date is None:

                    raise HTTPException(
                        status_code=404,
                        detail=(
                            f"No source-backed observation date is available "
                            f"for dataset '{dataset_name}'. "
                            f"Date filtering cannot be performed safely."
                        )
                    )

                if not date_matches_observation(
                    requested_date,
                    observation_date
                ):

                    raise HTTPException(
                        status_code=404,
                        detail=(
                            f"No observation available for dataset "
                            f"'{dataset_name}' on requested date "
                            f"'{requested_date}'. "
                            f"Available observation date: "
                            f"'{str(observation_date)[:10]}'."
                        )
                    )

            if (
                "latitude" not in ds.variables
                or
                "longitude" not in ds.variables
            ):

                raise HTTPException(
                    status_code=500,
                    detail="Dataset does not contain latitude/longitude"
                )

            lat_values = np.asarray(
                ds["latitude"].values
            )

            lon_values = np.asarray(
                ds["longitude"].values
            )

            lat_index = int(
                np.abs(
                    lat_values - latitude
                ).argmin()
            )

            lon_index = int(
                np.abs(
                    lon_values - longitude
                ).argmin()
            )

            actual_latitude = float(
                lat_values[lat_index]
            )

            actual_longitude = float(
                lon_values[lon_index]
            )

            result = {}

            for variable in config["variables"]:

                if variable not in ds.variables:
                    continue

                data = ds[variable]

                try:

                    # Resolve the actual dimensions used by the source
                    # latitude and longitude coordinate variables.
                    latitude_dim = ds["latitude"].dims[0]
                    longitude_dim = ds["longitude"].dims[0]

                    if variable == "latitude":

                        value = data.isel(
                            {latitude_dim: lat_index}
                        ).values

                    elif variable == "longitude":

                        value = data.isel(
                            {longitude_dim: lon_index}
                        ).values

                    elif (
                        latitude_dim in data.dims
                        and
                        longitude_dim in data.dims
                    ):

                        value = data.isel(
                            {
                                latitude_dim: lat_index,
                                longitude_dim: lon_index
                            }
                        ).values

                    else:

                        value = data.values

                    value = np.asarray(value)

                    if value.size == 1:

                        scalar = value.reshape(-1)[0]

                        # Preserve source missing/non-finite values as JSON null.
                        # This changes only the API representation.
                        if pd.isna(scalar):

                            result[variable] = None

                        elif (
                            isinstance(
                                scalar,
                                (float, np.floating)
                            )
                            and
                            not np.isfinite(scalar)
                        ):

                            result[variable] = None

                        else:

                            if isinstance(
                                scalar,
                                np.datetime64
                            ):

                                result[variable] = (
                                    pd.Timestamp(
                                        scalar
                                    ).isoformat()
                                )

                            elif variable == "source_time":

                                # source_time is stored in the NetCDF
                                # using CF time units. Because this endpoint
                                # intentionally opens the dataset with
                                # decode_times=False, decode the original
                                # source-backed value here for JSON output.
                                #
                                # This does not modify the dataset.
                                # No interpolation, imputation, resampling,
                                # or fabricated date is performed.

                                time_units = data.attrs.get(
                                    "units"
                                )

                                time_calendar = data.attrs.get(
                                    "calendar",
                                    "standard"
                                )

                                if time_units:

                                    decoded = (
                                        xr.coding.times.decode_cf_datetime(
                                            np.asarray([scalar]),
                                            units=time_units,
                                            calendar=time_calendar
                                        )
                                    )

                                    decoded_value = (
                                        np.asarray(decoded)
                                        .reshape(-1)[0]
                                    )

                                    result[variable] = (
                                        pd.Timestamp(
                                            decoded_value
                                        ).isoformat()
                                    )

                                else:

                                    result[variable] = (
                                        scalar.item()
                                        if hasattr(
                                            scalar,
                                            "item"
                                        )
                                        else scalar
                                    )

                            else:

                                result[variable] = (
                                    scalar.item()
                                    if hasattr(
                                        scalar,
                                        "item"
                                    )
                                    else scalar
                                )

                    else:

                        # Preserve source missing/non-finite values as JSON null.
                        # No imputation or dataset modification is performed.

                        safe_values = []

                        for item in value.reshape(-1):

                            if pd.isna(item):

                                safe_values.append(None)

                            elif (
                                isinstance(
                                    item,
                                    (float, np.floating)
                                )
                                and
                                not np.isfinite(item)
                            ):

                                safe_values.append(None)

                            else:

                                safe_values.append(
                                    item.item()
                                    if hasattr(
                                        item,
                                        "item"
                                    )
                                    else item
                                )

                        result[variable] = safe_values

                except Exception as exc:

                    result[variable] = {
                        "error": str(exc)
                    }

            return {

                "status": "success",

                "dataset": dataset_name,

                "selection": "nearest_actual_source_point",

                "interpolation": False,

                "requested_latitude": latitude,

                "requested_longitude": longitude,

                "actual_latitude": actual_latitude,

                "actual_longitude": actual_longitude,

                "latitude_index": lat_index,

                "longitude_index": lon_index,

                "observation_date":
                    get_environmental_observation_date(
                        dataset_name,
                        ds
                    ),

                "result": result
            }

    except HTTPException:

        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )


'''

path.write_text(
    text[:start] + new_function + text[end:],
    encoding="utf-8"
)

print("SUCCESS: environment_point function replaced.")
