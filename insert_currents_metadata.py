from pathlib import Path

path = Path(r".\python\process_currents.py")
text = path.read_text(encoding="utf-8")

marker = "# ==========================================================\n# ADD PROVENANCE"

block = """# ==========================================================
# REQUIRED PROVENANCE AND SCIENTIFIC SAFETY METADATA
# ==========================================================

processed.attrs["source_dataset_id"] = "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m"
processed.attrs["source_file"] = "indian_ocean_currents_latest.nc"
processed.attrs["source_variable"] = "uo, vo"

processed.attrs["interpolation_used"] = "no"
processed.attrs["imputation_used"] = "no"
processed.attrs["spatial_averaging_used"] = "no"
processed.attrs["resampling_used"] = "no"
processed.attrs["synthetic_data_used"] = "no"
processed.attrs["coordinate_modification"] = "no"
processed.attrs["label_modification"] = "no"

if selected_time is not None:
    source_time_raw = float(np.asarray(uo["time"].values).reshape(-1)[0])
    processed["source_time"] = xr.DataArray(source_time_raw)
    processed["source_time"].attrs["units"] = "hours since 1950-01-01"
    processed["source_time"].attrs["calendar"] = "gregorian"
    processed["source_time"].attrs["source"] = "actual Copernicus observation time"
    processed["source_time"].attrs["provenance"] = "Copied from input time coordinate; no date fabricated or modified."


"""

if marker not in text:
    raise SystemExit("ERROR: marker not found")

if "source_dataset_id" in text:
    raise SystemExit("ERROR: metadata already exists")

text = text.replace(marker, block + marker, 1)
path.write_text(text, encoding="utf-8")

print("METADATA_INSERTION_COMPLETE")
