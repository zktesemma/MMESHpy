"""
mesh_workflow.py
================
Utilities to automate hydrological-model (MESH) set-up for large domains.

Design rules used throughout
----------------------------
* Anything raster-sized is processed in WINDOWS (never whole-raster in RAM unless unavoidable).
* Anything polygon-sized is VECTORISED (numpy / shapely 2 / pandas) - no iterrows/apply(axis=1).
* Network operations (accumulated area, Strahler order, cycle detection, downstream tracing)
  use iterative, level-by-level array algorithms - no recursion, no O(n^2) look-ups.
* One implementation per task (duplicate helpers/imports were removed).
* Heavy optional dependencies (jenkspy, sklearn, matplotlib, exactextract, rioxarray) are
  imported lazily inside the functions that need them.
"""
from __future__ import annotations

import ast
import csv
import glob
import json
import math
import os
import re
import tempfile
import warnings
from contextlib import ExitStack
from datetime import datetime
from typing import Dict, List, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
pd.set_option('future.no_silent_downcasting', True)

import rasterio
import shapely
import xarray as xr
from osgeo import gdal, ogr, osr
from pyproj import CRS, Geod, Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine, array_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.windows import Window, bounds as window_bounds
from shapely.geometry import MultiPolygon, Polygon, box

gdal.UseExceptions()

__version__ = "2026-12-07.6"


# =============================================================================
# 0. Small shared helpers
# =============================================================================
def _as_gdf(x) -> gpd.GeoDataFrame:
    """GeoDataFrame passthrough, or read from a path."""
    return x if isinstance(x, gpd.GeoDataFrame) else gpd.read_file(x)


def _windows(width: int, height: int, size: int):
    """Row-major block windows."""
    for r in range(0, height, size):
        for c in range(0, width, size):
            yield Window(c, r, min(size, width - c), min(size, height - r))


_DEFAULT_NODATA = {
    "uint8": 255, "uint16": 65535, "int16": -9999, "int32": -9999,
    "uint32": 4294967295, "float32": -9999.0, "float64": -9999.0,
}


def _nodata_for(dtype, nodata=None):
    """Return `nodata` if usable for dtype, otherwise a sensible default."""
    dt = np.dtype(dtype)
    if nodata is not None:
        if dt.kind == "f":
            return nodata
        if not (isinstance(nodata, float) and np.isnan(nodata)):
            info = np.iinfo(dt)
            if info.min <= nodata <= info.max:
                return nodata
    return _DEFAULT_NODATA.get(dt.name, -9999)


def _valid(data: np.ndarray, nodata) -> np.ndarray:
    """Boolean mask of valid cells (handles None / NaN / numeric nodata)."""
    isf = data.dtype.kind == "f"
    if nodata is None:
        return ~np.isnan(data) if isf else np.ones(data.shape, bool)
    if isinstance(nodata, float) and np.isnan(nodata):
        return ~np.isnan(data)
    ok = data != nodata
    return ok & ~np.isnan(data) if isf else ok


def _out_profile(src_profile, **kw):
    p = dict(src_profile)
    p.update(driver="GTiff", compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    p.pop("photometric", None)
    p.update(kw)
    return p


def _burn(gdf, out_path, profile, vals, fill=0, all_touched=False,
          ref_mask_src=None, mask_nodata=None, block_size=2048):
    """
    Window-by-window rasterisation (spatial-index driven) of `gdf` (already in raster CRS)
    into `out_path`. `profile` is a full rasterio profile (transform/width/height/dtype...).
    Returns the number of cells that differ from `fill`.
    """
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
    vals = np.broadcast_to(np.asarray(vals), (len(gdf),)) if np.ndim(vals) == 0 else np.asarray(vals)
    tr = profile["transform"]
    sidx = gdf.sindex
    burned = 0
    with rasterio.open(out_path, "w", **profile) as dst:
        for win in _windows(profile["width"], profile["height"], block_size):
            shape = (int(win.height), int(win.width))
            idx = sidx.query(box(*window_bounds(win, tr)), predicate="intersects")
            if idx.size:
                arr = rasterize(
                    ((gdf.geometry.iloc[i], vals[i]) for i in idx),
                    out_shape=shape, transform=dst.window_transform(win),
                    fill=fill, dtype=profile["dtype"], all_touched=all_touched,
                )
            else:
                arr = np.full(shape, fill, dtype=profile["dtype"])
            if ref_mask_src is not None:
                arr[ref_mask_src.read_masks(1, window=win) == 0] = mask_nodata
            burned += int((arr != fill).sum())
            dst.write(arr, 1, window=win)
    return burned


# =============================================================================
# 1. MESH NetCDF writer
# =============================================================================
def _first_name(container, candidates, what):
    for n in candidates:
        if n in container:
            return n
    raise KeyError(f"{what} not found. Tried {candidates}. Available: {list(container)}")


def extract_mesh_coordinates(xdb):
    """Detect the forcing layout (rotated / regular / subbasin) and normalise coordinates."""
    v = xdb.variables
    if "rlat" in xdb.dims and "rlon" in xdb.dims:
        lon_n = _first_name(v, ("lon", "longitude"), "Longitude")
        lat_n = _first_name(v, ("lat", "latitude"), "Latitude")
        nlat, nlon = xdb.sizes["rlat"], xdb.sizes["rlon"]
        lon = np.asarray(xdb[lon_n], np.float32)
        lat = np.asarray(xdb[lat_n], np.float32)
        if lon.ndim == 1 and lat.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)
        if lon.shape != (nlat, nlon) or lat.shape != (nlat, nlon):
            raise ValueError(f"lon/lat shapes {lon.shape}/{lat.shape} != rotated grid {(nlat, nlon)}")
        rlon = np.asarray(xdb["rlon"]).astype(np.float32)
        rlat = np.asarray(xdb["rlat"]).astype(np.float32)
        # Normalize rlon to 1D
        if rlon.ndim > 1:
            rlon = rlon[0, :] if rlon.shape[0] > 1 else rlon[:, 0]
        # Normalize rlat to 1D
        if rlat.ndim > 1:
            rlat = rlat[:, 0] if rlat.shape[1] > 1 else rlat[0, :]
        if rlon.size != nlon or rlat.size != nlat:
            raise ValueError(
                "rlon/rlat sizes do not match the rotated grid dimensions."
            )
        return dict(grid_type="rotated", dims=("rlat", "rlon"), shape=(nlat, nlon),
                    lon=lon, lat=lat, rlon=rlon, rlat=rlat)

    lat_d = next((d for d in ("lat", "latitude") if d in xdb.dims), None)
    lon_d = next((d for d in ("lon", "longitude") if d in xdb.dims), None)
    if lat_d and lon_d:
        lat = np.asarray(xdb[lat_d], np.float32)
        lon = np.asarray(xdb[lon_d], np.float32)
        return dict(grid_type="regular", dims=(lat_d, lon_d), shape=(lat.size, lon.size),
                    lon_1d=lon, lat_1d=lat)

    if "subbasin" in xdb.dims:
        lon_n = _first_name(v, ("Longitude", "lon", "longitude"), "Longitude")
        lat_n = _first_name(v, ("Latitude", "lat", "latitude"), "Latitude")
        lon = np.asarray(xdb[lon_n], np.float32).ravel()
        lat = np.asarray(xdb[lat_n], np.float32).ravel()
        if not (len(lon) == len(lat) == xdb.sizes["subbasin"]):
            raise ValueError("Longitude/latitude size does not match the number of subbasins.")
        return dict(grid_type="subbasin", dims=("subbasin",), shape=(len(lon),), lon=lon, lat=lat)

    raise ValueError("Unsupported forcing layout")


def convert_to_list(value):
    """Scalar / list / tuple / array / string-repr -> list."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return np.asarray(value).tolist()
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
        return list(parsed) if isinstance(parsed, (list, tuple, np.ndarray)) else [parsed]
    return [value]


def reshape_grid(values, shape, dtype="float32"):
    """Cast to dtype, replace NaN/inf by -9999 and reshape to the grid."""
    arr = np.asarray(values)
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        arr = np.where(pd.isna(arr), 0, arr).astype(dtype)
    elif np.issubdtype(dtype, np.floating):
        arr = np.nan_to_num(np.asarray(arr, dtype=dtype), nan=-9999.0, posinf=-9999.0, neginf=-9999.0)
    else:
        raise TypeError(f"Unsupported dtype: {dtype}")
    if arr.size != int(np.prod(shape)):
        raise ValueError(f"Size mismatch: {arr.size} vs {int(np.prod(shape))}")
    return arr.reshape(shape)


def reshape_layers(values, shape, layers_last=False):
    """
    Multi-layer variable (one list per cell) -> array.
    layers_last False: (layers, *shape) | True: (*shape, layers). Returns (array, nlayers).
    """
    rows = [convert_to_list(v) for v in values]
    nlayers = max(1, max((len(r) for r in rows), default=0))
    arr = None
    if (len(rows) > 0 and len({len(r) for r in rows}) == 1 and len(rows[0]) > 0):    # fast path: uniform length   
        try:
            arr = np.nan_to_num(np.asarray(rows, dtype=np.float32), nan=-9999.0)
        except (TypeError, ValueError):
            arr = None
    if arr is None:
        arr = np.full((len(rows), nlayers), -9999.0, np.float32)
        for i, r in enumerate(rows):
            if r:
                a = pd.to_numeric(pd.Series(r), errors="coerce").to_numpy(np.float32)
                arr[i, :len(a)] = np.nan_to_num(a, nan=-9999.0)
    if layers_last:
        return arr.reshape(tuple(shape) + (nlayers,)), nlayers
    return arr.T.reshape((nlayers,) + tuple(shape)), nlayers


_VAR_ATTRS = {
    # drainage database
    "Rank": ("Element ID", "1"), "Next": ("Receiving ID", "1"), "DA": ("Drainage Area", "km**2"),
    "Bankfull": ("Bankfull Capacity", "m**2"), "ChnlSlope": ("Channel Slope", "m m**-1"),
    "Elev": ("River Invert Elevation", "m"), "ChnlLength": ("Channel Length", "m"),
    "IAK": ("River class", "1"), "IntSlope": ("Internal Slope", "m m**-1"),
    "Chnl": ("Channel Density", "1"), "Reach": ("Reservoir ID", "1"), "GridArea": ("Surface Area", "m**2"),
    "GRU": ("GRU Fraction", "1"), "BkfWidth": ("channel bankful width", "m"),
    "BkfDepth": ("channel bankful depth", "m"), "Ch_n": ("channel manning n coefficient", "-"),
    "sideSlope": ("channel side slope", "-"),
    # parameters
    "xslp": ("Average Slope", "m m-1"), "dd": ("Average Drainage Density", "m m-2"),
    "sdep": ("Depth to Bedrock", "m"), "immesh": ("Mountain MESH flag", "integer"),
    "iwf": ("WatROF-PDMROF flag", "integer"), "nneigh": ("Number of valid neighboring points", "integer"),
    "clay": ("Clay Content", "%"), "sand": ("Sand Content", "%"), "orgm": ("Organic Matter Content", "%"),
    "elevation": ("GRU elevation", "m"), "slope": ("GRU slope", "degree"), "aspect": ("GRU aspect", "degree"),
    "delta": ("GRU elevation difference", "m"), "curvature": ("GRU curvature", "-"),
    "skyviewfactor": ("GRU skyviewfactor", "-"),
    "aregcoef": ("Inverse-elevation covariance coefficient", "m^-2"),
    "bregcoef": ("Elevation-bias correction coefficient", "m^-1"),
    "neighboridx": ("Indices of neighboring points", "index"),
    "distweight": ("Distance-decay weights assigned to each neighboring point", "-"),
    "elevweight": ("Elevation-weighted regression weights", "m"),
    "zsnl": ("Minimum snow depth for 100% ground cover", "m"),
    "zpls": ("Maximum liquid water depth on snow-covered ground", "m"),
    "zplg": ("Maximum liquid water depth on snow-free ground", "m"),
    "pwr": ("Exponent on the lower zone storage", "-"), "flz": ("Lower zone function", "-"),
    "r2n": ("Channel Manning's n", "-"), "r1n": ("Overbank Manning's n", "-"),
    "mndr": ("Meander factor", "-"), "widep": ("Channel width to depth ratio", "-"),
    "aa2": ("Bankfull/drainage area relationship intercept", "-"),
    "aa3": ("Bankfull/drainage area relationship coefficient", "-"),
    "aa4": ("Bankfull/drainage area relationship exponent", "-"),
    "CMAX": ("Maximum storage capacity", "m"), "CMIN": ("Minimum storage capacity", "m"),
    "B": ("Shape factor", "-"), "K1": ("Time constant for the first linear reservoir", "hr"),
    "K2": ("Time constant for the second linear reservoir", "hr"),
    "fetch": ("Distance of unobstructed wind flow", "m"), "ht": ("Vegetation height", "-"),
    "n_s": ("Vegetation number density", "count m-2"), "a_s": ("Vegetation diameter", "m**2"),
    "distrib": ("Snow distribution factor", "-"),
    "irflg": ("Irrigation", "integer"), "irt1": ("Start hour in day for irrigation", "hour"),
    "irt2": ("Stop hour in day for irrigation", "hour"),
    "irijday1": ("Julian day annual start of irrigation", "day"),
    "irijday2": ("Julian day annual end of irrigation", "day"),
    "irignd": ("Number of soil layers in irrigated GRUs", "1"),
    "irthlmin": ("Field capacity fraction for irrigation demand", "-"),
}
_DRAIN_INT = ["Rank", "Next", "IAK", "Chnl", "Reach"]
_DRAIN_FLOAT = ["DA", "Bankfull", "ChnlSlope", "Elev", "ChnlLength", "IntSlope", "GridArea",
                "BkfWidth", "BkfDepth", "Ch_n", "sideSlope"]
_PARAM_FLOAT = ["sdep", "xslp", "dd", "zsnl", "zpls", "zplg", "pwr", "flz", "r2n", "r1n", "mndr", "widep",
                "aa2", "aa3", "aa4", "fetch", "ht", "n_s", "a_s", "distrib", "irt1", "irt2", "irijday1",
                "irijday2", "irthlmin", "aregcoef", "bregcoef", "CMAX", "CMIN", "B", "K1", "K2"]
_PARAM_INT = ["iwf", "immesh", "nneigh", "irflg", "irignd"]
# variable -> (layer dimension, dtype)
_PARAM_LAYERED = {
    "clay": ("nsol", np.float32), "sand": ("nsol", np.float32), "orgm": ("nsol", np.float32),
    "neighboridx": ("nknn", np.int32), "distweight": ("nknn", np.float32), "elevweight": ("nknn", np.float32),
    "elevation": ("ngru", np.float32), "slope": ("ngru", np.float32), "aspect": ("ngru", np.float32),
    "delta": ("ngru", np.float32), "curvature": ("ngru", np.float32), "skyviewfactor": ("ngru", np.float32),
}


def _add_layered(db, name, values, shape, dims_out, layer_dim, layers_last, dtype):
    arr, n = reshape_layers(values, shape, layers_last)
    dims = tuple(dims_out) + (layer_dim,) if layers_last else (layer_dim,) + tuple(dims_out)
    db[name] = (dims, arr.astype(dtype, copy=False))
    return n


def write_mesh_nc(gdf, input_nc_path, output_nc_path, mode="drainage", gru_column="GRU0",
                  lon_col=None, lat_col=None, sort_by=None, ascending=True,
                  layers_last=False, gru_names=None, landuse_attrs=None):
    """
    Write a MESH drainage-database or parameter NetCDF on the grid of `input_nc_path`
    (regular lat/lon, rotated lat/lon, or 1-D 'subbasin').

    NOTE: for grid layouts the dataframe row order must equal the row-major flattening of
    the grid (ID_s order from `nc_to_easymore_polygons`). Sorting by 'Rank' is only valid
    when Rank follows that order. (lon_col/lat_col are accepted for backward compatibility.)
    """
    if mode not in ("drainage", "parameter"):
        raise ValueError("mode must be 'drainage' or 'parameter'")
    if not isinstance(layers_last, (bool, np.bool_)):
        raise TypeError("layers_last must be True or False.")
        
    gdf = gdf.copy()
    if sort_by is not None:
        sort_by = [sort_by] if isinstance(sort_by, str) else list(sort_by)
        missing = [c for c in sort_by if c not in gdf.columns]
        if missing:
            raise ValueError(f"Sorting columns not found: {missing}")
        gdf = gdf.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
        print(f"Sorted dataframe by {sort_by}")
        if ("Rank" in gdf.columns and "Rank" in sort_by):
            # Check increasing Rank order
            if not gdf["Rank"].is_monotonic_increasing:
                raise ValueError("Rank sorting failed. Rank is not increasing.")
            # Check duplicate Rank values
            if gdf["Rank"].duplicated().any():
                duplicates = (gdf.loc[gdf["Rank"].duplicated(), "Rank"].tolist())
                raise ValueError(f"Duplicate Rank values found: {duplicates}")
            # Check Rank sequence
            expected_rank = np.arange(1, len(gdf) + 1)
            if not np.array_equal(gdf["Rank"].values, expected_rank):
                warnings.warn("Rank is sorted but contains gaps or does not start at 1.")
    # ------------------------------------------------------ coordinate-column detection
    if lon_col is None:
        for c in ["lon", "longitude", "lon_s"]:
            if c in gdf.columns:
                lon_col = c
                break
    if lat_col is None:
        for c in ["lat", "latitude", "lat_s"]:
            if c in gdf.columns:
                lat_col = c
                break

    gdf = gdf.rename(columns={"skyviewfac": "skyviewfactor"})

    # ------------------------------------------------------------------ grid
    with xr.open_dataset(input_nc_path) as xdb:
        grid = extract_mesh_coordinates(xdb)
        rot_attrs = dict(xdb["rotated_pole"].attrs) if (grid["grid_type"] == "rotated"
                                                        and "rotated_pole" in xdb.variables) else None
    gt, shape = grid["grid_type"], grid["shape"]
    ncells = int(np.prod(shape))
    print(f"Grid: {gt} | Shape: {shape} | Cells: {ncells}")
    if len(gdf) != ncells:
        raise ValueError(f"Size mismatch: {len(gdf)} vs {ncells}")

    if gt == "subbasin":
        dims_out = ("subbasin",)
        coords = {"subbasin": ("subbasin", np.arange(1, ncells + 1, dtype="int32")),
                  "lon": ("subbasin", grid["lon"]), "lat": ("subbasin", grid["lat"])}
    elif gt == "regular":
        la, lo = grid["dims"]
        dims_out = (la, lo)
        if dims_out == ("lat", "lon"):      # 2-D 'lon'/'lat' cannot share a name with their own dimension
            coords = {"lat": ("lat", grid["lat_1d"]), "lon": ("lon", grid["lon_1d"])}
        else:
            lon2d, lat2d = np.meshgrid(grid["lon_1d"], grid["lat_1d"])
            coords = {"lon": (dims_out, lon2d), "lat": (dims_out, lat2d),
                      "lon_1d": ((lo,), grid["lon_1d"]), "lat_1d": ((la,), grid["lat_1d"])}
    else:  # rotated
        dims_out = grid["dims"]
        coords = {"lon": (dims_out, grid["lon"]), "lat": (dims_out, grid["lat"]),
                  "rlon": (("rlon",), grid["rlon"]), "rlat": (("rlat",), grid["rlat"])}
    db = xr.Dataset(coords=coords)

    crs_name = "crs"
    if gt == "rotated":
        crs_attrs = rot_attrs or {"grid_mapping_name": "rotated_latitude_longitude", "earth_radius": 6371220.0}
    else:
        crs_attrs = {"grid_mapping_name": "latitude_longitude", "earth_radius": 6371220.0,
                     "longitude_of_prime_meridian": 0.0, "semi_major_axis": 6371220.0,
                     "inverse_flattening": 0.0}
    db[crs_name] = xr.DataArray(np.int32(1), attrs=crs_attrs)

    db["lon"].attrs = {"standard_name": "longitude", "long_name": "longitude",
                       "units": "degrees_east", "grid_mapping": crs_name}
    db["lat"].attrs = {"standard_name": "latitude", "long_name": "latitude",
                       "units": "degrees_north", "grid_mapping": crs_name}
    if "rlon" in db.coords:
        db["rlon"].attrs = {"standard_name": "grid_longitude", "long_name": "rotated longitude", "units": "degrees"}
        db["rlat"].attrs = {"standard_name": "grid_latitude", "long_name": "rotated latitude", "units": "degrees"}

    # ------------------------------------------------------------------ variables
    if mode == "drainage":
        if gru_column not in gdf.columns:
            raise ValueError(f"{gru_column} not found")
        gdf[gru_column] = gdf[gru_column].apply(convert_to_list)
        if gru_names is not None:
            bad = [i for i, v in enumerate(gdf[gru_column]) if len(v) != len(gru_names)]
            if bad:
                raise ValueError(f"GRU layer count != {len(gru_names)} supplied names in {len(bad)} cells "
                                 f"(first rows: {bad[:10]})")
        n_gru = _add_layered(db, "GRU", gdf[gru_column], shape, dims_out, "NGRU", layers_last, np.float32)
        if gru_names is not None:
            if len(gru_names) != n_gru:
                raise ValueError(f"{len(gru_names)} GRU names vs {n_gru} GRU layers")
            db["LandUse"] = (("NGRU",), np.asarray([str(n) for n in gru_names], dtype=str))
            db["LandUse"].attrs.update(landuse_attrs or {
                "long_name": "GRU land-use classification names",
                "description": "Land-use names corresponding to the GRU dimension indices."})
        for var in _DRAIN_INT:
            if var in gdf.columns:
                db[var] = (dims_out, reshape_grid(gdf[var], shape, "int32"))
        for var in _DRAIN_FLOAT:
            if var in gdf.columns:
                db[var] = (dims_out, reshape_grid(gdf[var], shape, "float32"))
    else:
        for var in _PARAM_FLOAT:
            if var in gdf.columns:
                db[var] = (dims_out, reshape_grid(gdf[var], shape, "float32"))
        for var in _PARAM_INT:
            if var in gdf.columns:
                db[var] = (dims_out, reshape_grid(gdf[var], shape, "int32"))
        for var, (ldim, dt) in _PARAM_LAYERED.items():
            if var in gdf.columns:
                _add_layered(db, var, gdf[var], shape, dims_out, ldim, layers_last, dt)

    for var in db.data_vars:
        if var in _VAR_ATTRS:
            lname, units = _VAR_ATTRS[var]
            db[var].attrs.update({"standard_name": var, "long_name": lname,
                                  "units": units, "grid_mapping": crs_name})

    encoding = {}
    for var in db.data_vars:
        if var == crs_name:
            continue
        k = db[var].dtype.kind
        if k == "f":
            encoding[var] = {"_FillValue": np.float32(-9999)}
        elif k == "i":
            encoding[var] = {"_FillValue": np.int32(-9999)}

    db.to_netcdf(output_nc_path, mode="w", format="NETCDF4", engine="netcdf4", encoding=encoding)
    db.load()
    print(f"✓ NetCDF created: {output_nc_path}")
    return db


# =============================================================================
# 2. Forcing grid -> polygons (EASYMORE logic, vectorised)
# =============================================================================
def expand_matrix(lat, lon, resolution=None):
    """
    Expand a 2-D latitude/longitude matrix by one grid cell on each side.

    Matches the expansion behavior used by EASYMORE:
    - regular 2-D grids use linear extrapolation;
    - one-row grids use the supplied grid resolution;
    - one-column grids use the supplied grid resolution;
    - one-grid grids use the supplied grid resolution.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)

    if lat.ndim != 2 or lon.ndim != 2:
        raise ValueError("lat and lon must be 2-D arrays")
    if lat.shape != lon.shape:
        raise ValueError("lat and lon must have matching shapes")
    if lat.size == 0:
        raise ValueError("lat and lon cannot be empty")

    m, n = lat.shape

    if (m == 1 or n == 1) and resolution is None:
        raise ValueError(
            "resolution/source_nc_resolution is required for a grid "
            "having only one row or only one column"
        )

    if resolution is not None:
        if not np.isscalar(resolution):
            raise ValueError("resolution must be a scalar")
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be positive and finite")

    if m == 1 and n == 1:
        # Same arrangement used by EASYMORE for a single grid cell.
        expanded_lat = np.full((3, 3), lat[0, 0], dtype=float)
        expanded_lon = np.full((3, 3), lon[0, 0], dtype=float)

        expanded_lat += np.array([
            [resolution, resolution, resolution],
            [0.0, 0.0, 0.0],
            [-resolution, -resolution, -resolution],
        ])

        expanded_lon += np.array([
            [-resolution, 0.0, resolution],
            [-resolution, 0.0, resolution],
            [-resolution, 0.0, resolution],
        ])

        return expanded_lat, expanded_lon

    expanded_lat = np.zeros((m + 2, n + 2), dtype=float)
    expanded_lon = np.zeros((m + 2, n + 2), dtype=float)

    expanded_lat[1:-1, 1:-1] = lat
    expanded_lon[1:-1, 1:-1] = lon

    if m == 1:
        lon_diff = np.diff(lon.ravel())

        if np.all(lon_diff > 0):
            lon_ascending = True
        elif np.all(lon_diff < 0):
            lon_ascending = False
        else:
            raise ValueError(
                "Cannot determine whether longitude is ascending or descending"
            )

        # Latitudinal expansion for a one-row grid.
        expanded_lat[1, 0] = expanded_lat[1, 1]
        expanded_lat[1, -1] = expanded_lat[1, -2]
        expanded_lat[0, :] = expanded_lat[1, :]
        expanded_lat[-1, :] = expanded_lat[1, :]
        expanded_lat[0, :] = expanded_lat[0, :] + resolution
        expanded_lat[-1, :] = expanded_lat[-1, :] - resolution

        # Longitudinal expansion for a one-row grid.
        expanded_lon[0, :] = expanded_lon[1, :]
        expanded_lon[-1, :] = expanded_lon[1, :]
        expanded_lon[:, 0] = expanded_lon[:, 1]
        expanded_lon[:, -1] = expanded_lon[:, -2]

        if lon_ascending:
            expanded_lon[:, 0] -= resolution
            expanded_lon[:, -1] += resolution
        else:
            expanded_lon[:, 0] += resolution
            expanded_lon[:, -1] -= resolution

        return expanded_lat, expanded_lon

    if n == 1:
        lat_diff = np.diff(lat.ravel())

        if np.all(lat_diff > 0):
            lat_ascending = True
        elif np.all(lat_diff < 0):
            lat_ascending = False
        else:
            raise ValueError(
                "Cannot determine whether latitude is ascending or descending"
            )

        # Latitudinal expansion for a one-column grid.
        expanded_lat[0, 1] = expanded_lat[1, 1]
        expanded_lat[-1, 1] = expanded_lat[-2, 1]
        expanded_lat[:, 0] = expanded_lat[:, 1]
        expanded_lat[:, -1] = expanded_lat[:, 1]

        if lat_ascending:
            expanded_lat[0, :] -= resolution
            expanded_lat[-1, :] += resolution
        else:
            expanded_lat[0, :] += resolution
            expanded_lat[-1, :] -= resolution

        # Longitudinal expansion for a one-column grid.
        expanded_lon[0, 1] = expanded_lon[1, 1]
        expanded_lon[-1, 1] = expanded_lon[-2, 1]
        expanded_lon[:, 0] = expanded_lon[:, 1]
        expanded_lon[:, -1] = expanded_lon[:, 1]
        expanded_lon[:, 0] -= resolution
        expanded_lon[:, -1] += resolution

        return expanded_lat, expanded_lon

    # EASYMORE linear extrapolation for a normal grid.
    expanded_lat[:, 0] = (
        expanded_lat[:, 1]
        + (expanded_lat[:, 1] - expanded_lat[:, 2])
    )
    expanded_lat[:, -1] = (
        expanded_lat[:, -2]
        + (expanded_lat[:, -2] - expanded_lat[:, -3])
    )
    expanded_lat[0, :] = (
        expanded_lat[1, :]
        + (expanded_lat[1, :] - expanded_lat[2, :])
    )
    expanded_lat[-1, :] = (
        expanded_lat[-2, :]
        + (expanded_lat[-2, :] - expanded_lat[-3, :])
    )

    expanded_lon[:, 0] = (
        expanded_lon[:, 1]
        + (expanded_lon[:, 1] - expanded_lon[:, 2])
    )
    expanded_lon[:, -1] = (
        expanded_lon[:, -2]
        + (expanded_lon[:, -2] - expanded_lon[:, -3])
    )
    expanded_lon[0, :] = (
        expanded_lon[1, :]
        + (expanded_lon[1, :] - expanded_lon[2, :])
    )
    expanded_lon[-1, :] = (
        expanded_lon[-2, :]
        + (expanded_lon[-2, :] - expanded_lon[-3, :])
    )

    return expanded_lat, expanded_lon


def normalize_longitude(lon):
    """
    Normalize longitude to EASYMORE-compatible WGS84 bounds [-180, 180].

    Values from 180 through 360 are converted to negative western values.
    """
    lon = np.asarray(lon, dtype=float)

    lon = np.where(lon > 180.0, lon - 360.0, lon)

    while np.any(lon <= -180.0):
        lon = np.where(lon <= -180.0, lon + 360.0, lon)

    while np.any(lon > 180.0):
        lon = np.where(lon > 180.0, lon - 360.0, lon)

    return lon


def lat_lon_shp(lat, lon):
    """
    Create EASYMORE-style octagonal source-grid polygons.

    The vertex order is:
    1. Up
    2. Up-Right
    3. Right
    4. Low-Right
    5. Low
    6. Low-Left
    7. Left
    8. Up-Left
    9. Up again, closing the ring
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)

    if lat.ndim != 2 or lon.ndim != 2:
        raise ValueError("lat and lon must be 2-D")
    if lat.shape != lon.shape:
        raise ValueError("lat and lon must have matching shapes")
    if lat.shape[0] < 3 or lat.shape[1] < 3:
        raise ValueError("Lat/lon arrays must be expanded to at least 3x3")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("Lat/lon arrays contain NaN or infinite values")

    c_lat = lat[1:-1, 1:-1]
    u_lat = lat[:-2, 1:-1]
    d_lat = lat[2:, 1:-1]
    l_lat = lat[1:-1, :-2]
    r_lat = lat[1:-1, 2:]
    ul_lat = lat[:-2, :-2]
    ur_lat = lat[:-2, 2:]
    ll_lat = lat[2:, :-2]
    lr_lat = lat[2:, 2:]

    c_lon = lon[1:-1, 1:-1]
    u_lon = lon[:-2, 1:-1]
    d_lon = lon[2:, 1:-1]
    l_lon = lon[1:-1, :-2]
    r_lon = lon[1:-1, 2:]
    ul_lon = lon[:-2, :-2]
    ur_lon = lon[:-2, 2:]
    ll_lon = lon[2:, :-2]
    lr_lon = lon[2:, 2:]

    lat_vertices = [
        (c_lat + u_lat) / 2,
        (c_lat + u_lat + r_lat + ur_lat) / 4,
        (c_lat + r_lat) / 2,
        (c_lat + d_lat + r_lat + lr_lat) / 4,
        (c_lat + d_lat) / 2,
        (c_lat + d_lat + l_lat + ll_lat) / 4,
        (c_lat + l_lat) / 2,
        (c_lat + u_lat + l_lat + ul_lat) / 4,
    ]

    lon_vertices = [
        (c_lon + u_lon) / 2,
        (c_lon + u_lon + r_lon + ur_lon) / 4,
        (c_lon + r_lon) / 2,
        (c_lon + d_lon + r_lon + lr_lon) / 4,
        (c_lon + d_lon) / 2,
        (c_lon + d_lon + l_lon + ll_lon) / 4,
        (c_lon + l_lon) / 2,
        (c_lon + u_lon + l_lon + ul_lon) / 4,
    ]

    lat_vertices = np.stack(lat_vertices, axis=-1).reshape(-1, 8)
    lon_vertices = np.stack(lon_vertices, axis=-1).reshape(-1, 8)

    geometries = []
    for cell_lon, cell_lat in zip(lon_vertices, lat_vertices):
        ring = list(zip(cell_lon, cell_lat))
        ring.append(ring[0])

        polygon = Polygon(ring)

        if polygon.is_empty:
            raise ValueError("A generated polygon is empty")

        if not polygon.is_valid:
            raise ValueError(
                "A generated polygon is invalid. Check the source grid "
                "for coordinate jumps or antimeridian wrapping."
            )

        geometries.append(polygon)

    center_lat = lat[1:-1, 1:-1].ravel()
    center_lon = lon[1:-1, 1:-1].ravel()

    gdf = gpd.GeoDataFrame(
        {
            "ID_s": np.arange(1, len(geometries) + 1, dtype=np.int64),
            "lat_s": center_lat,
            "lon_s": center_lon,
        },
        geometry=geometries,
        crs="EPSG:4326",
    )

    return gdf


def nc_to_easymore_polygons(
    nc_file,
    lat_var,
    lon_var,
    output_gpkg=None,
    resolution=None,
):
    """
    Reproduce EASYMORE source-polygon creation for regular grids.

    Supported NetCDF coordinate layouts:
    1. lat/lon are both 1-D and are separate dimension axes.
       Example:
           lat(dims=('lat',))
           lon(dims=('lon',))

    2. lat/lon are matching 2-D arrays.
       Example:
           lat(dims=('y', 'x'))
           lon(dims=('y', 'x'))

    Unsupported:
    3. Pairwise 1-D lat/lon station coordinates sharing the same
       station dimension. EASYMORE uses Voronoi polygons for this case.
    """
    if not os.path.isfile(nc_file):
        raise FileNotFoundError(nc_file)

    with xr.open_dataset(nc_file) as ds:
        if lat_var not in ds.variables:
            raise KeyError(
                "Latitude variable {!r} was not found in {}".format(
                    lat_var, nc_file
                )
            )
        if lon_var not in ds.variables:
            raise KeyError(
                "Longitude variable {!r} was not found in {}".format(
                    lon_var, nc_file
                )
            )

        lat_coord = ds[lat_var]
        lon_coord = ds[lon_var]

        lat = np.asarray(lat_coord.values, dtype=float)
        lon = np.asarray(lon_coord.values, dtype=float)
        lat_dims = tuple(lat_coord.dims)
        lon_dims = tuple(lon_coord.dims)

        if lat.ndim == 1 and lon.ndim == 1:
            # EASYMORE case 3: pairwise station coordinates.
            if lat_dims == lon_dims:
                raise ValueError(
                    "The latitude and longitude variables are paired 1-D "
                    "coordinates sharing the same dimension. EASYMORE case 3 "
                    "requires Voronoi/Thiessen polygon creation."
                )

            # EASYMORE case 1: regular separate lat/lon axes.
            lon = normalize_longitude(lon)

            lon_values = lon
            lat_values = lat

            lon_indices = np.argsort(lon_values)
            lon_values = lon_values[lon_indices]

            lon_values_unique, unique_indices = np.unique(
                lon_values,
                return_index=True,
            )
            lon_values = lon_values_unique

            lat_values = np.asarray(lat_values, dtype=float)

            lon, lat = np.meshgrid(lon_values, lat_values)

        elif lat.ndim == 2 and lon.ndim == 2:
            # EASYMORE case 2: rotated or curvilinear lat/lon grids.
            lon = normalize_longitude(lon)

        else:
            raise ValueError(
                "Unsupported coordinate layout: expected separate 1-D "
                "latitude/longitude axes or matching 2-D arrays"
            )

    if lat.shape != lon.shape:
        raise ValueError("lat and lon must have matching shapes")

    if not np.isfinite(lat).all():
        raise ValueError("Latitude contains NaN or infinite values")

    if not np.isfinite(lon).all():
        raise ValueError("Longitude contains NaN or infinite values")

    expanded_lat, expanded_lon = expand_matrix(
        lat,
        lon,
        resolution=resolution,
    )

    gdf = lat_lon_shp(expanded_lat, expanded_lon)

    if output_gpkg:
        output_dir = os.path.dirname(os.path.abspath(output_gpkg))
        os.makedirs(output_dir, exist_ok=True)

        gdf.to_file(
            output_gpkg,
            layer="source_grid",
            driver="GPKG",
        )
    return gdf

# =============================================================================
# 3. Raster masking / vector <-> raster (all windowed)
# =============================================================================
def mask_raster_value_to_nadata(raster_in, mask_values, raster_out, block_size=2048):
    """Set the listed raster values to nodata."""
    with rasterio.open(raster_in) as src:
        nd = _nodata_for(src.dtypes[0], src.nodata)
        with rasterio.open(raster_out, "w", **_out_profile(src.profile, nodata=nd)) as dst:
            for win in _windows(src.width, src.height, block_size):
                d = src.read(1, window=win)
                d[np.isin(d, mask_values)] = nd
                dst.write(d, 1, window=win)


def mask_raster_by_raster(raster_in1, raster_in2, raster_out, block_size=2048):
    """Keep raster1 where raster2 > 0 (and not NaN); nodata elsewhere."""
    with rasterio.open(raster_in1) as a, rasterio.open(raster_in2) as b:
        if (a.height, a.width) != (b.height, b.width):
            raise ValueError("Rasters have different dimensions!")
        nd = _nodata_for(a.dtypes[0], a.nodata)
        with rasterio.open(raster_out, "w", **_out_profile(a.profile, nodata=nd)) as dst:
            for win in _windows(a.width, a.height, block_size):
                d1, d2 = a.read(1, window=win), b.read(1, window=win)
                bad = (d2 <= 0) | np.isnan(d2)
                dst.write(np.where(bad, nd, d1).astype(d1.dtype), 1, window=win)


def convert_raster_to_vector(raster_in, vector_out=None, block_size=4096, positive_only=False):
    """
    Valid (non-nodata) cells -> ONE dissolved polygon layer (column 'value' = 1).
    Uses GDAL polygonize on a binary mask, so it scales to very large rasters.
    positive_only=True also treats cells <= 0 as outside (needed for WhiteboxTools watershed rasters,
    whose background can be 0 instead of nodata).
    """
    with tempfile.TemporaryDirectory() as d:
        bin_path, gpkg = os.path.join(d, "valid.tif"), os.path.join(d, "poly.gpkg")
        with rasterio.open(raster_in) as src:
            prof = _out_profile(src.profile, dtype="uint8", count=1, nodata=0)
            with rasterio.open(bin_path, "w", **prof) as dst:
                for win in _windows(src.width, src.height, block_size):
                    d = src.read(1, window=win)
                    ok = _valid(d, src.nodata)
                    if positive_only:
                        ok &= d > 0
                    dst.write(ok.astype("uint8"), 1, window=win)
        ds = gdal.Open(bin_path)
        band = ds.GetRasterBand(1)
        out = ogr.GetDriverByName("GPKG").CreateDataSource(gpkg)
        srs = osr.SpatialReference(wkt=ds.GetProjection()) if ds.GetProjection() else None
        lyr = out.CreateLayer("poly", srs=srs, geom_type=ogr.wkbPolygon)
        lyr.CreateField(ogr.FieldDefn("value", ogr.OFTInteger))
        gdal.Polygonize(band, band, lyr, 0)          # mask=band -> zero cells are skipped
        lyr = out = band = ds = None
        gdf = gpd.read_file(gpkg).dissolve()
    if vector_out:
        gdf.to_file(vector_out)
    return gdf


def polygon_to_polyline(vector_in, vector_out=None):
    """Polygon exteriors and holes -> LineStrings (vectorised)."""
    gdf = _as_gdf(vector_in)
    lines = gdf.geometry.boundary
    lines = lines[lines.notna() & ~lines.is_empty].explode(index_parts=False)
    out = gpd.GeoDataFrame(geometry=lines.reset_index(drop=True), crs=gdf.crs)
    if vector_out:
        out.to_file(vector_out)
    return out


def rasterize_polyline(vector_in, raster_in, raster_out, block_size=2048):
    """Burn 1 where a line touches a cell (all_touched), 0 elsewhere, on the grid of `raster_in`."""
    gdf = _as_gdf(vector_in)
    with rasterio.open(raster_in) as src:
        if gdf.crs and src.crs and gdf.crs != src.crs:
            gdf = gdf.to_crs(src.crs)
        prof = _out_profile(src.profile, dtype="uint8", count=1, nodata=None)
        _burn(gdf, raster_out, prof, 1, fill=0, all_touched=True, block_size=block_size)
    return raster_out


def rasterize_polygon_byid(vector_in, raster_in, infield, indtype, raster_out, block_size=2048, return_array=True):
    """
    Burn `infield` of each polygon on the grid of `raster_in`. Cells outside the valid
    mask of `raster_in` and cells not covered by any polygon get nodata.
    """
    gdf = _as_gdf(vector_in)
    with rasterio.open(raster_in) as src:
        if gdf.crs and src.crs and gdf.crs != src.crs:
            gdf = gdf.to_crs(src.crs)
        gdf = gdf[gdf[infield].notna()]            # cells without a value (e.g. outside the basin) are not burned
        nd = _nodata_for(indtype, src.nodata)
        prof = _out_profile(src.profile, dtype=indtype, count=1, nodata=nd)
        vals = gdf[infield].to_numpy()
        _burn(gdf, raster_out, prof, vals, fill=nd, ref_mask_src=src, mask_nodata=nd, block_size=block_size)
    if return_array:                         # array (as in the original), nodata cells keep the nodata value
        with rasterio.open(raster_out) as s:
            return s.read(1)
    return raster_out


def mask_by_rasterize_polyline(raster_in1, raster_in2, raster_out, masktype, block_size=2048):
    """
    raster_in1 = rasterised polyline (0/1); raster_in2 = raster to mask.
    masktype 1 -> keep raster2 where raster1 == 0 (cells NOT touched by the polyline)
    masktype 0 -> keep raster2 where raster1 == 1 (cells touched by the polyline)
    """
    with rasterio.open(raster_in1) as a, rasterio.open(raster_in2) as b:
        if (a.height, a.width) != (b.height, b.width):
            raise ValueError("Input rasters must have the same dimensions")
        nd = _nodata_for(b.dtypes[0], b.nodata)
        with rasterio.open(raster_out, "w", **_out_profile(b.profile, nodata=nd)) as dst:
            for win in _windows(b.width, b.height, block_size):
                m, d = a.read(1, window=win), b.read(1, window=win)
                keep = (m == 0) if masktype == 1 else (m == 1)
                dst.write(np.where(keep, d, nd).astype(d.dtype), 1, window=win)
    return raster_out


def rasterize_polygon(input_file, output_file, resolution=30, target_crs="EPSG:3347",
                      block_size=4096, return_array=False):
    """
    Rasterise polygons to a 0/1 uint8 GeoTIFF (written window by window, so the full raster
    never sits in memory). Returns (raster_or_None, width, height, transform);
    the array is only loaded when return_array=True.
    """
    gdf = _as_gdf(input_file)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.empty:
        raise ValueError("Input file contains no valid geometries.")
    gdf = gdf.to_crs(target_crs).explode(index_parts=False)
    minx, miny, maxx, maxy = gdf.total_bounds
    width = int(np.ceil((maxx - minx) / resolution))
    height = int(np.ceil((maxy - miny) / resolution))
    transform = Affine(resolution, 0, minx, 0, -resolution, maxy)
    prof = dict(driver="GTiff", dtype="uint8", count=1, width=width, height=height, crs=target_crs,
                transform=transform, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    # nodata deliberately not set: 0 is a valid value here
    n_in = _burn(gdf, output_file, prof, 1, fill=0, all_touched=False, block_size=block_size)
    print(f"Raster size: {width:,} × {height:,} | Resolution: {resolution} m | CRS: {target_crs}")
    print(f"Inside (1): {n_in:,} | Outside (0): {width * height - n_in:,}")
    raster = None
    if return_array:
        with rasterio.open(output_file) as s:
            raster = s.read(1)
    return raster, width, height, transform


def reclassify_raster(input_path, output_path, reclass_rules=None, one_to_one_rules=None, block_size=2048):
    """
    Reclassify using range/comparison rules and/or one-to-one maps. Output: uint8, nodata 255,
    values capped at 254. Rules are applied in order (later rules win).
    reclass_rules: [(rule, out)], rule = (lo, hi[, 'both'|'none'|'left'|'right']) | '<=5' | '>3' | value
    """
    if not (reclass_rules or one_to_one_rules):
        raise ValueError("At least one of reclass_rules or one_to_one_rules must be provided")
    inc = {"both": (np.greater_equal, np.less_equal), "none": (np.greater, np.less),
           "left": (np.greater_equal, np.less), "right": (np.greater, np.less_equal)}
    ops = (("<=", np.less_equal), (">=", np.greater_equal), ("<", np.less), (">", np.greater))

    def rule_mask(data, rule):
        if isinstance(rule, tuple):
            lo, hi, *rest = rule
            mode = rest[0] if rest else "both"
            if mode not in inc:
                raise ValueError(f"Invalid inclusivity specifier: '{mode}'")
            return inc[mode][0](data, lo) & inc[mode][1](data, hi)
        if isinstance(rule, str):
            r = rule.strip()
            try:
                for sym, fn in ops:
                    if r.startswith(sym):
                        return fn(data, float(r[len(sym):]))
                return data == float(r)
            except ValueError:
                raise ValueError(f"Invalid rule format: '{rule}'")
        return data == rule

    cap = lambda v: int(np.clip(round(v), 0, 254))
    with rasterio.open(input_path) as src:
        prof = _out_profile(src.profile, dtype="uint8", nodata=255)
        with rasterio.open(output_path, "w", **prof) as dst:
            for win in _windows(src.width, src.height, block_size):
                data = src.read(1, window=win)
                valid = _valid(data, src.nodata)
                out = np.full(data.shape, 255, np.uint8)
                for k, v in (one_to_one_rules or {}).items():
                    out[(data == k) & valid] = cap(v)
                for rule, v in (reclass_rules or []):
                    out[rule_mask(data, rule) & valid] = cap(v)
                dst.write(out, 1, window=win)


def get_pixel_size_in_meters(transform, width, height, src_crs, target_crs="EPSG:3857"):
    tr = Transformer.from_crs(src_crs, target_crs, always_xy=True)
    left, bottom, right, top = array_bounds(height, width, transform)
    x1, y1 = tr.transform(left, top)
    x2, y2 = tr.transform(right, bottom)
    return abs(x2 - x1) / width, abs(y2 - y1) / height


def combine_rasters(raster_paths, output_path, combination_rules, default_value=0,
                    nodata_output_value=255, rule_priority=None, target_crs=None, block_size=2048):
    """
    Combine 2-3 categorical rasters on the grid of the finest one using lookup rules
    {(v1, v2[, v3]): out}; a value may be 'ANY' (any valid) or NaN (nodata). Windowed; each
    source is resampled on the fly (nearest) with WarpedVRT.
    """
    if len(raster_paths) not in (2, 3):
        raise ValueError("Function only supports 2 or 3 rasters.")
    info = []
    for p in raster_paths:
        with rasterio.open(p) as s:
            info.append(dict(crs=s.crs, tr=s.transform, w=s.width, h=s.height, nd=s.nodata, prof=s.profile.copy(),
                             px=max(get_pixel_size_in_meters(s.transform, s.width, s.height, s.crs))))
    ref = info[int(np.argmin([i["px"] for i in info]))]
    tcrs = CRS.from_user_input(target_crs) if target_crs else ref["crs"]
    if tcrs == ref["crs"]:
        ttr, tw, th = ref["tr"], ref["w"], ref["h"]
    else:   # grid of the finest raster, reprojected to the requested CRS
        l, b, r, t = array_bounds(ref["h"], ref["w"], ref["tr"])
        ttr, tw, th = calculate_default_transform(ref["crs"], tcrs, ref["w"], ref["h"], l, b, r, t)

    prof = _out_profile(ref["prof"], dtype="uint8", count=1, nodata=nodata_output_value,
                        crs=tcrs, transform=ttr, width=tw, height=th)
    order = rule_priority if rule_priority else list(combination_rules.keys())
    for combo in order:
        if len(combo) != len(raster_paths):
            raise ValueError(f"Rule {combo} length does not match number of rasters.")

    with ExitStack() as stack:
        vrts = []
        for p, i in zip(raster_paths, info):
            s = stack.enter_context(rasterio.open(p))
            nd = i["nd"] if i["nd"] is not None else nodata_output_value
            vrts.append(stack.enter_context(WarpedVRT(
                s, crs=tcrs, transform=ttr, width=tw, height=th, nodata=nd, resampling=Resampling.nearest)))
        dst = stack.enter_context(rasterio.open(output_path, "w", **prof))
        for win in _windows(tw, th, block_size):
            arrs = []
            for v in vrts:
                a = v.read(1, window=win, masked=True)
                m = np.ma.getmaskarray(a)
                arrs.append(np.where(m, nodata_output_value, np.clip(np.nan_to_num(a.data), 0, 254)).astype(np.uint8))
            st = np.stack(arrs)
            nodata_any = (st == nodata_output_value).any(axis=0)
            out = np.full(st.shape[1:], default_value, np.uint8)
            out[nodata_any] = nodata_output_value
            for combo in order:
                m = np.ones(out.shape, bool)
                for i, val in enumerate(combo):
                    if isinstance(val, str) and val == "ANY":
                        m &= st[i] != nodata_output_value
                    elif isinstance(val, float) and np.isnan(val):
                        m &= st[i] == nodata_output_value
                    else:
                        m &= st[i] == val
                out[m] = int(np.clip(round(combination_rules[combo]), 0, 254))
            dst.write(out, 1, window=win)


# ---- Basin clipping (single, scalable implementation) -----------------------
def create_basin_mask(raster_path, shapefile_path, mask_raster, all_touched=True, block_size=4096):
    """Rasterise the basin on the sub-window of `raster_path` that covers it; write metadata JSON."""
    src = gdal.Open(raster_path)
    gt, proj = src.GetGeoTransform(), src.GetProjection()
    ncols, nrows = src.RasterXSize, src.RasterYSize
    src = None
    if gt[2] or gt[4] or gt[5] >= 0:
        raise ValueError("Only north-up, unrotated rasters are supported.")
    gdf = _as_gdf(shapefile_path).to_crs(proj)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = shapely.make_valid(gdf.geometry.to_numpy())
    xmin, ymin, xmax, ymax = gdf.total_bounds
    px_min = max(0, int(math.floor((xmin - gt[0]) / gt[1])))
    px_max = min(ncols, int(math.ceil((xmax - gt[0]) / gt[1])))
    py_min = max(0, int(math.floor((ymax - gt[3]) / gt[5])))
    py_max = min(nrows, int(math.ceil((ymin - gt[3]) / gt[5])))
    win_cols, win_rows = px_max - px_min, py_max - py_min
    if win_cols <= 0 or win_rows <= 0:
        raise ValueError("The basin does not overlap the raster.")
    print(f"Mask size: {win_cols:,} x {win_rows:,}")
    win_gt = (gt[0] + px_min * gt[1], gt[1], 0.0, gt[3] + py_min * gt[5], 0.0, gt[5])
    prof = dict(driver="GTiff", dtype="uint8", count=1, width=win_cols, height=win_rows, crs=proj,
                transform=Affine.from_gdal(*win_gt), compress="deflate", tiled=True,
                blockxsize=256, blockysize=256, BIGTIFF="YES")
    _burn(gdf, mask_raster, prof, 1, fill=0, all_touched=all_touched, block_size=block_size)
    meta_file = os.path.splitext(mask_raster)[0] + ".json"
    with open(meta_file, "w") as f:
        json.dump(dict(px_min=px_min, px_max=px_max, py_min=py_min, py_max=py_max,
                       win_cols=win_cols, win_rows=win_rows), f, indent=4)
    print(f"✅ Mask created: {mask_raster}")
    return meta_file


def clip_raster_with_mask(raster_path, output_raster, mask_raster, shapefile_path=None, create_mask=False,
                          mode=None, memory_limit_gb=None, block_size=8192, compress=True, all_touched=True):
    """
    Clip a (multi-band) raster to a basin using a reusable mask. Always block-wise, so memory
    use is bounded by `block_size` (`mode` / `memory_limit_gb` are accepted for backward
    compatibility and ignored). `compress`: True | False | 'DEFLATE' | 'LZW' | 'NONE'.
    Cells outside the basin get the band nodata (or -9999 float / 0 integer when undefined).
    """
    if create_mask:
        if shapefile_path is None:
            raise ValueError("shapefile_path required when create_mask=True")
        create_basin_mask(raster_path, shapefile_path, mask_raster, all_touched=all_touched)
    if not os.path.exists(mask_raster):
        raise RuntimeError("Mask raster not found.")
    with open(os.path.splitext(mask_raster)[0] + ".json") as f:
        m = json.load(f)
    px_min, py_min, win_cols, win_rows = m["px_min"], m["py_min"], m["win_cols"], m["win_rows"]

    src = gdal.Open(raster_path, gdal.GA_ReadOnly)
    mask_ds = gdal.Open(mask_raster, gdal.GA_ReadOnly)
    gt, proj, nb = src.GetGeoTransform(), src.GetProjection(), src.RasterCount
    b1 = src.GetRasterBand(1)
    is_float = b1.DataType in (gdal.GDT_Float32, gdal.GDT_Float64)

    algo = "DEFLATE" if compress is True else (str(compress).upper() if compress else "NONE")
    co = ["TILED=YES", "BIGTIFF=IF_SAFER"]
    if algo != "NONE":
        co += [f"COMPRESS={algo}"] + ([f"PREDICTOR={3 if is_float else 2}"] if algo in ("DEFLATE", "LZW") else [])
    if os.path.exists(output_raster):
        os.remove(output_raster)
    out = gdal.GetDriverByName("GTiff").Create(output_raster, win_cols, win_rows, nb, b1.DataType, options=co)
    out.SetProjection(proj)
    out.SetGeoTransform((gt[0] + px_min * gt[1], gt[1], 0.0, gt[3] + py_min * gt[5], 0.0, gt[5]))

    nodata = []
    for b in range(1, nb + 1):
        sb = src.GetRasterBand(b)
        nd = sb.GetNoDataValue()
        if nd is None:
            nd = -9999 if is_float else 0
        nodata.append(nd)
        ob = out.GetRasterBand(b)
        ob.SetNoDataValue(nd)
        ob.Fill(nd)                      # blocks that are skipped stay nodata (not 0)
    mband = mask_ds.GetRasterBand(1)
    for yoff in range(0, win_rows, block_size):
        ys = min(block_size, win_rows - yoff)
        for xoff in range(0, win_cols, block_size):
            xs = min(block_size, win_cols - xoff)
            inside = mband.ReadAsArray(xoff, yoff, xs, ys) != 0
            if not inside.any():
                continue
            for b in range(1, nb + 1):
                d = src.GetRasterBand(b).ReadAsArray(px_min + xoff, py_min + yoff, xs, ys)
                d[~inside] = nodata[b - 1]
                out.GetRasterBand(b).WriteArray(d, xoff, yoff)
    out.FlushCache()
    out = src = mask_ds = None
    print(f"✅ Finished: {output_raster}")


def crop_raster(inraster, invector, outraster, compression="LZW"):
    """Crop a raster by a vector (any CRS). Thin wrapper over the block-wise clipper."""
    if compression.upper() not in ("LZW", "DEFLATE", "NONE"):
        raise ValueError("Compression must be one of ['LZW', 'DEFLATE', 'NONE']")
    with tempfile.TemporaryDirectory() as d:
        clip_raster_with_mask(inraster, outraster, os.path.join(d, "mask.tif"), shapefile_path=invector,
                              create_mask=True, compress=compression, all_touched=False)


# =============================================================================
# 4. Flow-direction / network utilities (vectorised, no recursion)
# =============================================================================
_FLOW_CODES = (1, 2, 4, 8, 16, 32, 64, 128)                              # E SE S SW W NW N NE
_FLOW_OFFS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
_FLOW_LUT = np.zeros((256, 2), np.int64)
for _c, _o in zip(_FLOW_CODES, _FLOW_OFFS):
    _FLOW_LUT[_c] = _o


def get_flowdir_and_offsets():
    """Kept for backward compatibility."""
    return np.array((0,) + _FLOW_CODES), np.vstack([[0, 0], np.array(_FLOW_OFFS)])


def _next_cell(flow_dir, rc):
    """One D8 step. Returns (new_rc, stuck, out_of_domain); unusable cells keep their position."""
    h, w = flow_dir.shape
    code = flow_dir[rc[:, 0], rc[:, 1]].astype(np.int64)
    code = np.where((code > 0) & (code < 256), code, 0)
    off = _FLOW_LUT[code]
    stuck = ~off.any(axis=1)
    new = rc + off
    out = (new[:, 0] < 0) | (new[:, 0] >= h) | (new[:, 1] < 0) | (new[:, 1] >= w)
    return np.where((out | stuck)[:, None], rc, new), stuck, out


def _trace_next_rank(flow_dir, rank_grid, rc0, own_rank, skip, max_iter=None):
    """
    From each start cell: move `skip` cells downstream (minimum river length), then keep moving
    until a cell with a different rank is reached. Cells leaving the domain / stuck -> 0.
    """
    n = len(rc0)
    rc = rc0.copy()
    out = np.zeros(n, rank_grid.dtype)
    alive = np.ones(n, bool)
    for _ in range(int(skip)):
        idx = np.flatnonzero(alive)
        if not idx.size:
            break
        new, stuck, off = _next_cell(flow_dir, rc[idx])
        rc[idx] = new
        alive[idx[stuck | off]] = False
    for _ in range(max_iter or flow_dir.size):
        idx = np.flatnonzero(alive)
        if not idx.size:
            break
        new, stuck, off = _next_cell(flow_dir, rc[idx])
        rc[idx] = new
        alive[idx[stuck | off]] = False
        ok = idx[~(stuck | off)]
        r = rank_grid[rc[ok, 0], rc[ok, 1]]
        diff = r != own_rank[ok]
        out[ok[diff]] = r[diff]
        alive[ok[diff]] = False
    return out


def _parse_rc(series):
    """Series of (row, col) tuples or their string repr -> (n,2) int array + validity mask."""
    rc = np.full((len(series), 2), -1, np.int64)
    for i, v in enumerate(series.to_numpy(dtype=object)):
        if isinstance(v, str):
            try:
                v = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                continue
        if isinstance(v, (tuple, list, np.ndarray)) and len(v) == 2 and v[0] is not None and v[1] is not None:
            try:
                rc[i] = (int(v[0]), int(v[1]))
            except (TypeError, ValueError):
                pass
    return rc, (rc >= 0).all(axis=1)


def extract_adjacent_to_nodata(raster_in, flowdir_in, raster_out):
    """
    Keep only cells that touch a nodata cell AND whose downstream cell is nodata/outside
    (i.e. cells that really drain through the masked line). Whole raster is held in memory
    because D8 look-ups are random access.
    """
    from scipy.ndimage import binary_dilation
    with rasterio.open(raster_in) as src:
        data = src.read(1)
        meta = src.profile.copy()
        nd = _nodata_for(src.dtypes[0], src.nodata)
        nodata_mask = ~_valid(data, src.nodata)
    with rasterio.open(flowdir_in) as s1:
        flow_dir = s1.read(1)
    adj = binary_dilation(nodata_mask, structure=np.ones((3, 3))) & ~nodata_mask
    out = np.full(data.shape, nd, data.dtype)
    out[adj] = data[adj]
    cand = np.argwhere(adj & (data.astype(float) > 0))
    if len(cand):
        new, stuck, off = _next_cell(flow_dir, cand)
        nxt_valid = ~nodata_mask[new[:, 0], new[:, 1]]
        drop = stuck | (nxt_valid & ~off)         # flows into valid data, or no direction
        out[cand[drop, 0], cand[drop, 1]] = nd
    meta.update(nodata=nd)
    if os.path.exists(raster_out):
        os.remove(raster_out)
    with rasterio.open(raster_out, "w", **meta) as dst:
        dst.write(out, 1)
    return out


def extract_row_col_indices(raster_in, dataframe_in, longitude_col, latitude_col, indices_out):
    """Add a column of (row, col) tuples (None, None when outside) - vectorised."""
    with rasterio.open(raster_in) as src:
        inv, h, w = ~src.transform, src.height, src.width
    x = dataframe_in[longitude_col].to_numpy(float)
    y = dataframe_in[latitude_col].to_numpy(float)
    with np.errstate(invalid="ignore"):
        col = np.floor(inv.a * x + inv.b * y + inv.c)
        row = np.floor(inv.d * x + inv.e * y + inv.f)
        ok = np.isfinite(col) & np.isfinite(row) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
    vals = [(int(r), int(c)) if o else (None, None) for r, c, o in zip(row, col, ok)]
    dataframe_in[indices_out] = pd.Series(vals, index=dataframe_in.index, dtype=object)
    return dataframe_in


def extract_values_using_row_col_indices(raster_in, dataframe_in, indices_in, field_out):
    """Sample band 1 at (row, col) tuples/strings; NaN where invalid - vectorised."""
    rc, ok = _parse_rc(dataframe_in[indices_in])
    with rasterio.open(raster_in) as src:
        band = src.read(1)
    h, w = band.shape
    ok &= (rc[:, 0] < h) & (rc[:, 1] < w)
    vals = np.full(len(rc), np.nan)
    vals[ok] = band[rc[ok, 0], rc[ok, 1]]
    dataframe_in[field_out] = vals
    return dataframe_in


def assign_next_id(rank_id_grid, flow_direction_path1, vector_in, outlets_in1, outlets_in2,
                   field_in1, field_in2, min_riverlength_in):
    """
    Downstream (Next) rank of every modelling cell.
    min_riverlength_in >= 1: start at each cell's outlet pixel (outlets_in1), travel that many
        cells downstream, then continue until another cell's rank is met (main outlet excluded).
    otherwise: Next = rank at the pixel in outlets_in2.
    """
    with rasterio.open(flow_direction_path1) as s:
        flow_dir = s.read(1)
    rank_id_grid = _read_grid(rank_id_grid)                  # accepts a raster path or an array
    gdf = _as_gdf(vector_in).drop(columns=[field_in2], errors="ignore")
    if rank_id_grid.shape != flow_dir.shape:
        raise ValueError("The shape of 'rank_id_grid' does not match the shape of the flow direction raster.")
    h, w = flow_dir.shape
    rc1, ok = _parse_rc(gdf[outlets_in1])
    ok &= (rc1[:, 0] < h) & (rc1[:, 1] < w)
    if min_riverlength_in >= 1:
        rc = rc1[ok]
        own = rank_id_grid[rc[:, 0], rc[:, 1]]
        if gdf[field_in1].notna().sum() == 0:
            raise ValueError(f"No cell has a '{field_in1}' value: no river outlet was found in any forcing cell. "
                             "Check the outlet rasters / FaMajorOut (see require_data in the workflow).")
        keep = own != np.nanmax(gdf[field_in1].to_numpy(float))      # main outlet excluded
        nxt = _trace_next_rank(flow_dir, rank_id_grid, rc[keep], own[keep], min_riverlength_in)
        df = pd.DataFrame({field_in1: own[keep], field_in2: nxt})
    else:
        rc2, ok2 = _parse_rc(gdf[outlets_in2])
        ok2 &= (rc2[:, 0] < h) & (rc2[:, 1] < w)
        both = ok & ok2                                      # both indices must be valid for the SAME row
        df = pd.DataFrame({field_in1: rank_id_grid[rc1[both, 0], rc1[both, 1]],
                           field_in2: rank_id_grid[rc2[both, 0], rc2[both, 1]]})
    return gdf.merge(df.drop_duplicates(field_in1), on=field_in1, how="left")


def update_next_id(df, next_col="Next", rank_col="Rank", new_rank_col="NewRank", output_col="NewNext"):
    """Map Next through Rank -> NewRank; the maximum NewRank (main outlet) gets 0."""
    ok = df[rank_col].notna() & df[new_rank_col].notna()          # cells outside the basin have no rank
    lut = pd.Series(df.loc[ok, new_rank_col].to_numpy(), index=df.loc[ok, rank_col].to_numpy(float))
    if lut.index.has_duplicates:
        raise ValueError(f"'{rank_col}' contains duplicate values; cannot map Next to the new rank.")
    df[output_col] = df[next_col].astype(float).map(lut)
    df.loc[df[new_rank_col] == df[new_rank_col].max(), output_col] = 0
    return df


def _next_positions(rank, nxt):
    """Row position of every node's downstream node (-1 if none/unknown)."""
    rank = pd.Series(np.asarray(rank))
    m = rank.notna().to_numpy()
    lut = pd.Series(np.flatnonzero(m), index=pd.Index(rank[m].to_numpy()))
    if lut.index.has_duplicates:
        raise ValueError("Rank values must be unique.")
    pos = lut.reindex(pd.Index(np.asarray(nxt))).to_numpy(dtype=float)
    return np.where(np.isnan(pos), -1, pos).astype(np.int64)


def _upstream_first_levels(nxt):
    """Yield arrays of node positions, headwaters first (Kahn's algorithm, level by level)."""
    indeg = np.bincount(nxt[nxt >= 0], minlength=len(nxt))
    frontier = np.flatnonzero(indeg == 0)
    while frontier.size:
        yield frontier
        t = nxt[frontier]
        t = t[t >= 0]
        if not t.size:
            return
        u, c = np.unique(t, return_counts=True)
        indeg[u] -= c
        frontier = u[indeg[u] == 0]


def calculate_accumulated_area(gdf, GridArea, DrainageArea, RankID, NextID):
    """Upstream accumulated area (O(n), non-recursive). Result stored in gdf[DrainageArea]."""
    nxt = _next_positions(gdf[RankID].to_numpy(), gdf[NextID].to_numpy())
    acc = gdf[GridArea].to_numpy(float).copy()
    done = 0
    for f in _upstream_first_levels(nxt):
        done += f.size
        t = nxt[f]
        m = t >= 0
        np.add.at(acc, t[m], acc[f[m]])
    if done < len(nxt):
        warnings.warn(f"{len(nxt) - done} nodes belong to cycles (see find_cycle_nodes); their area is incomplete.")
    gdf[DrainageArea] = acc
    return gdf


def _cycle_positions(nxt):
    """Positions of all nodes that lie on a cycle of the next-position graph (iterative, O(n))."""
    state = np.zeros(len(nxt), np.int8)            # 0 new, 1 on current path, 2 finished
    cycles = []
    for s0 in range(len(nxt)):
        if state[s0]:
            continue
        path, v = [], s0
        while v >= 0 and state[v] == 0:
            state[v] = 1
            path.append(v)
            v = nxt[v]
        if v >= 0 and state[v] == 1:
            cycles.extend(path[path.index(v):])
        state[path] = 2
    return np.array(cycles, dtype=np.int64)


def find_cycle_nodes(vector_in, rank_id, next_id):
    """All Rank values that are part of a cycle in the Rank -> Next graph."""
    gdf = _as_gdf(vector_in)
    rank = gdf[rank_id].to_numpy()
    pos = _cycle_positions(_next_positions(rank, gdf[next_id].to_numpy()))
    return rank[pos].tolist() if pos.size else []


def calculate_ChnlLength_ChnlSlope(gdf, key_id, elev_col, length_col, slope_col, minslope,
                                   next_col="Next", lat_col="lat_s", lon_col="lon_s"):
    """Distance (WGS84 geodesic, m) and slope between each cell centre and its downstream cell."""
    nxt = _next_positions(gdf[key_id].to_numpy(), gdf[next_col].to_numpy())
    has = nxt >= 0
    lat, lon = gdf[lat_col].to_numpy(float), gdf[lon_col].to_numpy(float)
    elev = gdf[elev_col].to_numpy(float)
    length = np.full(len(gdf), np.nan)
    n = np.where(has, nxt, 0)
    _, _, d = Geod(ellps="WGS84").inv(lon[has], lat[has], lon[n][has], lat[n][has])
    length[has] = d
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(length != 0, (elev - np.where(has, elev[n], np.nan)) / length, np.nan)
    gdf[length_col] = length
    gdf[slope_col] = np.maximum(np.nan_to_num(slope, nan=0.0), minslope)
    return gdf


def compute_bankfull(vector_in, Bankfull_col="Bankfull", DrainageArea="DA"):
    """Bankfull cross-section area (m2) from drainage area (km2): Qmean = 0.0485*DA^0.9 (Han et al. 2020),
    width/depth after Moody & Troutman (2002)."""
    gdf = _as_gdf(vector_in)
    if DrainageArea not in gdf.columns:
        raise ValueError(f"The data must contain a '{DrainageArea}' column.")
    da = gdf[DrainageArea].to_numpy(float)
    with np.errstate(invalid="ignore"):
        q = 0.0485 * np.power(da, 0.9)
        area = np.maximum(1.0, 7.20 * q ** 0.50 * 0.27 * q ** 0.39)
    gdf[Bankfull_col] = np.where(da > 0, area, np.nan)
    return gdf


def calculate_strahler_order(gdf, rank_col="Rank", next_node_col="Next", river_class_col="IAK", da_col=None):
    """Strahler order via level-by-level propagation (O(n)). `da_col` kept for compatibility (unused)."""
    gdf = gdf.drop(columns=[river_class_col], errors="ignore").copy()
    valid = gdf[rank_col].notna().to_numpy()
    sub = gdf.loc[valid]
    nxt = _next_positions(sub[rank_col].to_numpy(), sub[next_node_col].to_numpy())
    n = len(nxt)
    order = np.zeros(n)
    maxo = np.zeros(n)
    cnt = np.zeros(n, np.int64)
    done = 0
    for f in _upstream_first_levels(nxt):
        done += f.size
        order[f] = np.where(maxo[f] == 0, 1, maxo[f] + (cnt[f] >= 2))
        t = nxt[f]
        m = t >= 0
        t, s = t[m], order[f[m]]
        if t.size:
            u = np.unique(t)
            old = maxo[u].copy()
            np.maximum.at(maxo, t, s)
            cnt[u[maxo[u] > old]] = 0
            np.add.at(cnt, t[s == maxo[t]], 1)
    if done < n:
        warnings.warn(f"{n - done} nodes belong to cycles and have no Strahler order.")
    order[order <= 0] = np.nan
    col = np.full(len(gdf), np.nan)
    col[valid] = order
    gdf[river_class_col] = col
    return gdf


def classify_strahler_orders(gdf, method="jenks", rank_col="Rank", river_class_col="IAK",
                             reclass_col="IAK5", IAKmax=5):
    """Reclassify Strahler orders into IAKmax classes: method = 'jenks' | 'quantile' | 'equal'."""
    gdf = gdf.drop(columns=[reclass_col], errors="ignore").copy()
    ok = (gdf[rank_col].notna() & gdf[river_class_col].notna()).to_numpy()
    orders = gdf.loc[ok, river_class_col].to_numpy(float)
    out = np.full(len(gdf), np.nan)
    if orders.size:
        lo, hi = orders.min(), orders.max()
        # Limit the number of classes
        IAKmax = min(IAKmax, int(np.unique(orders).size))
        if method == "jenks":
            import jenkspy
            try:
                edges = np.unique(jenkspy.jenks_breaks(orders, IAKmax))
            except Exception:
                edges = np.array([])
        elif method == "quantile":
            edges = np.unique(np.percentile(orders, np.linspace(0, 100, IAKmax + 1)))
        elif method == "equal":
            edges = np.linspace(lo, hi, IAKmax + 1)
        else:
            raise ValueError("method must be 'jenks', 'quantile' or 'equal'")
        if len(edges) < IAKmax + 1:
            edges = np.linspace(lo, hi, IAKmax + 1)
        if hi > lo:
            out[ok] = pd.cut(orders, bins=edges, labels=False, include_lowest=True) + 1
        else:
            out[ok] = 1
    gdf[reclass_col] = out
    return gdf


def classify_strahler_orders_jenks(gdf, **kw):
    return classify_strahler_orders(gdf, "jenks", **kw)


def classify_strahler_orders_quantile(gdf, **kw):
    return classify_strahler_orders(gdf, "quantile", **kw)


def classify_strahler_orders_equal(gdf, **kw):
    return classify_strahler_orders(gdf, "equal", **kw)


def classify_river_using_da(gdf, DrainageArea="DA1", river_class_col="IAK", IAKmax=5):
    """Quantile classes of log(drainage area). Returns gdf (the original forgot to return it)."""
    da = gdf[DrainageArea].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        logda = np.where(da > 0, np.log(da), np.nan)
    qs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9] if IAKmax == 5 else np.linspace(0, 1, IAKmax + 1)
    q = np.nanquantile(logda, qs)[:IAKmax]
    cls = np.searchsorted(q, logda, side="right")              # = number of lower bounds <= value
    gdf[river_class_col] = np.where(np.isnan(logda), 0, cls)
    return gdf


def compute_channel_density(gdf, river_class_col="IAK5", ChannelDensity="Chnl"):
    """Inverse class: max+1-class (0 stays 0)."""
    x = gdf[river_class_col].to_numpy(float)
    mx = np.nanmax(np.where(x == 0, -np.inf, x))
    gdf[ChannelDensity] = np.where(x != 0, mx + 1 - x, 0)
    return gdf


# =============================================================================
# 5. Landcover / glacier / terrain classification
# =============================================================================
def update_and_reclassify_raster(input_raster_path, input_shapefile_path, output_raster_path,
                                 reclass_map=None, new_value=19, threshold=0.5, replace_value=16,
                                 target_value=19, block_size=1024, upscale_factor=4):
    """
    Burn polygons (e.g. RGI glaciers) into a landcover raster where polygon cover of the pixel
    >= `threshold`; the old `target_value` pixels become `replace_value` first; optional reclass.
    """
    gdf = gpd.read_file(input_shapefile_path)
    with rasterio.open(input_raster_path) as src:
        gdf = gdf.to_crs(src.crs)
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
        gdf["geometry"] = shapely.make_valid(gdf.geometry.to_numpy())
        gdf = gdf[~gdf.is_empty].reset_index(drop=True)
        sidx = gdf.sindex
        u = upscale_factor
        with rasterio.open(output_raster_path, "w", **_out_profile(src.profile)) as dst:
            for win in _windows(src.width, src.height, block_size):
                data = src.read(1, window=win)
                h, w = data.shape                
                if target_value is not None and replace_value is not None:
                    data[data == target_value] = replace_value
                idx = sidx.query(box(*window_bounds(win, src.transform)), predicate="intersects")
                if idx.size:
                    t = src.window_transform(win)
                    t_hi = Affine(t.a / u, t.b, t.c, t.d, t.e / u, t.f)
                    hi = rasterize(((gdf.geometry.iloc[i], 1) for i in idx), out_shape=(h * u, w * u),
                                   transform=t_hi, fill=0, dtype=np.uint8, all_touched=False)
                    frac = hi.reshape(h, u, w, u).mean(axis=(1, 3))
                    data[frac >= threshold] = new_value
                if reclass_map:
                    orig = data.copy()
                    for k, v in reclass_map.items():
                        data[orig == k] = v
                dst.write(data, 1, window=win)
    print(f"Raster update complete: {output_raster_path}")


def angle_to_cardinal(angle_deg):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((angle_deg + 22.5) % 360 // 45)]


def classify_terrain_kmeans(raster_path, output_path, raster_type="aspect", k_range=range(2, 9),
                            max_samples=50000, use_silhouette=False, show_plot=False,
                            block_size=2048, random_state=42):
    """
    K-means classification of aspect / slope / elevation for very large rasters:
    K and the centroids come from a (decimated) sample; every block is then labelled with
    `predict`. Classes are numbered by increasing centroid value/angle (reproducible).
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    if raster_type not in ("aspect", "slope", "elevation"):
        raise ValueError("raster_type must be one of ['aspect', 'slope', 'elevation']")
    k_range = list(k_range)
    rng = np.random.default_rng(random_state)

    def good(d, nd):
        d = d.astype(np.float32)
        ok = _valid(d, nd) & np.isfinite(d) & (d != -9999)
        if raster_type == "aspect":
            ok &= (d >= 0) & (d <= 360)
        elif raster_type == "slope":
            ok &= d >= 0
        return d, ok

    with rasterio.open(raster_path) as src:
        step = max(1, int(math.ceil(math.sqrt(src.width * src.height / (4.0 * max_samples)))))
        small = src.read(1, out_shape=(max(1, src.height // step), max(1, src.width // step)),
                         resampling=Resampling.nearest)
        small, ok = good(small, src.nodata)
        sample = small[ok]
        if sample.size == 0:
            raise ValueError(f"No valid {raster_type} data found.")
        if sample.size > max_samples:
            sample = rng.choice(sample, max_samples, replace=False)
        lo, hi = float(sample.min()), float(sample.max())
        span = (hi - lo) or 1.0

        def feats(v):
            if raster_type == "aspect":
                r = np.deg2rad(v)
                return np.column_stack([np.cos(r), np.sin(r)])
            return ((v - lo) / span).reshape(-1, 1)

        Xs = feats(sample)
        scores = []
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=random_state, n_init="auto").fit(Xs)
            scores.append(silhouette_score(Xs, km.labels_, sample_size=min(10000, len(Xs)), random_state=random_state)
                          if use_silhouette else km.inertia_)
        if use_silhouette:
            best_k = k_range[int(np.argmax(scores))]
        elif len(k_range) < 3:
            best_k = k_range[0]
        else:                                              # elbow = max distance to the first-last chord
            xk = np.linspace(0, 1, len(k_range))
            yk = (np.array(scores) - min(scores)) / ((max(scores) - min(scores)) or 1.0)
            best_k = k_range[int(np.argmax(np.abs((yk[-1] - yk[0]) * xk - (xk[-1] - xk[0]) * yk
                                                  + xk[-1] * yk[0] - yk[-1] * xk[0])))]
        if show_plot:
            import matplotlib.pyplot as plt
            plt.figure(); plt.plot(k_range, scores, marker="o"); plt.xlabel("K"); plt.grid(True); plt.show()

        km = KMeans(n_clusters=best_k, random_state=random_state, n_init="auto").fit(Xs)
        c = km.cluster_centers_
        key = (np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360) if raster_type == "aspect" else c[:, 0]
        remap = np.empty(best_k, np.int32)
        remap[np.argsort(key)] = np.arange(best_k)

        cnt = np.zeros(best_k); sm = np.zeros(best_k); sc = np.zeros(best_k); ss = np.zeros(best_k)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with rasterio.open(output_path, "w", **_out_profile(src.profile, dtype="int32", count=1, nodata=-1)) as dst:
            for win in _windows(src.width, src.height, block_size):
                d, ok = good(src.read(1, window=win), src.nodata)
                out = np.full(d.shape, -1, np.int32)
                if ok.any():
                    v = d[ok]
                    lab = remap[km.predict(feats(v))]
                    out[ok] = lab
                    cnt += np.bincount(lab, minlength=best_k)
                    sm += np.bincount(lab, weights=v, minlength=best_k)
                    r = np.deg2rad(v)
                    sc += np.bincount(lab, weights=np.cos(r), minlength=best_k)
                    ss += np.bincount(lab, weights=np.sin(r), minlength=best_k)
                dst.write(out, 1, window=win)
    print(f"[DONE] Saved clustered raster to: {output_path}\n\n{raster_type.capitalize()} Cluster Statistics:")
    for i in range(best_k):
        print(f"Cluster {i}:\n  Pixel Count: {int(cnt[i])}")
        if raster_type == "aspect":
            ang = np.degrees(np.arctan2(ss[i], sc[i])) % 360
            print(f"  Mean Aspect: {ang:.2f}° ({angle_to_cardinal(ang)})")
        else:
            print(f"  Mean {raster_type.capitalize()}: {sm[i] / max(cnt[i], 1):.2f} {'°' if raster_type == 'slope' else 'm'}")
    return best_k, output_path


# =============================================================================
# 6. GRU fractions, zonal statistics, parameter tables
# =============================================================================
def aggregate_grus_fraction(input_grus, nonveg_grus, glacier_grus, key_id, startcolname,
                            minimum_gl_fraction, minimum_nonveg_fraction, minimum_veg_fraction):
    """
    Remove tiny GRU fractions per category (glacier / non-vegetated / vegetated), rescale the
    survivors to keep each category's original share, renormalise rows to 1.
    Fix: a cell whose fractions all fall below the thresholds keeps its dominant GRU
    (previously it ended up with all-zero fractions).
    """
    if not isinstance(input_grus, pd.DataFrame):
        raise ValueError("input_grus must be a pandas DataFrame")
    if key_id not in input_grus.columns:
        raise ValueError(f"key_id '{key_id}' not found in input_grus columns")
    if min(minimum_gl_fraction, minimum_nonveg_fraction, minimum_veg_fraction) < 0:
        raise ValueError("Minimum fractions must be non-negative numbers")
    df = input_grus.sort_values(key_id).reset_index(drop=True)
    cols = [c for c in df.columns if c.startswith(startcolname)]
    if not cols:
        raise ValueError(f"No columns found starting with '{startcolname}'")
    gl = [c for c in cols if c in set(glacier_grus or [])]
    nv = [c for c in cols if c in set(nonveg_grus or []) and c not in gl]
    cat = np.array([0 if c in gl else 1 if c in nv else 2 for c in cols])        # 0 gl, 1 nonveg, 2 veg
    thr = np.array([minimum_gl_fraction, minimum_nonveg_fraction, minimum_veg_fraction])[cat]

    F = np.nan_to_num(df[cols].to_numpy(float))
    s = F.sum(1, keepdims=True)
    F = F / np.where(s == 0, 1, s)
    orig = np.stack([F[:, cat == k].sum(1) for k in range(3)], axis=1)
    keep = F >= thr
    empty = (~keep.any(1)) & (F.sum(1) > 0)
    keep[empty, F[empty].argmax(1)] = True
    G = np.where(keep, F, 0.0)
    for k in range(3):
        m = cat == k
        if m.any():
            new = G[:, m].sum(1)
            scale = np.where(new > 0, orig[:, k] / np.where(new > 0, new, 1), 0.0)
            G[:, m] *= scale[:, None]
    s = G.sum(1, keepdims=True)
    df[cols] = G / np.where(s == 0, 1, s)
    return df


def count_positive_fractions(df, prefix="frac_"):
    cols = [c for c in df.columns if c.startswith(prefix)]
    if not cols:
        raise ValueError(f"No columns found starting with '{prefix}'")
    counts = df[cols].gt(0).sum()
    counts["total"] = counts.sum()
    return counts


def pivot_attribute_dataframe(df_main, df_data, id_col="ID", gru_col="GRUs", value_col="Slope", prefix="Slope_"):
    """Pivot long (ID, GRU, value) data to wide columns and merge onto the main GeoDataFrame."""
    d = df_data.copy()
    d[gru_col] = d[gru_col].astype(int)
    wide = d.pivot_table(index=id_col, columns=gru_col, values=value_col, aggfunc="first")
    wide.columns = [f"{prefix}{int(c)}" for c in wide.columns]
    merged = pd.merge(df_main, wide.reset_index(), on=id_col, how="left")
    return gpd.GeoDataFrame(merged, geometry=df_main.geometry.name, crs=df_main.crs)

def circular_zonal_mean(values, weights=None, ignore_zero=False):
    """(Weighted) circular mean of angles in degrees, result in [0, 360)."""
    v = np.asarray(values, float)
    ok = ~np.isnan(v)
    if ignore_zero:
        ok &= v != 0
    if weights is not None:
        w = np.asarray(weights, float)
        ok &= ~np.isnan(w)
    if not ok.any():
        return np.nan
    v = v[ok]
    w = None if weights is None else w[ok]
    if w is not None and w.sum() == 0:
        return np.nan
    z = np.average(np.exp(1j * np.deg2rad(v)), weights=w)
    return float(np.degrees(np.angle(z)) % 360)

    
def _zonal_by_gru(extract_gdf, raster_path, gru_raster_path, statistic, circular, id_col,
                  resampling, ignore_zero, block_size=1024):
    """
    Statistic of `raster_path` per (polygon, GRU), computed on the GRU grid window by window:
    polygon ids are rasterised once per window and aggregated with pandas group-bys.
    mean/sum/min/max/count and circular means are combined exactly across windows;
    any other pandas statistic (e.g. 'median') falls back to collecting raw values.
    """
    fast = {"mean", "sum", "min", "max", "count"}
    parts = []
    with rasterio.open(gru_raster_path) as gs, rasterio.open(raster_path) as vs:
        g = extract_gdf[[id_col, "geometry"]].to_crs(gs.crs)
        g = g[g.geometry.notna() & ~g.geometry.is_empty].reset_index(drop=True)
        ids, sidx = g[id_col].to_numpy(), g.sindex
        vnd = vs.nodata if vs.nodata is not None else -9999.0
        with WarpedVRT(vs, crs=gs.crs, transform=gs.transform, width=gs.width, height=gs.height,
                       resampling=resampling, nodata=vnd) as vrt:
            for win in _windows(gs.width, gs.height, block_size):
                cand = sidx.query(box(*window_bounds(win, gs.transform)), predicate="intersects")
                if not cand.size:
                    continue
                pid = rasterize(((g.geometry.iloc[i], int(i) + 1) for i in cand),
                                out_shape=(int(win.height), int(win.width)),
                                transform=gs.window_transform(win), fill=0, dtype="int32")
                gru = gs.read(1, window=win, masked=True)
                val = vrt.read(1, window=win, masked=True)
                m = (pid > 0) & ~np.ma.getmaskarray(gru) & ~np.ma.getmaskarray(val)
                if circular and ignore_zero:
                    m &= val.data != 0
                if not m.any():
                    continue
                df = pd.DataFrame({"pid": pid[m] - 1, "GRU": gru.data[m], "v": val.data[m].astype("float64")})
                if circular:
                    r = np.deg2rad(df["v"])
                    df["c"], df["s"] = np.cos(r), np.sin(r)
                    parts.append(df.groupby(["pid", "GRU"]).agg(c=("c", "sum"), s=("s", "sum")))
                elif statistic in fast:
                    parts.append(df.groupby(["pid", "GRU"])["v"].agg(["sum", "count", "min", "max"]))
                else:
                    parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["GRU", "value", id_col])
    allp = pd.concat(parts)
    if circular:
        t = allp.groupby(level=[0, 1]).sum()
        value = pd.Series(np.degrees(np.arctan2(t["s"], t["c"])) % 360, index=t.index)
    elif statistic in fast:
        gp = allp.groupby(level=[0, 1])
        tot = pd.DataFrame({"sum": gp["sum"].sum(), "count": gp["count"].sum(),
                            "min": gp["min"].min(), "max": gp["max"].max()})
        value = tot["sum"] / tot["count"] if statistic == "mean" else tot[statistic]
    else:
        value = allp.groupby(["pid", "GRU"])["v"].agg(statistic)
    res = value.rename("value").reset_index()
    res[id_col] = ids[res["pid"].to_numpy()]
    return res[["GRU", "value", id_col]]


def add_zonal_parameter(gdf, raster_path, vector=None, statistic="mean", prefix=None, id_col="ID_s",
                        do_reproject=True, return_raw=False, unique_fraction=False,
                        gru_raster_path=None, pivot_gru=False, circular=False,
                        resampling_method=Resampling.nearest, circular_ignore_zero=False):
    """
    Zonal statistics onto a polygon layer.
      * plain stats / circular stats  -> exactextract (fractional cell coverage)
      * unique_fraction=True          -> landcover fractions 'frac_<class>' (missing = 0)
      * gru_raster_path given         -> statistic per (polygon, GRU), optionally pivoted to
                                         '<prefix>_GRU_<n>' columns
    The returned layer keeps the CRS of the polygons you passed in.
    `circular_ignore_zero`: the original silently ignored aspect==0 (a valid due-north value);
    default is now False - set True to reproduce the old behaviour.
    """
    base = _as_gdf(vector if vector is not None else gdf).copy()

    if gru_raster_path is not None:
        res = _zonal_by_gru(base, raster_path, gru_raster_path, statistic, circular, id_col,
                            resampling_method, circular_ignore_zero)
        if not pivot_gru:
            return res
        piv = res.pivot_table(index=id_col, columns="GRU", values="value", aggfunc="mean").reset_index()
        piv.columns = [id_col if c == id_col else f"{prefix or statistic}_GRU_{int(c)}" for c in piv.columns]
        return base.merge(piv, on=id_col, how="left")

    from exactextract import exact_extract
    work = base
    if do_reproject:
        with rasterio.open(raster_path) as src:
            if base.crs != src.crs:
                work = base.to_crs(src.crs)

    def _circ(values, cov):
        v = np.ma.filled(np.ma.asarray(values).astype(float), np.nan)
        return custom_circular_mean(v, np.asarray(cov, float), ignore_zero=circular_ignore_zero)

    ops = _circ if circular else statistic
    results = exact_extract(raster_path, work, ops, include_cols=[id_col], output="pandas")
    if return_raw:
        return results

    if unique_fraction:
        long = results[[id_col, "unique", "frac"]].explode(["unique", "frac"]).dropna(subset=["unique"])
        long["cls"] = long["unique"].astype(int)
        wide = long.pivot_table(index=id_col, columns="cls", values="frac", aggfunc="sum").add_prefix("frac_")
        return base.merge(wide.fillna(0).reset_index(), on=id_col, how="left")

    stat_cols = [c for c in results.columns if c != id_col]
    name = prefix or (statistic if isinstance(statistic, str) else "value")
    if len(stat_cols) == 1:
        results = results.rename(columns={stat_cols[0]: name})
    else:
        results = results.rename(columns={c: f"{name}_{i + 1}" for i, c in enumerate(stat_cols)})
    return base.merge(results, on=id_col, how="left")


def create_parameter_tuples(gdf, parameter_map, decimals=3):
    """Collapse numbered columns (Elev_1, Elev_2, ...) into one tuple-valued column per entry."""
    def num(c):
        try:
            return int(c.split("_")[-1])
        except ValueError:
            return 0
    for new_col, prefix in parameter_map.items():
        cols = sorted([c for c in gdf.columns if c.startswith(prefix) and c != new_col], key=num)
        if not cols:
            raise ValueError(f"No columns found for prefix '{prefix}'")
        arr = np.round(gdf[cols].fillna(0).to_numpy(float), decimals)
        gdf[new_col] = pd.Series(list(map(tuple, arr.tolist())), index=gdf.index, dtype=object)
        gdf = gdf.drop(columns=cols)
    return gdf


def convert_fill_and_clean_data(df, process_cols, max_val=100, fill_cols=None):
    """
    Clean soil / bedrock / river columns. NaN gaps are filled (ffill then bfill, after sorting by
    ID_s) ONLY in the processed columns (+ 'dd'), or in `fill_cols` if given - the original filled
    every column of the frame, including unrelated ones.
    """
    df = df.copy()
    for col in process_cols:
        if col not in df.columns:
            print(f"Warning: '{col}' not found.")
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if "BDRICM" in col:
            df.loc[df[col] == 9999, col] = np.nan
            df[col] = (df[col] / 100).clip(0.1, 2.0)
        elif "BDTICM" in col:
            df.loc[df[col] == 9999, col] = np.nan
            df[col] = (df[col] / 100).clip(0.1, 4.1)
        elif "SOC" in col:
            df[col] = df[col] * 1.72                               # organic carbon -> organic matter
            df.loc[df[col] > max_val, col] = np.nan
        elif "SAND" in col or "CLAY" in col:
            df.loc[df[col] > max_val, col] = np.nan
        elif col == "RivLen":
            df["dd"] = df["RivLen"] / df["GridArea"]
            df.loc[df["RivLen"] <= 0.0, "dd"] = np.nan
    if "ID_s" in df.columns:
        df = df.sort_values("ID_s")
    targets = fill_cols if fill_cols is not None else [c for c in list(process_cols) + ["dd"] if c in df.columns]
    df[targets] = df[targets].ffill().bfill()
    return df


# =============================================================================
# 7. Forcing elevation (rotated NetCDF) -> high-res grid, delta
# =============================================================================
def load_raster_metadata(raster_path):
    with rasterio.open(raster_path) as src:
        return src.crs, src.transform, (src.height, src.width), src.read(1), src.nodata


def build_rotated_pole_crs(attrs):
    try:
        return CRS.from_cf({
            "grid_mapping_name": "rotated_latitude_longitude",
            "grid_north_pole_latitude": attrs.get("grid_north_pole_latitude"),
            "grid_north_pole_longitude": attrs.get("grid_north_pole_longitude"),
            "north_pole_grid_longitude": attrs.get("north_pole_grid_longitude", 0.0)})
    except Exception as e:
        raise ValueError(f"Could not build CRS from rotated_pole metadata: {e}")


def resample_rotated_netcdf(netcdf_path,
                            highres_raster_path, 
                            output_path="resampled_output.tif",
                            diff_output_path="difference_output.tif", variable_name=None,
                            delta_definition="forcing_minus_highres", netcdf_scale_factor=1.0,
                            highres_scale_factor=1.0, time_index=0):
    """
    Resample a rotated-grid NetCDF field (e.g. geopotential height) to the high-res raster grid
    and write the difference. delta_definition:
        'forcing_minus_highres' (default, what the original code computed)
        'highres_minus_forcing' (what the original comment says it returns)
        'netcdf_scale_factor': Multiplication factor applied to NetCDF elevation values.
        'highres_scale_factor': Multiplication factor applied to high-resolution raster
         elevation values.
    """
    import rioxarray  # noqa: F401  (registers .rio)
    if delta_definition not in ("forcing_minus_highres", "highres_minus_forcing"):
        raise ValueError("delta_definition must be 'forcing_minus_highres' or 'highres_minus_forcing'")
    with xr.open_dataset(netcdf_path) as ds:
        variable_name = variable_name or list(ds.data_vars)[0]
        if variable_name not in ds:
            raise ValueError(f"Variable '{variable_name}' not found in NetCDF file.")
        if "rotated_pole" not in ds:
            raise ValueError("'rotated_pole' variable not found in NetCDF file.")
        var = ds[variable_name]
        if "time" in var.dims:
            var = var.isel(time=time_index)
        var = var.reset_coords(drop=True).load()           # load BEFORE the file is closed
        var = var * netcdf_scale_factor
        crs_obj = build_rotated_pole_crs(ds["rotated_pole"].attrs)
    var = var.rio.set_spatial_dims(x_dim="rlon", y_dim="rlat").rio.write_crs(crs_obj)

    r_crs, r_tr, r_shape, r_data, r_nd = load_raster_metadata(highres_raster_path)
    rep = var.rio.reproject(r_crs, shape=r_shape, transform=r_tr, resampling=Resampling.bilinear)
    rep.rio.to_raster(output_path)
    low = np.squeeze(rep.values).astype(np.float32)
    high = r_data.astype(np.float32) * highres_scale_factor
    diff = low - high if delta_definition == "forcing_minus_highres" else high - low
    if r_nd is not None:
        diff = np.where(r_data == r_nd, np.nan, diff)
    with rasterio.open(diff_output_path, "w", driver="GTiff", height=r_shape[0], width=r_shape[1], count=1,
                       dtype="float32", crs=r_crs, transform=r_tr, nodata=np.nan, compress="deflate") as dst:
        dst.write(diff.astype(np.float32), 1)
    return output_path, diff_output_path


# =============================================================================
# 8. NetCDF post-processing / comparison
# =============================================================================
def reorder_gru_dimension(input_file, output_file, new_order):
    """
    Reorder the GRU dimension of every variable (e.g. for the PBSM class order). The file is
    handled without CF mask/scale decoding so _FillValue = -9999 and dtypes are preserved.
    """
    ds = xr.load_dataset(input_file, mask_and_scale=False)
    dim = next((d for d in ds.dims if str(d).lower() == "ngru"), None)
    if dim is None:
        raise ValueError(f"No GRU dimension found. Dimensions: {list(ds.dims)}")
    n = ds.sizes[dim]
    if sorted(new_order) != list(range(n)):
        raise ValueError(f"new_order must be a permutation of 0..{n - 1}")
    reordered = [v for v in ds.data_vars if dim in ds[v].dims]
    ds = ds.isel({dim: list(new_order)})
    tmp = output_file + ".tmp" if os.path.abspath(output_file) == os.path.abspath(input_file) else output_file
    ds.to_netcdf(tmp)
    ds.close()
    if tmp != output_file:
        os.replace(tmp, output_file)
    print(f"Finished writing: {output_file}\nReordered {len(reordered)} variable(s): {reordered}")


def _sort_by_location(ds):
    if "subbasin" in ds.dims:
        v = ds.variables
        if "Rank" in v:
            order, how = np.argsort(np.asarray(v["Rank"].values), kind="stable"), "Rank"
        elif "lon" in v and "lat" in v:
            order, how = np.lexsort((np.asarray(v["lat"].values), np.asarray(v["lon"].values))), "lon/lat"
        else:
            return ds, "native order"
        return ds.isel(subbasin=order).drop_vars("subbasin", errors="ignore"), how
    return ds, "native coordinates"


def compare_netcdf(file1, file2, atol=1e-3, rtol=1e-3, max_differences=20):
    """Compare two MESH NetCDF files variable by variable after aligning them spatially."""
    try:
        from IPython.display import display as show
    except ImportError:
        show = lambda t: print(t.to_string())
    results = {}
    with xr.open_dataset(file1) as d1, xr.open_dataset(file2) as d2:
        print("=" * 80 + "\nNetCDF Comparison\n" + "=" * 80)
        d1, h1 = _sort_by_location(d1)
        d2, h2 = _sort_by_location(d2)
        print(f"Spatial matching: file1 by {h1}, file2 by {h2}")
        v1, v2 = set(d1.data_vars), set(d2.data_vars)
        if v1 != v2:
            print("Only in file1:", sorted(v1 - v2), "| Only in file2:", sorted(v2 - v1))
        for var in sorted(v1 & v2):
            print("\n" + "-" * 80 + f"\nVariable : {var}")
            if var in ("crs", "rotated_pole", "spatial_ref"):
                results[var] = {"identical": True, "reason": "metadata variable"}
                continue
            try:
                a, b = xr.align(d1[var], d2[var], join="exact")
            except Exception as e:
                print("Coordinate mismatch:", e)
                results[var] = {"identical": False, "reason": str(e)}
                continue
            if a.shape != b.shape:
                print("Shape mismatch:", a.shape, b.shape)
                results[var] = {"identical": False, "reason": "shape mismatch"}
                continue
            if not np.issubdtype(a.dtype, np.number):
                results[var] = {"identical": bool(a.equals(b))}
                continue
            close = np.isclose(a.values, b.values, atol=atol, rtol=rtol, equal_nan=True)
            if close.all():
                print("✓ Identical within tolerance")
                results[var] = {"identical": True, "n_diff": 0}
                continue
            diff = a.values.astype(float) - b.values.astype(float)
            bad = np.argwhere(~close)
            rows = []
            for ix in bad[:max_differences]:
                ix = tuple(ix)
                row = dict(zip(a.dims, ix))
                if "subbasin" in a.dims:
                    sb = ix[a.dims.index("subbasin")]
                    for nm in ("Rank", "lon", "lat"):
                        if nm in d1.variables:
                            row[nm] = d1[nm].values[sb].item()
                row.update(File1=a.values[ix], File2=b.values[ix], Difference=diff[ix], AbsDifference=abs(diff[ix]))
                rows.append(row)
            table = pd.DataFrame(rows)
            mx, mean = np.nanmax(np.abs(diff)), np.nanmean(np.abs(diff))
            print(f"Differences      : {len(bad)}\nMaximum abs diff : {mx:.6g}\nMean abs diff    : {mean:.6g}")
            show(table)
            results[var] = {"identical": False, "n_diff": len(bad), "max_abs_diff": mx,
                            "mean_abs_diff": mean, "table": table}
    return results


# =============================================================================
# 9. SoilGrids download and soil-layer weighting
# =============================================================================
IGH_PROJ = "+proj=igh +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +no_defs"
SOILGRIDS_BASE = "/vsicurl/https://files.isric.org/soilgrids/latest/data/"


def homolosine_to_lonlat_bbox(bbox, n=50):
    """(xmin, ymin, xmax, ymax) in Goode Homolosine metres -> (lonmin, latmin, lonmax, latmax).
    The box edges are densified because the projection is non-linear."""
    xmin, ymin, xmax, ymax = bbox
    return _bbox_transform(IGH_PROJ, "EPSG:4326", xmin, ymin, xmax, ymax, n)


def lonlat_to_homolosine_bbox(bbox, n=50):
    """(lonmin, latmin, lonmax, latmax) -> Goode Homolosine bbox in metres (needed by download_soilgrids_roi)."""
    lonmin, latmin, lonmax, latmax = bbox
    return _bbox_transform("EPSG:4326", IGH_PROJ, lonmin, latmin, lonmax, latmax, n)


def _bbox_transform(src, dst, x0, y0, x1, y1, n):
    t = Transformer.from_crs(src, dst, always_xy=True)
    xs = np.r_[np.linspace(x0, x1, n), np.full(n, x1), np.linspace(x1, x0, n), np.full(n, x0)]
    ys = np.r_[np.full(n, y0), np.linspace(y0, y1, n), np.full(n, y1), np.linspace(y1, y0, n)]
    X, Y = t.transform(xs, ys)
    X, Y = np.asarray(X), np.asarray(Y)
    ok = np.isfinite(X) & np.isfinite(Y)
    return float(X[ok].min()), float(Y[ok].min()), float(X[ok].max()), float(Y[ok].max())


def scale_raster_inplace(tif_path, scale_factor=0.1):
    """
    Multiply a FLOAT raster in place, block by block. Integer rasters are refused: scaling
    them in place truncated the values in the original (e.g. 57 * 0.1 -> 5).
    """
    ds = gdal.Open(tif_path, gdal.GA_Update)
    band = ds.GetRasterBand(1)
    if band.DataType not in (gdal.GDT_Float32, gdal.GDT_Float64):
        raise ValueError("scale_raster_inplace needs a float raster (convert with gdal.Warp/Translate first).")
    nd = band.GetNoDataValue()
    bx, by = band.GetBlockSize()
    for y in range(0, band.YSize, by):
        rows = min(by, band.YSize - y)
        for x in range(0, band.XSize, bx):
            cols = min(bx, band.XSize - x)
            d = band.ReadAsArray(x, y, cols, rows)
            m = np.isfinite(d) if nd is None else (d != nd) & np.isfinite(d)
            d[m] *= scale_factor
            band.WriteArray(d, x, y)
    band.FlushCache()
    ds = None


def download_soilgrids_roi(bb_igh, layers, depths, out_dir, res=250, keep_igh=False, scale_factor=0.1,
                           overwrite=False, resampling="near"):
    """
    Download SoilGrids 2.0 layers for a Goode-Homolosine bbox, reproject to WGS84 as Float32,
    scale (default x0.1). Existing outputs are skipped (resumable); files are written to a
    '.part' name and renamed when complete.
    """
    os.makedirs(out_dir, exist_ok=True)
    for k, v in {"GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2",
                 "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".vrt,.tif"}.items():
        gdal.SetConfigOption(k, v)
    co = ["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER"]
    for layer in layers:
        for depth in depths:
            out_igh = os.path.join(out_dir, f"{layer}_{depth}_igh.tif")
            out_ll = os.path.join(out_dir, f"{layer}_{depth}_wgs84.tif")
            if os.path.exists(out_ll) and not overwrite:
                print(f"Skipping existing {out_ll}")
                continue
            print(f"Processing {layer} {depth}...")
            gdal.Warp(out_igh, f"{SOILGRIDS_BASE}{layer}/{layer}_{depth}_mean.vrt", outputBounds=bb_igh,
                      dstSRS=IGH_PROJ, xRes=res, yRes=res, format="GTiff", multithread=True,
                      warpOptions=["NUM_THREADS=ALL_CPUS"], creationOptions=co + ["PREDICTOR=2"])
            nd = gdal.Open(out_igh).GetRasterBand(1).GetNoDataValue()
            part = out_ll + ".part"
            gdal.Warp(part, out_igh, dstSRS="EPSG:4326", format="GTiff", outputType=gdal.GDT_Float32,
                      srcNodata=nd, dstNodata=-9999, resampleAlg=resampling, multithread=True,
                      warpOptions=["NUM_THREADS=ALL_CPUS"], creationOptions=co + ["PREDICTOR=3"])
            scale_raster_inplace(part, scale_factor)
            os.replace(part, out_ll)
            if not keep_igh:
                os.remove(out_igh)
            print(f"✓ Saved & scaled: {out_ll}")
    print("All SoilGrids layers processed successfully.")


def depth_key(path):
    m = re.search(r"_(\d+)-(\d+)cm_", path)
    return int(m.group(1)), int(m.group(2))


def combine_geotiffs(pattern, output_path, block_size=2048):
    """Stack all bands of the matching GeoTIFFs (sorted by depth) into one multiband GeoTIFF, block-wise."""
    files = sorted(glob.glob(pattern), key=depth_key)
    if not files:
        print("❌ No matching GeoTIFF files found.")
        return
    if os.path.exists(output_path):
        os.remove(output_path)
    with ExitStack() as st:
        srcs = [st.enter_context(rasterio.open(f)) for f in files]
        ref = srcs[0]
        total = sum(s.count for s in srcs)
        dst = st.enter_context(rasterio.open(output_path, "w", **_out_profile(ref.profile, count=total)))
        for win in _windows(ref.width, ref.height, block_size):
            b = 1
            for s in srcs:
                dst.write(s.read(window=win), indexes=list(range(b, b + s.count)), window=win)
                b += s.count
        b = 1
        for f, s in zip(files, srcs):
            for i in range(s.count):
                dst.set_band_description(b, os.path.basename(f) if s.count == 1 else f"{os.path.basename(f)}#{i + 1}")
                b += 1
    print(f"✅ Combined raster saved to: {output_path}")


def calculate_weights(gsde_intervals, mesh_intervals):
    """Overlap-length weights (rows: MESH layers, cols: source layers), each row sums to 1."""
    s = np.array([a for a, _ in gsde_intervals], float)
    e = np.array([b for _, b in gsde_intervals], float)
    W = np.stack([np.maximum(0, np.minimum(me, e) - np.maximum(ms, s)) for ms, me in mesh_intervals])
    tot = W.sum(1, keepdims=True)
    return (W / np.where(tot == 0, 1, tot)).astype(np.float32)


def save_weights_to_csv(weights_used, gsde_intervals, mesh_intervals, output_folder, project_name="soil_weights"):
    path = os.path.join(output_folder, f"{project_name}_weights_{datetime.now():%Y%m%d_%H%M%S}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Mesh Interval"] + [f"{s}-{e} m" for s, e in gsde_intervals])
        for (ms, me), row in zip(mesh_intervals, weights_used):
            w.writerow([f"{ms}-{me} m"] + [float(f"{x:.6f}") for x in row])
    return path


def apply_weights_to_geotiff(input_path, output_path, mesh_intervals, weights_used, block_size=None):
    """
    Depth-weighted layers. NaN-safe: a NaN source layer no longer poisons the result through
    0*NaN; weights are renormalised over the valid layers of each cell.
    """
    W = np.asarray(weights_used, np.float32)
    if os.path.exists(output_path):
        os.remove(output_path)
    with rasterio.open(input_path) as src:
        if W.shape != (len(mesh_intervals), src.count):
            raise ValueError(f"weights {W.shape} do not match {len(mesh_intervals)} mesh layers x {src.count} bands")
        prof = _out_profile(src.profile, count=W.shape[0], dtype="float32", nodata=np.nan)
        with rasterio.open(output_path, "w", **prof) as dst:
            wins = [w for _, w in src.block_windows(1)] if block_size is None else _windows(src.width, src.height, block_size)
            for win in wins:
                blk = src.read(window=win).astype(np.float32)
                if src.nodata is not None and not np.isnan(src.nodata):
                    blk[blk == src.nodata] = np.nan
                ok = ~np.isnan(blk)
                num = np.einsum("mb,bhw->mhw", W, np.where(ok, blk, 0))
                den = np.einsum("mb,bhw->mhw", W, ok.astype(np.float32))
                with np.errstate(invalid="ignore", divide="ignore"):
                    out = np.where(den > 1e-6, num / den, np.nan)
                dst.write(out.astype(np.float32), window=win)


def process_soil_folder(folder_path, gsde_intervals, mesh_intervals, soil_properties):
    W = calculate_weights(gsde_intervals, mesh_intervals)
    save_weights_to_csv(W, gsde_intervals, mesh_intervals, folder_path)
    for prop in soil_properties:
        # skip products of a previous run (original could re-weight its own output)
        matches = [m for m in glob.glob(os.path.join(folder_path, f"*{prop}*.tif")) if "_mesh_weighted" not in m]
        if not matches:
            continue
        src = sorted(matches)[0]
        apply_weights_to_geotiff(src, os.path.join(folder_path, f"{os.path.splitext(os.path.basename(src))[0]}_mesh_weighted.tif"),
                                 mesh_intervals, W)


# =============================================================================
# 10. Misc geometry / hydrology helpers
# =============================================================================
def calculate_polygon_areas(vector_in, infield, target_crs_epsg, vector_out=None):
    """Polygon area (m2 in target CRS) stored in `infield`; geometry is NOT round-tripped through the CRS."""
    gdf = _as_gdf(vector_in)
    gdf[infield] = gdf.to_crs(target_crs_epsg).geometry.area.to_numpy()
    if vector_out:
        gdf.to_file(vector_out)
    return gdf


def _overlap_fraction(gdf1, gdf2, target_crs, field):
    a = gdf1.to_crs(target_crs).geometry.to_numpy()
    b = gdf2.to_crs(target_crs).geometry.to_numpy()
    a, b = shapely.make_valid(a), shapely.make_valid(b)
    b = b[~shapely.is_missing(b) & ~shapely.is_empty(b)]
    area = shapely.area(a)
    inter = np.zeros(len(a))
    if len(b):
        li, ri = shapely.STRtree(b).query(a, predicate="intersects")
        if li.size:
            o = np.argsort(li, kind="stable")
            li, ri = li[o], ri[o]
            starts = np.flatnonzero(np.r_[True, li[1:] != li[:-1]])
            for s, e in zip(starts, np.r_[starts[1:], len(li)]):
                i = li[s]
                inter[i] = shapely.area(shapely.intersection(a[i], shapely.union_all(b[ri[s:e]])))
    out = gdf1.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        out[field] = np.where(area > 0, inter / area, 0.0)
    return out


def add_intersection_fraction(vector_in1, vector_in2, target_crs_epsg, infield):
    """Fraction of every polygon of layer 1 covered by layer 2 (overlaps in layer 2 are not double counted)."""
    return _overlap_fraction(_as_gdf(vector_in1), _as_gdf(vector_in2), target_crs_epsg, infield)


def flag_by_overlap_fraction(polygon_file, overlap_file, output_crs_epsg, threshold_fraction,
                             fraction_field="overlap_frac", flag_field="overlap_flag"):
    """Overlap fraction + flag (1 if fraction < threshold else 2)."""
    out = _overlap_fraction(_as_gdf(polygon_file), _as_gdf(overlap_file), output_crs_epsg, fraction_field)
    out[flag_field] = np.where(out[fraction_field] < threshold_fraction, 1, 2)
    return out


def convert_facc_river_network(input_file, output_file, threshold, compression="deflate"):
    """Flow accumulation >= threshold -> per-cell river length (m); NaN elsewhere. Block-wise."""
    with rasterio.open(input_file) as src:
        projected = bool(src.crs is not None and src.crs.is_projected)
        print(f"{'Projected' if projected else 'Geographic'} CRS detected ({src.crs}).")
        tr = src.transform
        prof = _out_profile(src.profile, dtype="float32", count=1, nodata=np.nan, compress=compression)
        with rasterio.open(output_file, "w", **prof) as dst:
            for _, win in src.block_windows(1):
                data = src.read(1, window=win).astype(np.float32)
                if src.nodata is not None:
                    data[data == src.nodata] = np.nan
                with np.errstate(invalid="ignore"):
                    valid = data >= threshold
                out = np.full(data.shape, np.nan, np.float32)
                if projected:
                    out[valid] = np.hypot(abs(tr.a), abs(tr.e))
                else:
                    lat = tr.f + (win.row_off + np.arange(win.height) + 0.5) * tr.e      # row CENTRE latitude
                    dx = np.cos(np.deg2rad(lat))[:, None] * 111320.0 * abs(tr.a)
                    dy = 111320.0 * abs(tr.e)
                    rl = np.hypot(np.broadcast_to(dx, data.shape), dy)
                    out[valid] = rl[valid]
                dst.write(out, 1, window=win)


def build_lapse_operator(gdf, max_knn=30, min_dz=50.0, max_dz=3000.0, min_neighbours=5,
                         lat_col="lat", lon_col="lon", elev_col="CaSR_Elvn"):
    """
    Dynamic lapse-rate operators (vectorised over all cells, no Python loop over cells).
    Adds: aregcoef, bregcoef, nneigh, scale, neighboridx, distweight, elevweight.
    CAUTION: cells with non-finite lat/lon/elevation are dropped, and neighbour indices are
    0-based positions in the *returned* frame.
    """
    from scipy.spatial import cKDTree
    lat, lon, elev = (gdf[c].to_numpy(float) for c in (lat_col, lon_col, elev_col))
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(elev)
    if not ok.all():
        warnings.warn(f"{(~ok).sum()} cells with non-finite lat/lon/elevation were dropped; "
                      "neighbour indices refer to the filtered frame.")
    gdf = gdf.loc[ok].copy()
    lat, lon, elev = lat[ok], lon[ok], elev[ok]
    n = len(lat)
    if n < 2:
        raise RuntimeError("Need at least 2 points")
    knn = min(max_knn, n - 1)
    print(f"Points = {n}\nKNN    = {knn}")
    xy = np.column_stack((lon * np.cos(np.deg2rad(lat.mean())) * 111320.0, lat * 110540.0))
    dist, neigh = cKDTree(xy).query(xy, k=knn + 1, workers=-1)
    dist, neigh = dist[:, 1:], neigh[:, 1:]

    ez = elev[neigh]
    dz = np.abs(ez - elev[:, None])
    keep = (dz >= min_dz) & (dz <= max_dz)
    good = keep.sum(1) >= min_neighbours
    keep &= good[:, None]
    scale = np.where(good, np.maximum(10000.0, 0.5 * np.where(keep, dist, 0).max(1)), 0.0)
    w = np.where(keep, np.exp(-(dist / np.where(scale > 0, scale, 1.0)[:, None]) ** 2), 0.0)
    sw, swz, swzz = w.sum(1), (w * ez).sum(1), (w * ez ** 2).sum(1)
    den = sw * swzz - swz ** 2
    good &= np.abs(den) >= 1e-12
    keep &= good[:, None]
    w = np.where(keep, w, 0.0)
    d_ = np.where(good, den, 1.0)
    nuse = keep.sum(1)

    order = np.argsort(~keep, axis=1, kind="stable")                   # valid neighbours first, order kept
    pack = lambda a: np.take_along_axis(a, order, axis=1)
    idx_p, w_p, ew_p = pack(neigh), pack(w), pack(w * ez)
    gdf["aregcoef"] = np.where(good, sw / d_, 0.0).astype(np.float32)
    gdf["bregcoef"] = np.where(good, swz / d_, 0.0).astype(np.float32)
    gdf["nneigh"] = nuse.astype(np.int32)
    gdf["scale"] = scale.astype(np.float32)
    k = nuse.tolist()
    gdf["neighboridx"] = [tuple(r[:m]) for r, m in zip(idx_p.tolist(), k)]
    gdf["distweight"] = [tuple(r[:m]) for r, m in zip(w_p.tolist(), k)]
    gdf["elevweight"] = [tuple(r[:m]) for r, m in zip(ew_p.tolist(), k)]
    print("Lapse-rate operators added to GeoDataFrame")
    return gdf


def dissolve_fill_voids(data, tolerance=0):
    """Dissolve polygons and remove every interior hole."""
    gdf = _as_gdf(data)
    g = gdf.geometry.to_numpy()
    g = g[~shapely.is_missing(g) & ~shapely.is_empty(g)]
    if not len(g):
        raise ValueError("Input contains no valid geometries.")
    if tolerance > 0:
        g = shapely.simplify(g, tolerance, preserve_topology=True)
    merged = shapely.union_all(shapely.make_valid(g))
    parts = [merged] if merged.geom_type == "Polygon" else list(getattr(merged, "geoms", []))
    polys = [Polygon(p.exterior) for p in parts if p.geom_type == "Polygon"]
    if not polys:
        raise ValueError("Dissolve produced no polygons.")
    return gpd.GeoDataFrame(geometry=[shapely.union_all(polys)], crs=gdf.crs)   # union: islands inside filled holes


# =============================================================================
# 11a. Project DEM -> Derive slope/aspect with GDAL (alternative to 11b)
# =============================================================================
def project_dem_derive_slope_aspect(dem_path, elevation_out, slope_out, aspect_out, tar_crs="ESRI:102009", reproject_to_4326=False):
    """
    Reproject a geographic DEM to `tar_crs` (projected DEMs are used as is), compute Horn slope
    and aspect with the GDAL Python API (no 'gdaldem' executable needed) and optionally
    reproject both to EPSG:4326 (nearest neighbour).
    """
    ds = gdal.Open(dem_path)
    wkt = ds.GetProjection()
    ds = None
    if not wkt:
        raise RuntimeError("Input DEM does not have a defined CRS.")
    srs = osr.SpatialReference(wkt=wkt)
    gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS")
    gdal.SetCacheMax(2048)
    co = ["COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER", "TILED=YES"]
    cb = gdal.TermProgress_nocb
    if srs.IsProjected():
        terrain_dem, proc_crs = dem_path, wkt
    elif srs.IsGeographic():
        gdal.Warp(elevation_out, dem_path, format="GTiff", dstSRS=tar_crs, multithread=True,
                  warpOptions=["NUM_THREADS=ALL_CPUS"], creationOptions=co, callback=cb)
        terrain_dem, proc_crs = elevation_out, tar_crs
    else:
        raise RuntimeError("Input DEM CRS is neither projected nor geographic.")

    with tempfile.TemporaryDirectory(prefix="dem_processing_") as tmp:
        for mode, out in (("slope", slope_out), ("aspect", aspect_out)):
            tgt = os.path.join(tmp, f"{mode}.tif") if reproject_to_4326 else out
            gdal.DEMProcessing(tgt, terrain_dem, mode, alg="Horn", computeEdges=True,
                               creationOptions=co, callback=cb)
            if reproject_to_4326:
                gdal.Warp(out, tgt, format="GTiff", srcSRS=proc_crs, dstSRS="EPSG:4326",
                          multithread=True, creationOptions=co, callback=cb)
    return {"elevation": terrain_dem, "slope": slope_out, "aspect": aspect_out}

# =============================================================================
# 11b. Function that calculate Slope, Aspect, Curvature (Liston2006) and sky view factor (SVF) (Dozier & Frew 1990)
# =============================================================================
"""
DEM -> elevation, slope, aspect and sky view factor (SVF) in one tiled pass,
on the DEM's OWN grid and CRS (nothing is reprojected or resampled).

Geographic (lat/lon) DEM:
  cell sizes are computed in metres per row from latitude on the CRS's ellipsoid
  (non-square, varying with latitude); ray directions and distances in the SVF use
  them. Grid north IS true north, so aspect needs no correction.

Projected DEM:
  1. slope / aspect with the nominal cell size and GRID north (Horn)
  2. SVF from that slope/aspect (the rays run along the raster axes, so SVF needs the
     same grid frame -> it is computed BEFORE any correction)
  3. slope/aspect then corrected: ground-scale (projection distortion removed) and
     grid convergence (aspect relative to TRUE north). Horn's gradients are linear in
     1/cell-size, so correcting afterwards equals using ground cell sizes from the start.

Curvature (Liston & Elder 2006, MicroMet) is computed in the same tile pass.
  The stencil is defined by a GROUND length scale eta (metres): each row uses its own
  offsets  ix = round(eta/dx), iy = round(eta/dy)  and the curvature is
        sum over the 8 neighbours k of (z - z_k) / (16 * d_k),
  with d_k the ground distance to neighbour k. For square cells this is exactly the
  classic MicroMet stencil; for geographic grids (non-square, latitude-dependent
  cells) the stencil stays physically isotropic. eta can be estimated automatically.

  For very large DEMs, with optional automatic eta estimation
    # the curvature is then scaled such that −0.5 ≤ Ωc ≤ 0.5 over the simulation domain
    # normalization : str
    # Curvature normalization method.
    # "none"
    #    No normalization (raw curvature).

    # "Liston2006"
    #    SnowModel source-code normalization:
    #    curvature /= (2 * max(abs(curvature)))

    # "range"
    #    Range normalization:
    #    maps Cmin -> -0.5 and Cmax -> +0.5
    # recommended default value: curve_len_scale = 200.0

    # (recommended default value: slopewt = 0.42)
    # (recommended default value: curvewt = 0.42)
    # slopewt = 0.25
    # curvewt = 0.75

Outputs (each optional: pass None to skip): slope in degrees (0-90); aspect in
degrees (0-360, downslope direction, clockwise from north, nodata where flat);
SVF (0-1); curvature (1/m, raw or normalized).
"""
import gc
import math
import os
import time
import warnings
from contextlib import ExitStack

import numpy as np
import rasterio
from numba import njit, prange
from osgeo import gdal, osr
from rasterio.windows import Window

gdal.UseExceptions()

NODATA = -9999.0

# ----------------------------------------------------------------------------
# CRS helpers
# ----------------------------------------------------------------------------
def get_dataset_srs(path, fallback_crs=None):
    """Return the raster's own SRS; fall back to `fallback_crs` if it has none."""
    ds = gdal.Open(path)
    wkt = ds.GetProjection()
    ds = None
    srs = osr.SpatialReference()
    if wkt:
        srs.ImportFromWkt(wkt)
    elif fallback_crs:
        srs.SetFromUserInput(fallback_crs)
    else:
        raise ValueError(f"{path} has no CRS and no fallback CRS was given.")
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


def is_geographic(srs):
    return bool(srs.IsGeographic())


def _creation_options(creation_options, dtype):
    """Default compression options; PREDICTOR=3 for floats, 2 for integers."""
    if creation_options is not None:
        return list(creation_options)
    is_float = dtype in (gdal.GDT_Float32, gdal.GDT_Float64)
    return ["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER",
            "PREDICTOR=3" if is_float else "PREDICTOR=2"]


def _cell_sizes_m(srs, gt, rows):
    """
    Ground size of a pixel in metres as per-row arrays (dx_rows, dy_rows).
    Geographic: from latitude on the CRS's ellipsoid (dx shrinks with cos(lat),
    dy varies slightly). Projected: constant nominal size in CRS linear units -> m.
    """
    xres, yres = abs(gt[1]), abs(gt[5])
    if is_geographic(srs):
        k = srs.GetAngularUnits()                       # radians per CRS unit
        a, e2 = _ellipsoid(srs)
        lat = (gt[3] - (np.arange(rows) + 0.5) * yres) * k           # radians
        s2 = np.sin(lat) ** 2
        n_rad = a / np.sqrt(1.0 - e2 * s2)                           # prime vertical
        m_rad = a * (1.0 - e2) / (1.0 - e2 * s2) ** 1.5              # meridional
        return n_rad * np.cos(lat) * xres * k, m_rad * yres * k
    unit = srs.GetLinearUnits()
    return np.full(rows, xres * unit), np.full(rows, yres * unit)


# ----------------------------------------------------------------------------
# Convergence and ground cell size on a coarse lattice (projected rasters)
# ----------------------------------------------------------------------------
def _ellipsoid(srs):
    a = srs.GetSemiMajor()
    invf = srs.GetInvFlattening()
    f = 1.0 / invf if invf else 0.0
    return a, f * (2.0 - f)


def _projected_lattice(srs, gt, cols, rows, step=256, delta_deg=1e-4):
    """
    Sampled every `step` pixels (both vary smoothly):
      theta : azimuth of TRUE north in the grid (deg, clockwise from grid north)
      dx, dy: GROUND size (m) of one pixel along grid x / y
    Measured through PROJ, so valid for any projection and ellipsoid.
    """
    geo = srs.CloneGeogCS()
    geo.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    fwd = osr.CoordinateTransformation(srs, geo)    # grid -> lon/lat
    inv = osr.CoordinateTransformation(geo, srs)    # lon/lat -> grid

    nx = max(2, min(cols, int(np.ceil(cols / step)) + 1))
    ny = max(2, min(rows, int(np.ceil(rows / step)) + 1))
    col_nodes = np.linspace(0, cols - 1, nx)
    row_nodes = np.linspace(0, rows - 1, ny)
    cc, rr = np.meshgrid(col_nodes, row_nodes)
    X = (gt[0] + (cc + 0.5) * gt[1]).ravel()
    Y = (gt[3] + (rr + 0.5) * gt[5]).ravel()

    def to_lonlat(px, py):
        out = np.array(fwd.TransformPoints(np.column_stack([px, py]).tolist()))
        return out[:, 0], out[:, 1]

    lon, lat = to_lonlat(X, Y)
    north = np.array(inv.TransformPoints(
        np.column_stack([lon, np.minimum(lat + delta_deg, 90.0)]).tolist()))
    theta = np.degrees(np.arctan2(north[:, 0] - X, north[:, 1] - Y))

    a, e2 = _ellipsoid(srs)
    phi = np.radians(lat)
    s2 = np.sin(phi) ** 2
    n_rad = a / np.sqrt(1.0 - e2 * s2)
    m_rad = a * (1.0 - e2) / (1.0 - e2 * s2) ** 1.5

    def ground(x1, y1, x2, y2):
        lo1, la1 = to_lonlat(x1, y1)
        lo2, la2 = to_lonlat(x2, y2)
        dlon = (lo2 - lo1 + 180.0) % 360.0 - 180.0
        return np.hypot(n_rad * np.cos(phi) * np.radians(dlon),
                        m_rad * np.radians(la2 - la1))

    hx, hy = abs(gt[1]) / 2.0, abs(gt[5]) / 2.0
    shape = (ny, nx)
    fields = {"theta": theta.reshape(shape),
              "dx": ground(X - hx, Y, X + hx, Y).reshape(shape),
              "dy": ground(X, Y + hy, X, Y - hy).reshape(shape)}
    return row_nodes, col_nodes, fields


def _interp_window(lattice, name, r0, r1, c0, c1):
    """Bilinearly interpolate a lattice field to pixel rows r0:r1, cols c0:c1."""
    row_nodes, col_nodes, fields = lattice
    v = fields[name]
    rows_idx = np.arange(r0, r1)
    t_rows = np.column_stack([np.interp(rows_idx, row_nodes, v[:, j])
                              for j in range(v.shape[1])])
    pos = np.interp(np.arange(c0, c1), col_nodes, np.arange(len(col_nodes)))
    i0 = np.clip(np.floor(pos).astype(int), 0, len(col_nodes) - 2)
    w = (pos - i0)[None, :]
    return t_rows[:, i0] * (1 - w) + t_rows[:, i0 + 1] * w


# ----------------------------------------------------------------------------
# Numba kernels
# ----------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def _slope_aspect_tile(dem, dx_rows, dy_rows, top, left, h, w):
    """
    Horn slope / downslope aspect (radians, clockwise from grid north; true north on
    a geographic grid) for the h x w core of `dem` (tile + halo).
    Each of the three window rows uses its own east-west pixel size, and the
    north-south distances are those between row centres, so geographic grids
    (cell size varying with latitude) are handled exactly. For a projected DEM
    dx_rows/dy_rows are constant and this reduces to the standard Horn formula.
    Edges replicated; NaN neighbours take the centre value; aspect NaN on flat cells.
    """
    nrows, ncols = dem.shape
    slp = np.full((h, w), np.nan, dtype=np.float32)
    asp = np.full((h, w), np.nan, dtype=np.float32)
    for r in prange(h):
        i = r + top
        im = max(i - 1, 0)
        ip = min(i + 1, nrows - 1)
        dx_n = dx_rows[im]
        dx_c = dx_rows[i]
        dx_s = dx_rows[ip]
        dy_n = 0.5 * (dy_rows[im] + dy_rows[i])      # north-south distances between
        dy_s = 0.5 * (dy_rows[i] + dy_rows[ip])      # row centres
        for c in range(w):
            j = c + left
            z0 = dem[i, j]
            if np.isnan(z0):
                continue
            jm = max(j - 1, 0)
            jp = min(j + 1, ncols - 1)
            z1 = dem[im, jm]
            z2 = dem[im, j]
            z3 = dem[im, jp]
            z4 = dem[i, jm]
            z6 = dem[i, jp]
            z7 = dem[ip, jm]
            z8 = dem[ip, j]
            z9 = dem[ip, jp]
            if np.isnan(z1): z1 = z0
            if np.isnan(z2): z2 = z0
            if np.isnan(z3): z3 = z0
            if np.isnan(z4): z4 = z0
            if np.isnan(z6): z6 = z0
            if np.isnan(z7): z7 = z0
            if np.isnan(z8): z8 = z0
            if np.isnan(z9): z9 = z0
            gx = ((float(z3) - float(z1)) / (8.0 * dx_n)
                  + 2.0 * (float(z6) - float(z4)) / (8.0 * dx_c)
                  + (float(z9) - float(z7)) / (8.0 * dx_s))                 # uphill east
            gn = ((float(z1) + 2.0 * float(z2) + float(z3))
                  - (float(z7) + 2.0 * float(z8) + float(z9))) / (4.0 * (dy_n + dy_s))  # uphill north
            slp[r, c] = math.atan(math.sqrt(gx * gx + gn * gn))
            if gx != 0.0 or gn != 0.0:
                a = math.atan2(-gx, -gn)
                if a < 0.0:
                    a += 2.0 * math.pi
                asp[r, c] = a
    return slp, asp


@njit(cache=True)
def _full_neighbourhood(dem, i, j):
    """True if (i, j) is off the DEM border and has no NaN neighbour
    (the NA rule of raster::terrain, used when r_compat=True)."""
    nrows, ncols = dem.shape
    if i < 1 or j < 1 or i > nrows - 2 or j > ncols - 2:
        return False
    for di in range(-1, 2):
        for dj in range(-1, 2):
            if np.isnan(dem[i + di, j + dj]):
                return False
    return True


@njit(cache=True)
def _ray(dem, i, j, dXa, dYa, dx_rows, dy_rows, max_dist, max_steps):
    """One azimuth: 1 cell per step along the major axis, round() offsets,
    horizon >= 0, first step with dist >= max_dist still included.
    dist is the STRAIGHT-LINE ground distance from the origin to the sampled cell,
    using the mean cell size of the rows involved (exact enough over max_dist and
    needed for geographic grids, where cell size varies with latitude)."""
    nrows, ncols = dem.shape
    z0 = float(dem[i, j])
    best = 0.0
    nvalid = 0
    for k in range(1, max_steps + 1):
        di = int(np.rint(k * dYa))
        dj = int(np.rint(k * dXa))
        ii = i - di
        jj = j + dj
        if ii < 0 or ii >= nrows or jj < 0 or jj >= ncols:
            break
        dx = 0.5 * (dx_rows[i] + dx_rows[ii])
        dy = 0.5 * (dy_rows[i] + dy_rows[ii])
        dist = math.sqrt((di * dy) ** 2 + (dj * dx) ** 2)
        z = dem[ii, jj]
        if not np.isnan(z):
            nvalid += 1
            a = math.atan2(float(z) - z0, dist)
            if a > best:
                best = a
        if dist >= max_dist:
            break
    return best, nvalid


@njit(parallel=True, cache=True)
def _svf_tile(dem, slope, aspect, dx_rows, dy_rows, top, left, h, w, azimuths,
              max_dist, max_steps, r_compat):
    """
    Dozier & Frew (1990) sky view factor of a tilted surface:
      V = 1/(2 pi) * int[ cosS sin^2(Hz) + sinS cos(phi-A) (Hz - sinHz cosHz) ] dphi
    with Hz the horizon angle from zenith; with horizon ELEVATION H = pi/2 - Hz:
      cosS cos^2(H) + sinS cos(phi-A) (pi/2 - H - sinH cosH).
    slope/aspect: (h, w) radians in the same frame as the ray azimuths (grid north;
    equal to true north on a geographic grid). dx_rows/dy_rows: cell size (m) per row,
    so non-square cells (geographic grids) are handled: each ground azimuth is turned
    into a step in cell units before marching one cell per step along the major axis.
    """
    nang = azimuths.shape[0]
    sinA = np.sin(azimuths)
    cosA = np.cos(azimuths)
    svf = np.full((h, w), np.nan, dtype=np.float32)
    for r in prange(h):
        i = r + top
        dx = dx_rows[i]
        dy = dy_rows[i]
        for c in range(w):
            j = c + left
            if np.isnan(dem[i, j]):
                continue
            s = float(slope[r, c])
            if np.isnan(s):
                continue
            if r_compat and not _full_neighbourhood(dem, i, j):
                continue
            asp = float(aspect[r, c])
            if np.isnan(asp):               # flat: aspect irrelevant (sinS = tanS = 0)
                asp = 0.0
            sl_c = math.cos(s)
            sl_s = math.sin(s)
            t_sl = math.tan(s)
            acc = 0.0
            bad = False
            for a in range(nang):
                ex = sinA[a] / dx                   # ground azimuth -> cell units
                ey = cosA[a] / dy
                mm = max(abs(ex), abs(ey))
                best, nv = _ray(dem, i, j, ex / mm, ey / mm, dx_rows, dy_rows, max_dist, max_steps)
                if nv == 0 and r_compat:
                    bad = True
                    break
                ca = math.cos(azimuths[a] - asp)
                hor_min = -math.atan(t_sl * ca)      # horizon of the slope plane itself
                H = best if best > hor_min else hor_min
                cH = math.cos(H)
                sH = math.sin(H)
                acc += sl_c * cH * cH + sl_s * ca * (math.pi / 2 - H - sH * cH)
            if not bad:
                svf[r, c] = acc / nang
    return svf


# ----------------------------------------------------------------------------
# Curvature (Liston & Elder 2006) with a ground-distance stencil
# ----------------------------------------------------------------------------
@njit(parallel=True, cache=True)   # no fastmath: it breaks NaN checks
def _curvature_tile(z, ix_rows, iy_rows, dx_rows, dy_rows, top, left, h, w):
    """
    curvature = sum_k (z - z_k) / (16 d_k) over the 8 neighbours at offsets
    (+-iy rows, +-ix cols), d_k = ground distance (m) to neighbour k.
    ix/iy/dx/dy are per row of `z` (tile + halo). Missing neighbour -> centre value
    (like edge replication). Output: float32 (h, w), NaN on nodata.
    """
    nrows, ncols = z.shape
    out = np.full((h, w), np.nan, dtype=np.float32)
    for r in prange(h):
        i = r + top
        ix = ix_rows[i]
        iy = iy_rows[i]
        d_ew = ix * dx_rows[i]
        d_ns = iy * dy_rows[i]
        d_dg = math.sqrt(d_ew * d_ew + d_ns * d_ns)
        k_ew = 1.0 / (16.0 * d_ew)
        k_ns = 1.0 / (16.0 * d_ns)
        k_dg = 1.0 / (16.0 * d_dg)
        im = max(i - iy, 0)
        ip = min(i + iy, nrows - 1)
        for c in range(w):
            j = c + left
            zc = z[i, j]
            if np.isnan(zc):
                continue
            jm = max(j - ix, 0)
            jp = min(j + ix, ncols - 1)
            n = z[im, j]
            s_ = z[ip, j]
            zw = z[i, jm]
            ze = z[i, jp]
            nw = z[im, jm]
            ne = z[im, jp]
            sw = z[ip, jm]
            se = z[ip, jp]
            if np.isnan(n):  n = zc
            if np.isnan(s_): s_ = zc
            if np.isnan(zw): zw = zc
            if np.isnan(ze): ze = zc
            if np.isnan(nw): nw = zc
            if np.isnan(ne): ne = zc
            if np.isnan(sw): sw = zc
            if np.isnan(se): se = zc
            out[r, c] = ((2.0 * zc - n - s_) * k_ns
                         + (2.0 * zc - zw - ze) * k_ew
                         + (4.0 * zc - nw - ne - sw - se) * k_dg)
    return out


def estimate_curve_len_scale(raster_path, dx_rows, dy_rows, sample_factor=5, window_px=768, 
                             n_windows=40, smooth_sigma=1.5, max_points=20000, min_valid_frac=0.5, 
                             min_eta=2.0, max_eta=1000.0, seed=0):
    """
    Estimate eta (m) as the median nearest ridge<->valley distance, pooled over
    randomly placed windows (one in memory at a time). Distances are in metres:
    dx_rows/dy_rows (per-row cell size, m) convert pixel offsets, so it works on
    geographic grids as well.
    """
    from scipy.ndimage import (binary_erosion, distance_transform_edt,
                               gaussian_filter, laplace)
    from scipy.spatial import cKDTree

    print("\n" + "=" * 65)
    print("AUTOMATIC MICROMET ETA ESTIMATION")
    print("=" * 65)
    rng = np.random.default_rng(seed)
    f = int(sample_factor)
    pooled = []
    used = 0

    with rasterio.open(raster_path) as src:
        nodata = src.nodata
        out_r = min(window_px, src.height // f)
        out_c = min(window_px, src.width // f)
        span_r, span_c = out_r * f, out_c * f
        pad = int(math.ceil(3 * smooth_sigma)) + 1
        print(f"Window: {span_c}x{span_r} native px -> {out_c}x{out_r} averaged px")

        for _ in range(n_windows * 10):
            if used >= n_windows:
                break
            r0 = int(rng.integers(0, src.height - span_r + 1))
            c0 = int(rng.integers(0, src.width - span_c + 1))
            z = src.read(1, window=Window(c0, r0, span_c, span_r)).astype(np.float32)
            if nodata is not None and not np.isnan(nodata):
                z[z == np.float32(nodata)] = np.nan

            ok = ~np.isnan(z)                      # NaN-aware block average
            zs = np.where(ok, z, 0.0).reshape(out_r, f, out_c, f).sum(axis=(1, 3), dtype=np.float64)
            cnt = ok.reshape(out_r, f, out_c, f).sum(axis=(1, 3))
            del z, ok
            zs = np.where(cnt >= 0.5 * f * f, zs / np.maximum(cnt, 1), np.nan)

            valid = ~np.isnan(zs)
            if valid.mean() < min_valid_frac:
                continue
            if not valid.all():                    # fill nodata, exclude it later
                idx = distance_transform_edt(~valid, return_distances=False,
                                             return_indices=True)
                zs = zs[tuple(idx)]
            lap = laplace(gaussian_filter(zs.astype(np.float32), smooth_sigma))
            good = binary_erosion(valid, iterations=pad, border_value=0)
            vals = lap[good]
            if vals.size < 1000:
                continue
            hi, lo = np.percentile(vals, [90, 10])
            if hi <= lo:
                continue
            valleys = np.argwhere(good & (lap > hi))   # centre below neighbours
            ridges = np.argwhere(good & (lap < lo))
            if len(valleys) < 10 or len(ridges) < 10:
                continue
            if len(valleys) > max_points:
                valleys = valleys[rng.choice(len(valleys), max_points, replace=False)]
            if len(ridges) > max_points:
                ridges = ridges[rng.choice(len(ridges), max_points, replace=False)]

            # averaged-pixel (row, col) -> metres, using this window's mean cell size
            scale = np.array([dy_rows[r0:r0 + span_r].mean() * f,
                              dx_rows[r0:r0 + span_r].mean() * f])
            v_xy, r_xy = valleys * scale, ridges * scale
            d1 = cKDTree(v_xy).query(r_xy)[0]
            d2 = cKDTree(r_xy).query(v_xy)[0]
            pooled.append(np.concatenate([d1, d2]))
            used += 1

    if not pooled:
        print("WARNING: no usable windows found. Falling back to eta = 200 m.")
        return 200.0
    d = np.concatenate(pooled)
    eta_raw = float(np.median(d))
    eta = min(max_eta, max(min_eta, eta_raw))
    q25, q75 = np.percentile(d, [25, 75])
    print(f"Windows used:       {used}")
    print(f"Spacing quartiles:  {q25:.1f} / {eta_raw:.1f} / {q75:.1f} m")
    print(f"Estimated eta:      {eta:.3f} m (limits {min_eta}-{max_eta} m)")
    print("=" * 65)
    return eta


# ----------------------------------------------------------------------------
# Post-SVF correction of slope / aspect
# ----------------------------------------------------------------------------
def _correct_and_convert(slp, asp, lattice, nom_dx, nom_dy, r0, c0,
                         scale_correction, true_north, strip=512):
    """
    slp/asp: grid-frame radians (NaN = nodata / flat aspect), nominal cell size.
    Returns slope and aspect in degrees (float32, NODATA where invalid/flat):
      gradient components are rescaled by nominal/ground cell size (scale), and the
      aspect is rotated from grid north to true north (convergence).
    """
    h, w = slp.shape
    out_s = np.full((h, w), NODATA, dtype=np.float32)
    out_a = np.full((h, w), NODATA, dtype=np.float32)
    use_lat = lattice is not None and (scale_correction or true_north)
    for s0 in range(0, h, strip):
        s1 = min(s0 + strip, h)
        S = slp[s0:s1].astype(np.float64)
        A = asp[s0:s1].astype(np.float64)
        valid = ~np.isnan(S)
        flat = valid & np.isnan(A)
        with np.errstate(invalid="ignore"):
            if use_lat:
                t = np.tan(S)
                Af = np.where(np.isnan(A), 0.0, A)
                gx = -t * np.sin(Af)                    # uphill east (grid)
                gn = -t * np.cos(Af)                    # uphill north (grid)
                if scale_correction:
                    gx *= nom_dx / _interp_window(lattice, "dx", r0 + s0, r0 + s1, c0, c0 + w)
                    gn *= nom_dy / _interp_window(lattice, "dy", r0 + s0, r0 + s1, c0, c0 + w)
                S2 = np.arctan(np.hypot(gx, gn))
                A2 = np.arctan2(-gx, -gn)
                if true_north:
                    A2 = A2 - np.radians(_interp_window(lattice, "theta",
                                                        r0 + s0, r0 + s1, c0, c0 + w))
            else:
                S2, A2 = S, A
            slope_deg = np.degrees(S2).astype(np.float32)
            aspect_deg = (np.degrees(A2) % 360.0).astype(np.float32)
        aspect_deg[aspect_deg >= 360.0] = 0.0           # float32 rounding guard
        aspect_deg[flat | ~valid] = NODATA
        slope_deg[~valid] = NODATA
        out_s[s0:s1] = slope_deg
        out_a[s0:s1] = aspect_deg
    return out_s, out_a


def _process_tile(dem, dx_rows, dy_rows, top, left, h, w, azimuths,
                  max_dist, r_compat, lattice, r0, c0,
                  scale_correction, true_north, do_svf=True, do_slope=True):
    """SVF first (grid frame), then correct slope/aspect (projected DEMs only, i.e.
    when `lattice` is given). Returns svf, slope_deg, aspect_deg (None if not asked)."""
    slp, asp = _slope_aspect_tile(dem, dx_rows, dy_rows, top, left, h, w)
    svf = None
    if do_svf:
        max_steps = int(math.ceil(max_dist / min(dx_rows.min(), dy_rows.min()))) + 2
        svf = _svf_tile(dem, slp, asp, dx_rows, dy_rows, top, left, h, w,
                        azimuths, float(max_dist), max_steps, r_compat)
        svf[np.isnan(svf)] = NODATA
    slope_deg = aspect_deg = None
    if do_slope:
        slope_deg, aspect_deg = _correct_and_convert(
            slp, asp, lattice, float(dx_rows[0]), float(dy_rows[0]), r0, c0,
            scale_correction, true_north)
    return svf, slope_deg, aspect_deg

# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def generate_slope_aspect_curvature_svf(input_path, output_slope_path=None, output_aspect_path=None,
                                        output_svf_path=None, output_curvature_path=None,
                                        src_crs=None, n_angles=32, max_dist=1000, tile_size=4096,
                                        z_factor=1.0, r_compat=True,
                                        true_north=True, scale_correction=True,
                                        curve_len_scale=None, curvature_normalization="none",
                                        eta_sample_factor=5, eta_window_px=768, eta_n_windows=40,
                                        eta_smooth_sigma=1.5, eta_max_points=20000,
                                        min_eta=2.0, max_eta=1000.0,
                                        creation_options=None, lattice_step=256):
    """
    Slope, aspect, SVF and curvature from a DEM, in one tiled pass, on the DEM's own
    grid and CRS. Any output path left as None is skipped (SVF is the expensive one).

    Geographic DEM : used as is; per-latitude cell sizes in metres (see module doc).
    Projected DEM  : SVF first, then ground-scale and convergence corrections of
                     slope/aspect (true_north / scale_correction switch them off).
    src_crs      : used only if the input file has no CRS.
    max_dist     : SVF horizon search distance in metres.
    z_factor     : converts elevation units to metres (e.g. 0.3048 for feet).
    r_compat     : SVF is NA on the raster border and next to nodata (as terrain()).
    curve_len_scale : eta in metres; None = estimate automatically (eta_* settings).
    curvature_normalization : 'none' | 'Liston2006' (c / (2 max|c|)) | 'range'
                     (min -> -0.5, max -> +0.5). Normalization needs a second pass.
    Returns a dict with the output paths and the eta / stencil actually used.
    """
    normalization = curvature_normalization.lower()
    if normalization not in ("none", "liston2006", "range"):
        raise ValueError("curvature_normalization must be 'none', 'Liston2006' or 'range'")
    if tile_size % 256:
        raise ValueError("tile_size should be a multiple of 256 (output block size)")
    want_svf = output_svf_path is not None
    want_slope = output_slope_path is not None or output_aspect_path is not None
    want_curv = output_curvature_path is not None
    if not (want_svf or want_slope or want_curv):
        raise ValueError("No output requested.")

    azimuths = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    srs = get_dataset_srs(input_path, src_crs)
    geographic = is_geographic(srs)
    info = {"slope": output_slope_path, "aspect": output_aspect_path,
            "svf": output_svf_path, "curvature": output_curvature_path}

    with ExitStack() as stack:
        src = stack.enter_context(rasterio.open(input_path))
        t = src.transform
        if t.b != 0 or t.d != 0 or t.e >= 0:
            raise ValueError("Only north-up, unrotated rasters are supported.")
        dx_all, dy_all = _cell_sizes_m(srs, t.to_gdal(), src.height)
        nodata = src.nodata

        # -- curvature stencil: eta (ground length) -> per-row offsets ----------
        halo = 3                                              # slope needs 1
        if want_svf:
            halo = max(halo, int(math.ceil(max_dist / min(dx_all.min(), dy_all.min()))) + 3)
        if want_curv:
            if curve_len_scale is None:
                eta = estimate_curve_len_scale(
                    input_path, dx_all, dy_all, sample_factor=eta_sample_factor,
                    window_px=eta_window_px, n_windows=eta_n_windows,
                    smooth_sigma=eta_smooth_sigma, max_points=eta_max_points,
                    min_eta=min_eta, max_eta=max_eta)
            else:
                eta = float(curve_len_scale)
                print(f"Using supplied eta: {eta:.3f} m")
            ix_all = np.maximum(1, np.floor(eta / dx_all + 0.5)).astype(np.int32)
            iy_all = np.maximum(1, np.floor(eta / dy_all + 0.5)).astype(np.int32)
            halo = max(halo, int(ix_all.max()), int(iy_all.max()))
            info.update(eta=eta, inc_x=(int(ix_all.min()), int(ix_all.max())),
                        inc_y=(int(iy_all.min()), int(iy_all.max())))
            print(f"eta {eta:.3f} m -> inc_x {info['inc_x']}, inc_y {info['inc_y']} "
                  f"(cells; stencil = ground distance eta, rounded to whole cells)")

        lattice = None
        if want_slope and not geographic and (true_north or scale_correction):
            try:
                lattice = _projected_lattice(srs, t.to_gdal(), src.width,
                                             src.height, step=lattice_step)
            except Exception as exc:
                warnings.warn(f"Could not build convergence/scale lattice ({exc}); "
                              "slope/aspect use nominal cell size and GRID north.")

        # -- writers -----------------------------------------------------------
        kw = {k.lower(): v for k, v in
              (o.split("=", 1) for o in _creation_options(creation_options,
                                                          gdal.GDT_Float32))}
        profile = src.profile.copy()
        profile.update(driver="GTiff", dtype="float32", count=1, nodata=NODATA,
                       crs=srs.ExportToWkt(), blockxsize=256, blockysize=256, **kw)
        raw_curv_path = (output_curvature_path if normalization == "none"
                         else output_curvature_path + ".raw.tmp.tif") if want_curv else None
        dst = {}
        for name, path in (("svf", output_svf_path), ("slope", output_slope_path),
                           ("aspect", output_aspect_path), ("curv", raw_curv_path)):
            if path is not None:
                dst[name] = stack.enter_context(rasterio.open(path, "w", **profile))

        # -- single pass over tiles ---------------------------------------------
        gmin, gmax = np.inf, -np.inf
        total = math.ceil(src.height / tile_size) * math.ceil(src.width / tile_size)
        done, t0 = 0, time.time()
        for r0 in range(0, src.height, tile_size):
            r1 = min(r0 + tile_size, src.height)
            for c0 in range(0, src.width, tile_size):
                c1 = min(c0 + tile_size, src.width)
                pr0, pr1 = max(0, r0 - halo), min(src.height, r1 + halo)
                pc0, pc1 = max(0, c0 - halo), min(src.width, c1 + halo)
                h, w = r1 - r0, c1 - c0
                top, left = r0 - pr0, c0 - pc0

                dem = src.read(1, window=Window(pc0, pr0, pc1 - pc0, pr1 - pr0)
                               ).astype(np.float32)
                if nodata is not None:
                    dem[dem == np.float32(nodata)] = np.nan
                if z_factor != 1.0:
                    dem *= np.float32(z_factor)

                empty = np.full((h, w), NODATA, dtype=np.float32)
                out = {"svf": empty, "slope": empty, "aspect": empty, "curv": empty}
                if not np.isnan(dem[top:top + h, left:left + w]).all():
                    if want_svf or want_slope:
                        out["svf"], out["slope"], out["aspect"] = _process_tile(
                            dem, dx_all[pr0:pr1], dy_all[pr0:pr1], top, left, h, w,
                            azimuths, max_dist, r_compat, lattice, r0, c0,
                            scale_correction, true_north,
                            do_svf=want_svf, do_slope=want_slope)
                    if want_curv:
                        cv = _curvature_tile(dem, ix_all[pr0:pr1], iy_all[pr0:pr1],
                                             dx_all[pr0:pr1], dy_all[pr0:pr1],
                                             top, left, h, w)
                        fin = np.isfinite(cv)
                        if fin.any():
                            gmin = min(gmin, float(cv[fin].min()))
                            gmax = max(gmax, float(cv[fin].max()))
                        cv[~fin] = NODATA
                        out["curv"] = cv

                win = Window(c0, r0, w, h)
                for name, ds in dst.items():
                    ds.write(out[name], 1, window=win)

                done += 1
                el = time.time() - t0
                print(f"DEM products: {done}/{total} ({100 * done / total:.1f}%) "
                      f"elapsed {el / 60:.1f} min, remaining ~{el / done * (total - done) / 60:.1f} min   ",
                      end="\r")
                del dem, out
                gc.collect()
        print()

    # -- curvature normalization (needs global min/max -> second pass over the raw file) --
    if want_curv and normalization != "none":
        abs_max = max(abs(gmin), abs(gmax))
        print(f"Curvature global min {gmin:.6g}, max {gmax:.6g}, |max| {abs_max:.6g}")
        if normalization == "liston2006":
            apply, scale, mid = True, 1.0 / (2.0 * max(abs_max, 0.001)), 0.0
        else:
            apply = gmax > gmin
            scale = 1.0 / (gmax - gmin) if apply else 0.0
            mid = 0.5 * (gmax + gmin)
        with rasterio.open(raw_curv_path) as raw, \
             rasterio.open(output_curvature_path, "w", **profile) as out_ds:
            for (a0, a1, b0, b1) in [(r0, min(r0 + tile_size, raw.height), c0,
                                       min(c0 + tile_size, raw.width))
                                      for r0 in range(0, raw.height, tile_size)
                                      for c0 in range(0, raw.width, tile_size)]:
                win = Window(b0, a0, b1 - b0, a1 - a0)
                a = raw.read(1, window=win)
                v = a != np.float32(NODATA)
                if apply:
                    a[v] = (a[v] - mid) * scale
                elif normalization == "range":
                    a[v] = 0.0
                out_ds.write(a, 1, window=win)
        os.remove(raw_curv_path)
    return info
    
# =============================================================================
# 12. Plotting
# =============================================================================
def plot_spatial_map(tif_path, shp_path=None, title="Spatial Map", colorbar_label=None, cmap="viridis",
                     max_size=1000, resampling="bilinear", figsize=(10, 8), boundary_color="red",
                     boundary_width=0.2, vmin=None, vmax=None, show=True):
    """Plot a (decimated) single-band raster with an optional boundary. Use resampling='nearest' for categories."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    from rasterio.plot import plotting_extent
    try:
        rs = Resampling[resampling]
    except KeyError:
        raise ValueError(f"Unknown resampling '{resampling}'. Choose from: {[r.name for r in Resampling]}")
    with rasterio.open(tif_path) as src:
        sc = min(1, max_size / max(src.width, src.height))
        ow, oh = max(1, int(src.width * sc)), max(1, int(src.height * sc))
        arr = src.read(1, out_shape=(oh, ow), resampling=rs).astype("float32")
        tr = src.transform * src.transform.scale(src.width / ow, src.height / oh)
        crs, nd = src.crs, src.nodata
    arr = np.ma.masked_invalid(np.ma.masked_array(arr, mask=~_valid(arr, nd)))
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(arr, extent=plotting_extent(arr, transform=tr), cmap=cmap, origin="upper", vmin=vmin, vmax=vmax)
    if shp_path is not None:
        b = _as_gdf(shp_path)
        (b.to_crs(crs) if b.crs != crs else b).boundary.plot(ax=ax, color=boundary_color, linewidth=boundary_width)
    cax = inset_axes(ax, width="3%", height="100%", loc="lower left", bbox_to_anchor=(1.01, 0, 1, 1),
                     bbox_transform=ax.transAxes, borderpad=0)
    cb = fig.colorbar(im, cax=cax)
    if colorbar_label:
        cb.set_label(colorbar_label)
    ax.set_title(title)
    geo = crs is None or crs.is_geographic
    ax.set_xlabel("Longitude" if geo else "Easting (m)")
    ax.set_ylabel("Latitude" if geo else "Northing (m)")
    fig.subplots_adjust(left=0.10, right=0.88, bottom=0.10, top=0.93)
    if show:
        plt.show()
    return fig, ax


# =============================================================================
# 13. WhiteboxTools wrappers (watershed, streams, D8 flow accumulation)
# =============================================================================
_WBT = None


def _get_wbt(verbose=False):
    """Create the WhiteboxTools object on first use (keeps `import mesh_workflow` light)."""
    global _WBT
    if _WBT is None:
        import whitebox
        _WBT = whitebox.WhiteboxTools()
    _WBT.verbose = verbose
    return _WBT


def _run_wbt(tool_name, output, **kwargs):
    """Run a WhiteboxTools tool; raise if it reports an error or the output was not created."""
    wbt = _get_wbt(kwargs.pop("verbose", False))
    out = os.path.abspath(output)
    if os.path.exists(out):
        os.remove(out)                       # avoid silently keeping a stale result
    rc = getattr(wbt, tool_name)(output=out, **kwargs)
    if rc not in (0, None) or not os.path.exists(out):
        raise RuntimeError(f"WhiteboxTools '{tool_name}' failed (return code {rc}); no output at {out}")
    return out


def area_threshold_to_cells(raster_path, area_km2):
    """
    Convert a stream-initiation AREA (km2) to a number of cells for `raster_path`.
    Needed because extract_streams compares against the raster values: if the flow
    accumulation is in CELLS, a threshold of 0.01 means 0.01 cells (every cell is a stream).
    """
    with rasterio.open(raster_path) as src:
        tr, crs = src.transform, src.crs
        if crs is not None and crs.is_projected:
            cell_m2 = abs(tr.a * tr.e) * (crs.linear_units_factor[1] ** 2)
        else:
            lat = tr.f + 0.5 * src.height * tr.e                      # raster centre latitude
            cell_m2 = (abs(tr.a) * 111320.0 * np.cos(np.deg2rad(lat))) * (abs(tr.e) * 110540.0)
    return max(1.0, area_km2 * 1.0e6 / cell_m2)


def d8_flow_accumulation(flow_direction_path, output_path, out_type="cells", log=False, clip=False,
                         esri_pntr=True, verbose=False):
    """
    D8 flow accumulation from a D8 POINTER raster (ESRI codes 1,2,4,...,128 when esri_pntr=True,
    the same coding used by the flow-network functions above).
    out_type: 'cells' | 'catchment area' | 'specific contributing area'.
    Note: WhiteboxTools holds the grids in memory; for continental domains run it per sub-basin.
    """
    return _run_wbt("d8_flow_accumulation", output_path, i=os.path.abspath(flow_direction_path),
                    out_type=out_type, log=log, clip=clip, pntr=True, esri_pntr=esri_pntr, verbose=verbose)


def extract_watershed(flow_direction_path, outlets_path, watershed_raster_path, esri_pntr=True, verbose=False):
    """Watershed raster upstream of the pour points (outlets_path: point shapefile)."""
    return _run_wbt("watershed", watershed_raster_path, d8_pntr=os.path.abspath(flow_direction_path),
                    pour_pts=os.path.abspath(outlets_path), esri_pntr=esri_pntr, verbose=verbose)


def extract_streams(flow_accumulation_path, streams_path, threshold, area_km2=False, zero_background=False,
                    verbose=False):
    """
    Streams = cells with flow accumulation >= threshold.
    threshold is in the UNITS OF THE ACCUMULATION RASTER (cells, km2, ...). With area_km2=True the
    threshold is an area in km2 and is converted to cells - only correct for a 'cells' raster.
    """
    thr = area_threshold_to_cells(flow_accumulation_path, threshold) if area_km2 else threshold
    return _run_wbt("extract_streams", streams_path, flow_accum=os.path.abspath(flow_accumulation_path),
                    threshold=thr, zero_background=zero_background, verbose=verbose)


# Usage (equivalent to the original calls):
# extract_watershed(flow_direction_path1, outlets_path, watershed_raster_path, esri_pntr=True)
# d8_flow_accumulation(output_raster_path1, flow_accumulation_minor_path, out_type="cells",
#                      log=False, clip=False, esri_pntr=True)
# extract_streams(flow_accumulation_path1, streams_path_0p1km2, 0.01)                  # facc already in km2
# extract_streams(flow_accumulation_minor_path, streams_path, 0.01, area_km2=True)     # facc in cells


# =============================================================================
# 14. One outlet per forcing cell (major vs minor river) and outlet-based area shares
# =============================================================================
def _read_grid(x):
    """Raster path -> band-1 array; arrays pass through."""
    if isinstance(x, (str, os.PathLike)):
        with rasterio.open(x) as s:
            return s.read(1)
    return np.asarray(x)


def min_river_length_from_facc(raster_path, block_size=4096):
    """ceil(0.5*sqrt(2)*sqrt(max facc)) - the minimum river length (cells) used when tracing outlets.
    Windowed and nodata-aware (np.nanmax on the raw array breaks when nodata is a large positive number)."""
    mx = 0.0
    with rasterio.open(raster_path) as src:
        for win in _windows(src.width, src.height, block_size):
            d = src.read(1, window=win).astype("float64")
            ok = _valid(d, src.nodata)
            if ok.any():
                mx = max(mx, float(d[ok].max()))
    if mx <= 0:
        raise ValueError(f"No valid positive cells in {raster_path}")
    return math.ceil(0.5 * math.sqrt(2) * math.sqrt(mx))


def extract_outlet_location(raster_path, polygons, fa_col, lo_col, id_col="ID_s", ref_raster=None):
    """
    Per polygon: maximum of `raster_path` (-> fa_col) and the (row, col) of that pixel (-> lo_col).
    Replaces the exact_extract(...) + rename + extract_row_col_indices + merge blocks.
    """
    from exactextract import exact_extract
    out = exact_extract(raster_path, polygons, ["max", "max_center_x", "max_center_y"],
                        include_cols=[id_col], output="pandas").rename(columns={"max": fa_col})
    out = extract_row_col_indices(ref_raster or raster_path, out, "max_center_x", "max_center_y", lo_col)
    return out[[id_col, lo_col, fa_col]]


def select_cell_outlets(gdf, rank_col="Rank", next_major="next_id1", next_minor="next_id2",
                        lo_major="LoMajorOut", lo_minor="LoMinorOut", lo_minor_in=None,
                        fa_major="FaMajorOut", fa_minor="FaMinorOut",
                        fa_minor_at_major="FaMinLoMaj", fa_major_at_minor="FaMajLoMin",
                        min_total_facc=125, max_minor_share_at_major=0.4,
                        max_cycle_passes=100, verbose=True):
    """
    Choose exactly ONE outlet (major or minor river) for every forcing cell.

    A cell is a candidate for the MINOR outlet when ALL hold:
      * major and minor outlet pixels differ (and, if given, minor 'in' pixel != major outlet pixel)
      * FaMinLoMaj + FaMinorOut > min_total_facc            (local drainage large enough, 125 cells ~ 1 km2)
      * FaMinLoMaj / (FaMinLoMaj + FaMinorOut) < 0.4        (minor outlet drains >= 60 % of the local basin)
      * next_minor != next_major and next_minor exists
    Candidates are switched in three ordered phases (same logic as the notebook, vectorised):
      1. headwater cells (nobody flows into them in the major network)
      2. cells with exactly one upstream cell in the network after phase 1
      3. any switched cell that closes a cycle is switched back to the major outlet (repeated until
         the network is acyclic).
    Every final field is derived from ONE boolean ('UseMinor'), so Next, LoFinalOut and FaFinalOut can
    never disagree (the notebook reverted Next for cycle cells but left the minor LoFinalOut/FaFinalOut).
    Adds/overwrites: UseMinor, Next, LoFinalOut, FaFinalOut.
    """
    rank = gdf[rank_col].to_numpy(float)
    nm = gdf[next_major].to_numpy(float)
    nn = gdf[next_minor].to_numpy(float)
    fa_a = gdf[fa_minor_at_major].to_numpy(float)
    fa_b = gdf[fa_minor].to_numpy(float)
    rcM, okM = _parse_rc(gdf[lo_major])
    rcm, okm = _parse_rc(gdf[lo_minor])
    with np.errstate(invalid="ignore", divide="ignore"):
        tot = fa_a + fa_b
        cand = (~np.isnan(rank) & okM & okm & (rcM != rcm).any(axis=1) & (tot > min_total_facc)
                & (fa_a / tot < max_minor_share_at_major) & ~np.isnan(nn) & (nn != nm))
    if lo_minor_in is not None:
        rci, oki = _parse_rc(gdf[lo_minor_in])
        cand &= oki & (rci != rcM).any(axis=1)

    use = np.zeros(len(gdf), bool)
    cur = lambda: np.where(use, nn, nm)

    head = cand & ~np.isin(rank, nm[~np.isnan(nm)])                          # phase 1
    use |= head
    nxt = cur()
    vals, cnt = np.unique(nxt[~np.isnan(nxt)], return_counts=True)           # phase 2
    inter = cand & np.isin(rank, vals[cnt == 1])
    use |= inter
    reverted = 0                                                             # phase 3
    for _ in range(max_cycle_passes):
        cyc = _cycle_positions(_next_positions(rank, cur()))
        if not cyc.size:
            break
        rev = cyc[use[cyc]]
        if not rev.size:
            warnings.warn("Cycles remain that do not involve switched cells - check the major network.")
            break
        use[rev] = False
        reverted += rev.size
    else:
        warnings.warn("Cycle removal did not converge within max_cycle_passes.")

    um = pd.Series(use, index=gdf.index)
    gdf["UseMinor"] = um
    gdf["Next"] = cur()
    gdf["LoFinalOut"] = gdf[lo_major].where(~um, gdf[lo_minor])
    gdf["FaFinalOut"] = gdf[fa_major].where(~um, gdf[fa_major_at_minor])
    if verbose:
        print(f"Candidates: {int(cand.sum())} | headwater switched: {int(head.sum())} | "
              f"intermediate switched: {int(inter.sum())} | reverted (cycles): {reverted} | "
              f"final minor outlets: {int(use.sum())}")
    return gdf


def validate_network(gdf, rank_col="Rank", next_col="Next", verbose=True):
    """
    Sanity checks for the Rank -> Next network. Expect: no duplicate ranks, no missing/dangling Next,
    exactly one outlet (Next == 0), no cycles. Returns {check: offending ranks}.
    """
    ranked = gdf[rank_col].notna().to_numpy()
    rank = gdf.loc[ranked, rank_col].to_numpy(float)
    nxt = gdf.loc[ranked, next_col].to_numpy(float)
    res = {
        "duplicate_ranks": rank[pd.Series(rank).duplicated().to_numpy()].tolist(),
        "missing_next": rank[np.isnan(nxt)].tolist(),
        "dangling_next": rank[~(np.isin(nxt, np.r_[rank, 0.0]) | np.isnan(nxt))].tolist(),
        "self_loops": rank[nxt == rank].tolist(),
        "outlets(Next==0)": rank[nxt == 0].tolist(),
    }
    res["cycles"] = [] if res["duplicate_ranks"] else rank[_cycle_positions(_next_positions(rank, nxt))].tolist()
    if verbose:
        for k, v in res.items():
            flag = "OK " if (len(v) == 1 if k.startswith("outlets") else len(v) == 0) else "!! "
            print(f"{flag}{k}: {len(v)}" + (f"  e.g. {v[:5]}" if v and not flag.startswith('OK') else ""))
    return res


def compute_outlet_facc(gdf, rank_id_grid, flow_direction_path, outlet_facc_path, min_riverlength_in=None,
                        rank_col="Rank", next_col="Next", out_col="Facc"):
    """
    Local flow accumulation that leaves each cell towards its assigned Next cell, PLUS the local drainage
    of neighbouring cells that physically drains into it but is not linked to it in the network.

    Vectorised replacement of the notebook block (update_movement_indices / search_next_id_while_moving_down /
    groupby / per-rank loop): every grid-outlet pixel is traced downstream ONCE, the (Rank, Next) sums are
    looked up with a MultiIndex, and the 'extra' inflows are summed with one groupby.
    Ranked cells whose chosen (Rank, Next) pair has no outlet pixel get 0 (counted in a warning) instead of
    raising IndexError.
    """
    rank_grid = _read_grid(rank_id_grid)
    with rasterio.open(flow_direction_path) as s:
        flow_dir = s.read(1)
    with rasterio.open(outlet_facc_path) as s:
        fa = s.read(1).astype("float64")
        fa[~_valid(fa, s.nodata)] = np.nan
    if rank_grid.shape != flow_dir.shape or fa.shape != flow_dir.shape:
        raise ValueError("rank grid, flow direction and outlet facc rasters must share the same grid.")
    if min_riverlength_in is None:
        min_riverlength_in = math.ceil(0.5 * math.sqrt(2) * math.sqrt(np.nanmax(fa)))

    rc = np.argwhere(np.nan_to_num(fa, nan=0.0) > 0)
    own = rank_grid[rc[:, 0], rc[:, 1]]
    keep = own >= 1                                           # drop pixels outside any ranked cell
    rc, own = rc[keep], own[keep]
    facc = fa[rc[:, 0], rc[:, 1]]
    main = own == np.nanmax(gdf[rank_col].to_numpy(float))
    nxt = np.zeros(len(own), np.float64)                      # main outlet drains out of the domain -> 0
    mv = ~main
    nxt[mv] = _trace_next_rank(flow_dir, rank_grid, rc[mv], own[mv], min_riverlength_in)

    df = (pd.DataFrame({"_r": own.astype("float64"), "_n": nxt, "_f": facc})
          .groupby(["_r", "_n"], as_index=False)["_f"].sum())

    rank = gdf[rank_col].to_numpy(float)
    nex = gdf[next_col].to_numpy(float)
    direct = df.set_index(["_r", "_n"])["_f"].reindex(pd.MultiIndex.from_arrays([rank, nex])).to_numpy()
    missing = np.isnan(direct) & ~np.isnan(rank) & ~np.isnan(nex)
    if missing.any():
        warnings.warn(f"{int(missing.sum())} cells have no outlet pixel draining to their assigned Next cell "
                      "(Facc set to 0 for the direct part).")
    net_next = pd.Series(nex, index=rank)
    net_next = net_next[~net_next.index.isna() & ~net_next.index.duplicated()]
    other = df[df["_n"] != df["_r"].map(net_next)]            # outlets draining into a cell that is NOT its upstream
    extra = other.groupby("_n")["_f"].sum()
    total = np.nan_to_num(direct) + pd.Series(rank).map(extra).fillna(0).to_numpy()
    total[np.isnan(rank) | np.isnan(nex)] = np.nan
    gdf[out_col] = total
    return gdf


def redistribute_grid_area(gdf, facc_col="Facc", total_col="TotalFacc", basin_frac_col="BasinFrac",
                           sub_area_col="SubArea", grid_area_col="GridArea", percent_area_col="PercentA", nominal_area=None):
    """
    PercentA = Facc * BasinFrac * 100 / TotalFacc and GridArea2 [km2] = PercentA/100 * nominal grid area.
    nominal_area (m2) defaults to the median SubArea of the cells fully inside the basin.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = np.where(gdf[total_col] > 0, gdf[facc_col] * gdf[basin_frac_col] * 100.0 / gdf[total_col], np.nan)
    if nominal_area is None:
        full = gdf.loc[gdf[basin_frac_col] >= 1 - 1e-6, sub_area_col]
        nominal_area = float((full if len(full) else gdf[sub_area_col]).median())
    gdf[grid_area_col] = pct * nominal_area / 1.0e8
    gdf[percent_area_col] = np.round(pct, 0)
    return gdf


def save_vector(gdf, path):
    """
    Write a checkpoint. Tuple-valued columns (e.g. LoMajorOut = (row, col)) are stored as text, which
    _parse_rc() reads back transparently. Prefer .gpkg (no 10-character column-name limit).
    """
    out = gdf.copy()
    for c in out.columns:
        if c != out.geometry.name and out[c].dtype == object:
            out[c] = out[c].astype(str)
    out.to_file(path)
    return path


# =============================================================================
# 15. Diagnostics (fail fast when an intermediate raster is empty)
# =============================================================================
def raster_stats(path, block_size=4096, positive_only=False):
    """Valid-cell count and value range of band 1 (windowed)."""
    n, mn, mx = 0, np.inf, -np.inf
    with rasterio.open(path) as src:
        shape, nd = (src.height, src.width), src.nodata
        for win in _windows(src.width, src.height, block_size):
            d = src.read(1, window=win)
            ok = _valid(d, nd)
            if positive_only:
                ok &= d > 0
            if ok.any():
                v = d[ok]
                n += int(ok.sum())
                mn, mx = min(mn, float(v.min())), max(mx, float(v.max()))
    return {"valid_cells": n, "min": mn if n else None, "max": mx if n else None, "nodata": nd, "shape": shape}


def require_data(path, label=None, positive_only=False, min_cells=1):
    """Print a one-line summary of a raster and raise if it has no valid cells."""
    st = raster_stats(path, positive_only=positive_only)
    label = label or os.path.basename(path)
    rng = "" if st["valid_cells"] == 0 else f", range [{st['min']:.6g}, {st['max']:.6g}]"
    print(f"{label}: {st['valid_cells']:,} valid cells of {st['shape'][0] * st['shape'][1]:,}{rng}")
    if st["valid_cells"] < min_cells:
        raise RuntimeError(
            f"{label} has {st['valid_cells']} valid cells (expected at least {min_cells}) - the step that creates it "
            "produced too little. Delete the stale intermediate files from the work folder (or set OVERWRITE = True) "
            "and check the step before it.")
    return st