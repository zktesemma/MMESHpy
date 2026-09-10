#!/usr/bin/env python
# coding: utf-8

# In[1]:



# import the required library
import csv
from datetime import datetime
import glob
import re
from pyproj import CRS
import sys
import rioxarray
import ast
import math
import os
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Union

import fiona
import geopandas as gpd
import jenkspy
import matplotlib.pyplot as plt
import netCDF4 as nc4
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
import whitebox
import xarray as xr
from exactextract import exact_extract
from geopy.distance import geodesic
from numba import njit, prange
from osgeo import gdal, osr
from pyproj import Transformer
from rasterio import features
from rasterio.enums import Resampling
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize, shapes
from rasterio.mask import mask
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import (
    Resampling as WarpResampling,
    calculate_default_transform,
    reproject,
)
from rasterio.windows import Window
from scipy.ndimage import (
    binary_dilation,
    gaussian_filter,
    generic_filter,
    laplace,
)
from scipy.spatial.distance import cdist
from shapely.geometry import (
    LineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
    mapping,
    shape,
)
from shapely.ops import unary_union
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Initialize WhiteboxTools
wbt = whitebox.WhiteboxTools()
wbt.verbose = False

## Step-0: Function to write NetCDF file.
# ================================================================
# MESH NetCDF Writer - Revised for Multiple Coordinate Systems
# ================================================================
def extract_mesh_coordinates(xdb):
    """
    Detect forcing layout automatically and normalize to 2D grids.
    Returns dict with grid_type, dims, shape, lon, lat, and metadata.
    """

    # ROTATED RLAT/RLON GRID
    if "rlat" in xdb.dims and "rlon" in xdb.dims:
        if "lon" in xdb.coords:
            lon_name = "lon"
        elif "longitude" in xdb.coords:
            lon_name = "longitude"
        else:
            raise KeyError("Longitude coordinate not found.")

        if "lat" in xdb.coords:
            lat_name = "lat"
        elif "latitude" in xdb.coords:
            lat_name = "latitude"
        else:
            raise KeyError("Latitude coordinate not found.")

        nlat = xdb.sizes["rlat"]
        nlon = xdb.sizes["rlon"]

        lon = np.asarray(xdb[lon_name]).astype(np.float32)
        lat = np.asarray(xdb[lat_name]).astype(np.float32)

        if lon.ndim == 1 and lat.ndim == 1:
            lon_2d, lat_2d = np.meshgrid(lon, lat)
            is_1d_coords = True
        else:
            lon_2d = lon
            lat_2d = lat
            is_1d_coords = False

        if lon_2d.shape != lat_2d.shape:
            raise ValueError(
                "Latitude and longitude grids have different shapes."
            )

        if lon_2d.shape != (nlat, nlon):
            raise ValueError(
                f"Coordinate shape {lon_2d.shape} does not match "
                f"rotated grid shape {(nlat, nlon)}."
            )

        rlon = np.asarray(xdb["rlon"]).astype(np.float32)
        rlat = np.asarray(xdb["rlat"]).astype(np.float32)

        if rlon.ndim > 1:
            rlon = rlon[0, :] if rlon.shape[0] > 1 else rlon[:, 0]

        if rlat.ndim > 1:
            rlat = rlat[:, 0] if rlat.shape[1] > 1 else rlat[0, :]

        return {
            "grid_type": "rotated",
            "dims": ("rlat", "rlon"),
            "shape": (nlat, nlon),
            "lon": lon_2d,
            "lat": lat_2d,
            "rlon": rlon,
            "rlat": rlat,
            "is_1d": is_1d_coords,
        }

    # REGULAR LAT/LON GRID
    elif (
        ("lat" in xdb.dims or "latitude" in xdb.dims)
        and
        ("lon" in xdb.dims or "longitude" in xdb.dims)
    ):
        if "lat" in xdb.coords:
            lat_name = "lat"
        elif "latitude" in xdb.coords:
            lat_name = "latitude"
        else:
            raise KeyError("Latitude coordinate not found.")

        if "lon" in xdb.coords:
            lon_name = "lon"
        elif "longitude" in xdb.coords:
            lon_name = "longitude"
        else:
            raise KeyError("Longitude coordinate not found.")

        lat = np.asarray(xdb[lat_name]).astype(np.float32)
        lon = np.asarray(xdb[lon_name]).astype(np.float32)

        nlat, nlon = len(lat), len(lon)

        lon_2d, lat_2d = np.meshgrid(lon, lat)

        if lon_2d.shape != lat_2d.shape:
            raise ValueError(
                "Latitude and longitude grids have different shapes."
            )

        return {
            "grid_type": "regular",
            "dims": (lat_name, lon_name),
            "shape": (nlat, nlon),
            "lon": lon_2d,
            "lat": lat_2d,
            "lon_1d": lon,
            "lat_1d": lat,
            "is_1d": True,
        }

    # 1D SUBBASIN/POINT COORDINATES
    elif "subbasin" in xdb.dims:

        # Find longitude
        if "Longitude" in xdb.coords:
            lon_name = "Longitude"
        elif "lon" in xdb.coords:
            lon_name = "lon"
        elif "longitude" in xdb.variables:
            lon_name = "longitude"
        elif "Longitude" in xdb.variables:
            lon_name = "Longitude"
        else:
            raise KeyError(
                "Longitude coordinate not found. "
                f"Available variables: {list(xdb.variables)}"
            )

        # Find latitude
        if "Latitude" in xdb.coords:
            lat_name = "Latitude"
        elif "lat" in xdb.coords:
            lat_name = "lat"
        elif "latitude" in xdb.variables:
            lat_name = "latitude"
        elif "Latitude" in xdb.variables:
            lat_name = "Latitude"
        else:
            raise KeyError(
                "Latitude coordinate not found. "
                f"Available variables: {list(xdb.variables)}"
            )

        lon = np.asarray(
            xdb[lon_name]
        ).astype(np.float32).ravel()

        lat = np.asarray(
            xdb[lat_name]
        ).astype(np.float32).ravel()

        if len(lon) != len(lat):
            raise ValueError(
                f"Longitude/latitude size mismatch: "
                f"{len(lon)} vs {len(lat)}"
            )

        if len(lon) != xdb.sizes["subbasin"]:
            raise ValueError(
                f"Coordinate size mismatch: {len(lon)} vs "
                f"{xdb.sizes['subbasin']} subbasins"
            )

        return {
            "grid_type": "subbasin",
            "dims": ("subbasin",),
            "shape": (len(lon),),
            "lon": lon,
            "lat": lat,
            "is_1d": True,
        }

    else:
        raise ValueError("Unsupported forcing layout")


def convert_to_list(value):
    """Convert scalar/list/tuple/array/string representations to a list."""

    if value is None:
        return []

    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return np.asarray(value).tolist()

    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, (list, tuple, np.ndarray)):
                return list(parsed)

            return [parsed]

        except (ValueError, SyntaxError):
            return []

    return [value]


def reshape_grid(values, shape, dtype="float32"):
    """Reshape 1D array to grid shape."""

    arr = np.asarray(values)

    if np.issubdtype(np.dtype(dtype), np.integer):
        arr = np.where(
            pd.isna(arr),
            0,
            arr
        ).astype(dtype)

    else:
        arr = np.nan_to_num(
            arr.astype(dtype),
            nan=np.asarray(-9999, dtype=dtype)
        )

    if arr.size != np.prod(shape):
        raise ValueError(
            f"Size mismatch: {arr.size} vs {np.prod(shape)}"
        )

    return arr.reshape(shape)


def reshape_layers(values, shape, layers_last=False):
    """
    Reshape multi-layer variables.

    Parameters
    ----------
    values : iterable
        One layer-list per grid cell.

    shape : tuple
        Grid shape.

    layers_last : bool
        False -> (layers, grid)
        True  -> (grid, layers)

        Examples
        --------
        2D grid:
            False -> (layers, nlat, nlon)
            True  -> (nlat, nlon, layers)

        Subbasin:
            False -> (layers, subbasin)
            True  -> (subbasin, layers)
    """

    values = [convert_to_list(v) for v in values]

    nlayers = max(
        1,
        max(
            (len(v) for v in values),
            default=0
        )
    )

    arr = np.full(
        (len(values), nlayers),
        -9999.0,
        dtype=np.float32,
    )

    for i, v in enumerate(values):

        vals = np.asarray(
            pd.to_numeric(v, errors="coerce"),
            dtype=np.float32,
        )

        vals = np.nan_to_num(
            vals,
            nan=-9999.0
        )

        if len(vals) > nlayers:
            raise ValueError(
                f"Cell {i} contains {len(vals)} layers, "
                f"but maximum layer count is {nlayers}."
            )

        arr[i, :len(vals)] = vals

    # ----------------------------------------------------------
    # Layers last
    # ----------------------------------------------------------
    if layers_last:
        return (
            arr.reshape(shape + (nlayers,)),
            nlayers,
        )

    # ----------------------------------------------------------
    # Layers first
    # ----------------------------------------------------------
    return (
        arr.T.reshape((nlayers,) + shape),
        nlayers,
    )

def write_mesh_nc(
    gdf,
    input_nc_path,
    output_nc_path,
    mode="drainage",
    gru_column="GRU0",
    lon_col=None,
    lat_col=None,
    validate_grid=True,
    sort_by=None,
    ascending=True,
    layers_last=False,
):
    """
    Write MESH drainage database or parameter NetCDF.

    Supports:
        - regular latitude/longitude grids
        - rotated latitude/longitude grids
        - 1D subbasin grids

    Parameters
    ----------
    layers_last : bool, default=False
        Controls the position of the layer dimension.

        False:
            2D grid      -> (layer, lat, lon)
            subbasin    -> (layer, subbasin)

        True:
            2D grid      -> (lat, lon, layer)
            subbasin    -> (subbasin, layer)

    sort_by : str or list, optional
        Column(s) used to sort the dataframe before writing.

        Examples:
            sort_by="Rank"
            sort_by=["Rank", "GRU"]

    ascending : bool or list
        Sorting direction.
    """

    if mode not in ["drainage", "parameter"]:
        raise ValueError(
            "mode must be 'drainage' or 'parameter'"
        )

    if not isinstance(layers_last, (bool, np.bool_)):
        raise TypeError(
            "layers_last must be True or False."
        )

    gdf = gdf.copy()

    # ----------------------------------------------------------
    # Sort dataframe before creating subbasin ordering
    # ----------------------------------------------------------
    if sort_by is not None:

        if isinstance(sort_by, str):
            sort_by = [sort_by]

        missing = [
            c for c in sort_by
            if c not in gdf.columns
        ]

        if missing:
            raise ValueError(
                f"Sorting columns not found: {missing}"
            )

        gdf = (
            gdf
            .sort_values(
                by=sort_by,
                ascending=ascending
            )
            .reset_index(drop=True)
        )

        print(
            f"Sorted dataframe by {sort_by}"
        )

    # ----------------------------------------------------------
    # Validate Rank ordering
    # ----------------------------------------------------------
    if (
        sort_by is not None
        and "Rank" in gdf.columns
        and "Rank" in sort_by
    ):

        # Rank must be increasing
        if not gdf["Rank"].is_monotonic_increasing:
            raise ValueError(
                "Rank sorting failed. "
                "Rank is not increasing."
            )

        # Check duplicate Rank values
        if gdf["Rank"].duplicated().any():

            duplicates = (
                gdf.loc[
                    gdf["Rank"].duplicated(),
                    "Rank"
                ]
                .tolist()
            )

            raise ValueError(
                f"Duplicate Rank values found: {duplicates}"
            )

        # Check Rank sequence
        expected_rank = np.arange(
            1,
            len(gdf) + 1
        )

        if not np.array_equal(
            gdf["Rank"].values,
            expected_rank
        ):
            print(
                "WARNING: Rank is sorted but "
                "contains gaps or does not start at 1."
            )

    # ----------------------------------------------------------
    # Optional column detection
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # Normalize skyviewfactor column
    # ----------------------------------------------------------
    if "skyviewfac" in gdf.columns:
        gdf.rename(
            columns={
                "skyviewfac": "skyviewfactor"
            },
            inplace=True
        )

    # ==========================================================
    # READ INPUT GRID
    # ==========================================================
    with xr.open_dataset(input_nc_path) as xdb:

        grid = extract_mesh_coordinates(xdb)

        dims = grid["dims"]
        shape = grid["shape"]
        grid_type = grid["grid_type"]

        ncells = (
            shape[0]
            if grid_type == "subbasin"
            else np.prod(shape)
        )

        print(
            f"Grid: {grid_type} | "
            f"Shape: {shape} | "
            f"Cells: {ncells}"
        )

        # ------------------------------------------------------
        # Create Dataset
        # ------------------------------------------------------
        if grid_type == "subbasin":

            db = xr.Dataset(
                coords={
                    "subbasin": (
                        "subbasin",
                        np.arange(
                            1,
                            ncells + 1,
                            dtype="int32"
                        )
                    ),
                    "lon": (
                        "subbasin",
                        grid["lon"]
                    ),
                    "lat": (
                        "subbasin",
                        grid["lat"]
                    )
                }
            )

            dims_out = ("subbasin",)

        elif grid_type == "regular":

            coords = {
                "lon": (
                    dims,
                    grid["lon"]
                ),
                "lat": (
                    dims,
                    grid["lat"]
                )
            }

            if "lon_1d" in grid:
                coords["lon_1d"] = (
                    (dims[1],),
                    grid["lon_1d"]
                )

            if "lat_1d" in grid:
                coords["lat_1d"] = (
                    (dims[0],),
                    grid["lat_1d"]
                )

            db = xr.Dataset(coords=coords)

            dims_out = dims

        else:  # rotated

            coords = {
                "lon": (
                    dims,
                    grid["lon"]
                ),
                "lat": (
                    dims,
                    grid["lat"]
                ),
                "rlon": (
                    ("rlon",),
                    grid["rlon"]
                ),
                "rlat": (
                    ("rlat",),
                    grid["rlat"]
                )
            }

            db = xr.Dataset(coords=coords)

            dims_out = dims

        # ------------------------------------------------------
        # Coordinate Reference System (CRS)
        # ------------------------------------------------------
        crs_name = "crs"

        if grid_type == "rotated":

            if "rotated_pole" in xdb.variables:

                attrs = dict(
                    xdb["rotated_pole"].attrs
                )

            else:

                attrs = {
                    "grid_mapping_name":
                        "rotated_latitude_longitude",
                    "earth_radius":
                        6371220.0,
                }

        elif grid_type in (
            "regular",
            "subbasin"
        ):

            attrs = {
                "grid_mapping_name":
                    "latitude_longitude",
                "earth_radius":
                    6371220.0,
                "longitude_of_prime_meridian":
                    0.0,
                "semi_major_axis":
                    6371220.0,
                "inverse_flattening":
                    0.0,
            }

        else:
            raise ValueError(
                f"Unsupported grid type: {grid_type}"
            )

        db[crs_name] = xr.DataArray(
            np.int32(1),
            attrs=attrs
        )

    # ==========================================================
    # VALIDATE GRID SIZE
    # ==========================================================
    if len(gdf) != ncells:
        raise ValueError(
            f"Size mismatch: {len(gdf)} vs {ncells}"
        )
        
    # ==========================================================
    # COORDINATE ATTRIBUTES
    # ==========================================================
    db["lon"].attrs = {
        "standard_name": "longitude",
        "long_name": "longitude",
        "units": "degrees_east",
        "grid_mapping": crs_name,
    }

    db["lat"].attrs = {
        "standard_name": "latitude",
        "long_name": "latitude",
        "units": "degrees_north",
        "grid_mapping": crs_name,
    }

    if "rlon" in db.coords:

        db["rlon"].attrs = {
            "standard_name": "grid_longitude",
            "long_name": "rotated longitude",
            "units": "degrees",
        }

    if "rlat" in db.coords:

        db["rlat"].attrs = {
            "standard_name": "grid_latitude",
            "long_name": "rotated latitude",
            "units": "degrees",
        }

    # ==========================================================
    # VARIABLE ATTRIBUTES
    # ==========================================================
    variable_attributes = {

        # MESH drainage database
        "Rank": ("Element ID", "1"),
        "Next": ("Receiving ID", "1"),
        "DA": ("Drainage Area", "km**2"),
        "Bankfull": ("Bankfull Capacity", "m**2"),
        "ChnlSlope": ("Channel Slope", "m m**-1"),
        "Elev": ("River Invert Elevation", "m"),
        "ChnlLength": ("Channel Length", "m"),
        "IAK": ("River class", "1"),
        "IntSlope": ("Internal Slope", "m m**-1"),
        "Chnl": ("Channel Density", "1"),
        "Reach": ("Reservoir ID", "1"),
        "GridArea": ("Surface Area", "m**2"),
        "GRU": ("GRU Fraction", "1"),

        # MESH parameters
        "xslp": ("Average Slope", "m m-1"),
        "dd": ("Average Drainage Density", "m m-2"),
        "sdep": ("Depth to Bedrock", "m"),
        "immesh": ("Mountain MESH flag", "integer"),
        "iwf": ("WatROF-PDMROF flag", "integer"),

        "clay": ("Clay Content", "%"),
        "sand": ("Sand Content", "%"),
        "orgm": ("Organic Matter Content", "%"),

        "elevation": ("GRU elevation", "m"),
        "slope": ("GRU slope", "degree"),
        "aspect": ("GRU aspect", "degree"),
        "delta": ("GRU elevation difference", "m"),
        "curvature": ("GRU curvature", "-"),
        "skyviewfactor": ("GRU skyviewfactor", "-"),

        # CLASS snow parameters
        "zsnl": (
            "Minimum snow depth for 100% ground cover",
            "m"
        ),
        "zpls": (
            "Maximum liquid water depth on snow-covered ground",
            "m"
        ),
        "zplg": (
            "Maximum liquid water depth on snow-free ground",
            "m"
        ),

        # Baseflow routing parameters
        "pwr": (
            "Exponent on the lower zone storage",
            "-"
        ),
        "flz": (
            "Lower zone function",
            "-"
        ),

        # Channel routing parameters
        "r2n": (
            "Channel Manning's n",
            "-"
        ),
        "r1n": (
            "Overbank Manning's n",
            "-"
        ),
        "mndr": (
            "Meander factor",
            "-"
        ),
        "widep": (
            "Channel width to depth ratio",
            "-"
        ),
        "aa2": (
            "Bankfull/drainage area relationship intercept",
            "-"
        ),
        "aa3": (
            "Bankfull/drainage area relationship coefficient",
            "-"
        ),
        "aa4": (
            "Bankfull/drainage area relationship exponent",
            "-"
        ),

        # IWF 2 and 3 – PDMROF/LATFLOW
        "CMAX": (
            "Maximum storage capacity",
            "m"
        ),
        "CMIN": (
            "Minimum storage capacity",
            "m"
        ),
        "B": (
            "Shape factor",
            "-"
        ),
        "K1": (
            "Time constant for the first linear reservoir",
            "hr"
        ),
        "K2": (
            "Time constant for the second linear reservoir",
            "hr"
        ),

        # PBSM parameters
        "fetch": (
            "Distance of unobstructed wind flow",
            "m"
        ),
        "ht": (
            "Vegetation height",
            "-"
        ),
        "n_s": (
            "Vegetation number density",
            "count m-2"
        ),
        "a_s": (
            "Vegetation diameter",
            "m**2"
        ),
        "distrib": (
            "Snow distribution factor",
            "-"
        ),

        # Irrigation module
        "irflg": (
            "Irrigation",
            "integer"
        ),
        "irt1": (
            "Start hour in day for irrigation",
            "hour"
        ),
        "irt2": (
            "Stop hour in day for irrigation",
            "hour"
        ),
        "irijday1": (
            "Julian day annual start of irrigation",
            "day"
        ),
        "irijday2": (
            "Julian day annual end of irrigation",
            "day"
        ),
        "irignd": (
            "Number of soil layers in irrigated GRUs",
            "1"
        ),
        "irthlmin": (
            "Field capacity fraction for irrigation demand",
            "-"
        ),
    }

    # ==========================================================
    # PROCESS MODE
    # ==========================================================
    if mode == "drainage":

        if gru_column not in gdf.columns:
            raise ValueError(
                f"{gru_column} not found"
            )

        gdf[gru_column] = gdf[gru_column].apply(
            convert_to_list
        )

        gru_array, dim_ngru = reshape_layers(
            gdf[gru_column],
            shape,
            layers_last=layers_last,
        )

        # ------------------------------------------------------
        # GRU dimensions follow layers_last
        # ------------------------------------------------------
        if layers_last:
            layer_dims = dims_out + ("NGRU",)
        else:
            layer_dims = ("NGRU",) + dims_out

        db["GRU"] = (
            layer_dims,
            gru_array
        )

        # ------------------------------------------------------
        # Integer drainage variables
        # ------------------------------------------------------
        for var in [
            "Rank",
            "Next",
            "IAK",
            "Chnl",
            "Reach"
        ]:

            if var in gdf.columns:

                db[var] = (
                    dims_out,
                    reshape_grid(
                        gdf[var],
                        shape,
                        "int32"
                    )
                )

        # ------------------------------------------------------
        # Float drainage variables
        # ------------------------------------------------------
        for var in [
            "DA",
            "Bankfull",
            "ChnlSlope",
            "Elev",
            "ChnlLength",
            "IntSlope",
            "GridArea"
        ]:

            if var in gdf.columns:

                arr = reshape_grid(
                    gdf[var],
                    shape
                )

                db[var] = (
                    dims_out,
                    arr
                )

    # ==========================================================
    # PARAMETER MODE
    # ==========================================================
    elif mode == "parameter":

        float_vars = [
            "sdep",
            "xslp",
            "dd",
            "zsnl",
            "zpls",
            "zplg",
            "pwr",
            "flz",
            "r2n",
            "r1n",
            "mndr",
            "widep",
            "aa2",
            "aa3",
            "aa4",
            "fetch",
            "ht",
            "n_s",
            "a_s",
            "distrib",
            "irt1",
            "irt2",
            "irijday1",
            "irijday2",
            "irthlmin",
        ]

        int_vars = [
            "iwf",
            "immesh",
            "irflg",
            "irignd",
        ]

        # ------------------------------------------------------
        # Single-layer floating-point variables
        # ------------------------------------------------------
        for var in float_vars:

            if var in gdf.columns:

                db[var] = (
                    dims_out,
                    reshape_grid(
                        gdf[var],
                        shape,
                        "float32"
                    )
                )

        # ------------------------------------------------------
        # Single-layer integer variables
        # ------------------------------------------------------
        for var in int_vars:

            if var in gdf.columns:

                db[var] = (
                    dims_out,
                    reshape_grid(
                        gdf[var],
                        shape,
                        "int32"
                    )
                )

        # ------------------------------------------------------
        # Soil-layer variables
        # ------------------------------------------------------
        for var in [
            "clay",
            "sand",
            "orgm"
        ]:

            if var in gdf.columns:

                arr, nsol = reshape_layers(
                    gdf[var],
                    shape,
                    layers_last=layers_last,
                )

                if layers_last:
                    layer_dims = (
                        dims_out + ("nsol",)
                    )
                else:
                    layer_dims = (
                        ("nsol",) + dims_out
                    )

                db[var] = (
                    layer_dims,
                    arr
                )

        # ------------------------------------------------------
        # GRU-layer variables
        # ------------------------------------------------------
        for var in [
            "elevation",
            "slope",
            "aspect",
            "delta",
            "curvature",
            "skyviewfactor"
        ]:

            if var in gdf.columns:

                arr, ngru = reshape_layers(
                    gdf[var],
                    shape,
                    layers_last=layers_last,
                )

                if layers_last:
                    layer_dims = (
                        dims_out + ("ngru",)
                    )
                else:
                    layer_dims = (
                        ("ngru",) + dims_out
                    )

                db[var] = (
                    layer_dims,
                    arr
                )

    # ==========================================================
    # APPLY VARIABLE ATTRIBUTES
    # ==========================================================
    for var in db.data_vars:

        if var in variable_attributes:

            lname, units = (
                variable_attributes[var]
            )

            db[var].attrs.update({
                "standard_name": var,
                "long_name": lname,
                "units": units,
                "grid_mapping": crs_name,
            })

    # ==========================================================
    # ENCODING
    # ==========================================================
    encoding = {}

    for var in db.data_vars:

        if db[var].dtype.kind == "f":

            encoding[var] = {
                "_FillValue": np.float32(-9999)
            }

        elif db[var].dtype.kind == "i":

            encoding[var] = {
                "_FillValue": np.int32(-9999)
            }

    # ==========================================================
    # WRITE NETCDF
    # ==========================================================
    db.to_netcdf(
        output_nc_path,
        encoding=encoding
    )

    db.load()

    print(
        f"✓ NetCDF created: {output_nc_path}"
    )

    return db

# Usage:
# MESH_drainage_database file
#write_mesh_nc(gdf, "forcing_regular.nc", "drainage.nc", mode="drainage", sort_by="Rank", layers_last=True)

# MESH_parameters file
#write_mesh_nc(gdf, "forcing_rotated.nc", "parameters.nc", mode="parameter", sort_by="Rank", layers_last=True)




## Step-1: Function to produce the shapefile of the forcing grid.
def expand_matrix(lat, lon):
    """
    Same edge-expansion logic used by EASYMORE for 2D grids.
    """
    m, n = lat.shape

    expanded_lat = np.zeros((m + 2, n + 2))
    expanded_lon = np.zeros((m + 2, n + 2))

    expanded_lat[1:-1, 1:-1] = lat
    expanded_lon[1:-1, 1:-1] = lon

    expanded_lat[:, 0] = expanded_lat[:, 1] + (
        expanded_lat[:, 1] - expanded_lat[:, 2]
    )
    expanded_lat[:, -1] = expanded_lat[:, -2] + (
        expanded_lat[:, -2] - expanded_lat[:, -3]
    )
    expanded_lat[0, :] = expanded_lat[1, :] + (
        expanded_lat[1, :] - expanded_lat[2, :]
    )
    expanded_lat[-1, :] = expanded_lat[-2, :] + (
        expanded_lat[-2, :] - expanded_lat[-3, :]
    )

    expanded_lon[:, 0] = expanded_lon[:, 1] + (
        expanded_lon[:, 1] - expanded_lon[:, 2]
    )
    expanded_lon[:, -1] = expanded_lon[:, -2] + (
        expanded_lon[:, -2] - expanded_lon[:, -3]
    )
    expanded_lon[0, :] = expanded_lon[1, :] + (
        expanded_lon[1, :] - expanded_lon[2, :]
    )
    expanded_lon[-1, :] = expanded_lon[-2, :] + (
        expanded_lon[-2, :] - expanded_lon[-3, :]
    )

    return expanded_lat, expanded_lon


def lat_lon_shp(lat, lon):
    """
    Direct extraction of EASYMORE polygon generation logic.
    """

    df = pd.DataFrame()

    df["Lat_Up_Left"] = lat[:-2, :-2].flatten()
    df["Lat_Left"] = lat[1:-1, :-2].flatten()
    df["Lat_Low_Left"] = lat[2:, :-2].flatten()
    df["Lat_Low"] = lat[2:, 1:-1].flatten()
    df["Lat_Low_Right"] = lat[2:, 2:].flatten()
    df["Lat_Right"] = lat[1:-1, 2:].flatten()
    df["Lat_Up_Right"] = lat[:-2, 2:].flatten()
    df["Lat_Up"] = lat[:-2, 1:-1].flatten()

    df["Lon_Up_Left"] = lon[:-2, :-2].flatten()
    df["Lon_Left"] = lon[1:-1, :-2].flatten()
    df["Lon_Low_Left"] = lon[2:, :-2].flatten()
    df["Lon_Low"] = lon[2:, 1:-1].flatten()
    df["Lon_Low_Right"] = lon[2:, 2:].flatten()
    df["Lon_Right"] = lon[1:-1, 2:].flatten()
    df["Lon_Up_Right"] = lon[:-2, 2:].flatten()
    df["Lon_Up"] = lon[:-2, 1:-1].flatten()

    df["Lat_C"] = lat[1:-1, 1:-1].flatten()
    df["Lon_C"] = lon[1:-1, 1:-1].flatten()

    directions = [
        ("Up_Left", 4),
        ("Left", 2),
        ("Low_Left", 4),
        ("Low", 2),
        ("Low_Right", 4),
        ("Right", 2),
        ("Up_Right", 4),
        ("Up", 2),
    ]

    for name, divisor in directions:

        if divisor == 2:
            df[f"Point_Lat_{name}"] = (
                df[f"Lat_{name}"] + df["Lat_C"]
            ) / 2
            df[f"Point_Lon_{name}"] = (
                df[f"Lon_{name}"] + df["Lon_C"]
            ) / 2

        else:
            if name == "Up_Left":
                a, b = "Up", "Left"
            elif name == "Low_Left":
                a, b = "Low", "Left"
            elif name == "Low_Right":
                a, b = "Low", "Right"
            else:
                a, b = "Up", "Right"

            df[f"Point_Lat_{name}"] = (
                df[f"Lat_{name}"]
                + df[f"Lat_{a}"]
                + df[f"Lat_{b}"]
                + df["Lat_C"]
            ) / 4

            df[f"Point_Lon_{name}"] = (
                df[f"Lon_{name}"]
                + df[f"Lon_{a}"]
                + df[f"Lon_{b}"]
                + df["Lon_C"]
            ) / 4

    def make_polygon(r):
        return Polygon([
            (r["Point_Lon_Up"], r["Point_Lat_Up"]),
            (r["Point_Lon_Up_Right"], r["Point_Lat_Up_Right"]),
            (r["Point_Lon_Right"], r["Point_Lat_Right"]),
            (r["Point_Lon_Low_Right"], r["Point_Lat_Low_Right"]),
            (r["Point_Lon_Low"], r["Point_Lat_Low"]),
            (r["Point_Lon_Low_Left"], r["Point_Lat_Low_Left"]),
            (r["Point_Lon_Left"], r["Point_Lat_Left"]),
            (r["Point_Lon_Up_Left"], r["Point_Lat_Up_Left"]),
            (r["Point_Lon_Up"], r["Point_Lat_Up"])
        ])

    df["geometry"] = df.apply(make_polygon, axis=1)

    gdf = gpd.GeoDataFrame(
        {
            "ID_s": np.arange(len(df)) + 1,
            "lat_s": df["Lat_C"],
            "lon_s": df["Lon_C"],
            "geometry": df["geometry"],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )
    return gdf

def nc_to_easymore_polygons(
    nc_file,
    lat_var,
    lon_var,
    output_gpkg,
):
    ds = nc4.Dataset(nc_file)
    lat = ds.variables[lat_var][:]
    lon = ds.variables[lon_var][:]

    # EASYMORE case 1
    if lat.ndim == 1 and lon.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon, lat)

    # EASYMORE case 2
    elif lat.ndim == 2 and lon.ndim == 2:
        lat2d = np.asarray(lat)
        lon2d = np.asarray(lon)

    else:
        raise ValueError(
            "Irregular grids require Voronoi generation "
            "(EASYMORE case 3)."
        )
    lat_exp, lon_exp = expand_matrix(lat2d, lon2d)
    gdf = lat_lon_shp(lat_exp, lon_exp)
    gdf.to_file(output_gpkg, driver="GPKG")
    ds.close()
    return gdf

# Usage Example
#gdf = nc_to_easymore_polygons(
#    nc_file="Final_CaSR_Grid.nc",
#    lat_var="lat",
#    lon_var="lon",
#    output_gpkg="new_source_polygons.gpkg"
#)


## Step-12: Function to mask out specific raster values into nodate
def mask_raster_value_to_nadata(raster_in, mask_values, raster_out):
    # Open the input raster file
    with rasterio.open(raster_in) as src:
        # Read the data into a numpy array
        data = src.read(1)  # Read the first band (8-bit integer)
        # Mask out the specified values (set them to nodata)
        mask = np.isin(data, mask_values)
        data[mask] = src.nodata  # Set masked values to NoData
        # Get the metadata from the source raster to copy over
        metadata = src.meta.copy()
        # Save the modified data to a new file
        with rasterio.open(raster_out, 'w', **metadata) as dst:
            dst.write(data, 1)  # Write to the first band
#    return data
# Example usage
# raster_in = "input_raster.tif"  # Path to the input raster file
# raster_out = "masked_raster.tif"  # Path for the output raster file
# mask_values = [247, 255]  # Values to mask out (you can change these values)
# mask_raster_value_to_nadata(raster_in, mask_values, raster_out)

## Step-16: # Function to convert a raster by to polygon
def convert_raster_to_vector(raster_in, vector_out):
    # Step 1: Open the raster
    with rasterio.open(raster_in) as src:
        image = src.read(1)        # Read the first band
        nodata_value = src.nodata  # Extract NoData value, which may be None
        # Create mask to ignore NoData values
        if nodata_value is not None:
            mask = image != nodata_value  # Mask out NoData values
        else:
            mask = np.ones_like(image, dtype=bool)  # If NoData is None, select all data
        # Get the CRS (Coordinate Reference System) of the raster
        image_crs = src.crs
    # Step 2: Convert raster to polygons
    results = shapes(image, mask=mask, transform=src.transform)
    # Step 3: Convert results to a GeoDataFrame
    polygons = []
    for geom, value in results:
        polygons.append({
            'geometry': shape(geom),
            'value': value
        })
    # Create a GeoDataFrame from the polygons
    gdf = gpd.GeoDataFrame(polygons, crs=image_crs)
    gdf = gdf.dissolve()
    # Step 4: Save as a shapefile
    gdf.to_file(vector_out)
    return gdf


## Step-14: # Function to mask a raster by a raster
def mask_raster_by_raster(raster_in1, raster_in2, raster_out):
    # Open the raster files using rasterio
    with rasterio.open(raster_in1) as src1, rasterio.open(raster_in2) as src2:
        # Read the data as numpy arrays (first bands of both rasters)
        raster1 = src1.read(1)
        raster2 = src2.read(1)
        meta = src1.meta.copy()
        nodata_value = src1.nodata
        # Ensure both rasters are the same shape
        if raster1.shape != raster2.shape:
            raise ValueError("Rasters have different dimensions!")
        # Create a mask: Set values in raster1 to nodata where raster2 is 0 or NaN
        mask = (raster2 <= 0) | np.isnan(raster2)  # This will work if raster2 is floating
        # Apply the mask to raster1
        masked_raster = np.where(mask, nodata_value, raster1)
        # Optionally, save the result as a new raster file
        with rasterio.open(raster_out, 'w', **meta) as dst:
            dst.write(masked_raster, 1)  # Write to the first band
#   return masked_raster
# masked_raster now holds the values of raster1 where raster2 is not 0 or NaN


## Step-2: Convert polygon to polyline
def polygon_to_polyline(vector_in, vector_out):
    # Check if vector_in is a GeoDataFrame (vector data)
    if isinstance(vector_in, gpd.GeoDataFrame):
        gdf = vector_in
    else:
        # Otherwise, assume it's a file path and load it
        gdf = gpd.read_file(vector_in)
    # List to store the polyline geometries
    polyline_geometries = []
    # Iterate over each row in the GeoDataFrame
    for _, row in gdf.iterrows():
        geometry = row['geometry']
        # If the geometry is a Polygon or MultiPolygon, convert to polylines
        if isinstance(geometry, Polygon):
            # Convert the polygon to its exterior and interior (holes) as LineString
            polyline_geometries.append(LineString(geometry.exterior.coords))
            for interior in geometry.interiors:
                polyline_geometries.append(LineString(interior.coords))
        elif isinstance(geometry, MultiPolygon):
            # For MultiPolygon, iterate through each individual Polygon
            for poly in geometry:
                polyline_geometries.append(LineString(poly.exterior.coords))
                for interior in poly.interiors:
                    polyline_geometries.append(LineString(interior.coords))
    # Create a new GeoDataFrame for the polyline geometries
    polyline_gdf = gpd.GeoDataFrame(geometry=polyline_geometries)
    # Set the CRS (Coordinate Reference System) of the new GeoDataFrame to be the same as the original
    polyline_gdf.set_crs(gdf.crs, allow_override=True, inplace=True)
    # Save the resulting polyline shapefile
    polyline_gdf.to_file(vector_out)
    # Optionally, return the modified raster for further use
    return polyline_gdf

# Usage example:
# vector_in = "input_polygon.shp"
# vector_out = "output_polyline.shp"
# polygon_to_polyline(vector_in, vector_out)


## Step-3: Rasterize polyline using a value 1 for a polyline that touches the raster and 0 otherwises.
def rasterize_polyline(vector_in, raster_in, raster_out):
    # Check if vector_in is a GeoDataFrame (vector data)
    if isinstance(vector_in, gpd.GeoDataFrame):
        gdf = vector_in
    else:
        # Otherwise, assume it's a file path and load it
        gdf = gpd.read_file(vector_in)
    # Load the raster that covers the entier polyline area
    with rasterio.open(raster_in) as src:
        raster = src.read(1)  # Load raster data
        transform = src.transform
        meta = src.meta
    # Rasterize the polyline to create a mask (polyline area as 1)
    polyline_raster = rasterize(
        [(geom, 1) for geom in gdf.geometry],
        out_shape=raster.shape,
        transform=transform,
        fill=0,
        dtype='uint8',
        all_touched=True
    )
    with rasterio.open(raster_out, 'w', **meta) as dst:
        dst.write(polyline_raster, 1)
    # Optionally, return the modified raster for further use
    return polyline_raster

# Example usage
# vector_in = 'path_to_polyline_shapefile.shp'
# raster_in = 'path_to_raster_file.tif'
# raster_out = 'path_to_output_rasterized_polyline_file.tif'
# Rasterize the polyline and save the output
# out = rasterize_polyline(vector_in, raster_in, raster_out)

## Step-4: Function to mask an input raster by the rasterized polyline: inside and outside
## Use masktype = 1 for inside or 0 for out
def mask_by_rasterize_polyline(raster_in1, raster_in2, raster_out, masktype):
    # Check if raster_in is a file path or a NumPy array (raster data)
    if isinstance(raster_in1, np.ndarray):
        # If it's already a raster array, use it directly
        raster1 = raster_in1  
    else:
        # Load the raster that covers the entier polyline area
        with rasterio.open(raster_in1) as src1:
            raster1 = src1.read(1)  # Load raster data
            transform1 = src1.transform
            meta1 = src1.meta
    # Check if raster_in is a file path or a NumPy array (raster data)
    if isinstance(raster_in2, np.ndarray):
        # If it's already a raster array, use it directly
        raster2 = raster_in2
    else:
        # Load the raster that covers the entier polyline area
        with rasterio.open(raster_in2) as src2:
            raster2 = src2.read(1)  # Load raster data
            transform2 = src2.transform
            meta2 = src2.meta.copy()
            nodata_value2 = src2.nodata    
    # Ensure both rasters have the same shape (dimensions)
    if raster1.shape != raster2.shape:
        raise ValueError("Input rasters must have the same dimensions")
        return
    # Start the masking process based on the masktype: inside or outside
    if masktype == 1:
        # Set values in raster2 to raster2 where raster1 has 0
        masked_raster = np.where(raster1 == 0, raster2, nodata_value2)
    else:
        # Mask cells where raster1 has 1 and transfer corresponding values from raster2
        masked_raster = np.where(raster1 == 1, raster2, nodata_value2)
    # Write the output masked raster to the specified file
    with rasterio.open(raster_out, 'w', **meta2) as dst:
        dst.write(masked_raster, 1)
    # Optionally, return the modified raster for further use
    return masked_raster

# Example usage
# raster_in1 = 'path_to_masker_raster_file.tif'
# raster_in2 = 'path_to_raster_file.tif'
# raster_out = 'path_to_output_raster.tif'
# masktype = 1 or 0

# Rasterize the polyline and save the output
# out = mask_by_rasterize_polyline(raster_in1, raster_in2, raster_out, masktype)



## Step-11-1: Flow direction definitions and their mappings
def get_flowdir_and_offsets():
    # Define the Flowdir_id and the 2D movement offsets (direction_map)
    Flowdir_id = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128])
    direction_map = np.array([
        [0, 0],   # 0: No movement (not used, but added for completeness)
        [0, 1],   # 1: east
        [1, 1],   # 2: southeast
        [1, 0],   # 4: south
        [1, -1],  # 8: southwest
        [0, -1],  # 16: west
        [-1, -1], # 32: northwest
        [-1, 0],  # 64: north
        [-1, 1],  # 128: northeast
    ])
    return Flowdir_id, direction_map
# Example usage
# Flowdir_id, direction_map = get_flowdir_and_offsets()


## Step-19: Mask the boundary of the adjecent cell to the nodata cell (cell that touch the polyline)
def extract_adjacent_to_nodata(raster_in, flowdir_in, raster_out):
    # Open the input raster
    if os.path.exists(raster_out):
        os.remove(raster_out)

    with rasterio.open(raster_in) as src:
        # Read the raster data (assumes single-band raster)
        data = src.read(1)
        nodata_value = src.nodata  # Get the nodata value
        transform = src.transform
        meta = src.meta.copy()
        # If the nodata value is None, set it to a default value (-9999)
        if nodata_value is None:
            nodata_value = -9999  # Assign a default nodata value
        # Ensure the data is treated as a float to avoid issues with integer types and to allow comparison with NaN
        data = data.astype(float)
        # Create a boolean array where nodata and NaN values are True (1.0), and non-nodata values are False (0.0)
        nodata_mask = np.where((data == nodata_value) | np.isnan(data), True, False)
        # Create a binary mask of pixels adjacent to nodata (using binary dilation)
        dilated_mask = binary_dilation(nodata_mask, structure=np.ones((3, 3)))
        adjacency_mask = dilated_mask & ~nodata_mask
        # Create an output array and set all pixels to nodata value initially
        output_data = np.full_like(data, nodata_value, dtype=data.dtype)
        # Now copy the adjacent pixels to the output data (only adjacent to nodata cells)
        output_data[adjacency_mask] = data[adjacency_mask]

    # Read the flow direction raster
    with rasterio.open(flowdir_in) as src1:
        flow_dir = src1.read(1)

    # Get flow direction definitions and their mappings
    Flowdir_id, direction_map = get_flowdir_and_offsets()

    # Initialize Indices of the outlet location
    idx_xx = np.argwhere(output_data > 0)                     
    idx_yy = idx_xx.copy()
    # To remove cells that flow to each other
    idx_zz = flow_dir[idx_yy[:, 0],idx_yy[:, 1]]
    idx_yy = idx_yy + direction_map[np.array([np.where(Flowdir_id == b)[0][0] for b in idx_zz])]
    # Get the indices where their next values are not NoData
    non_nodata_indices = idx_xx[np.argwhere(data[idx_yy[:, 0],idx_yy[:, 1]] != nodata_value).flatten()]
    output_data[non_nodata_indices[:, 0], non_nodata_indices[:, 1]] = nodata_value
    # Write the modified data to the output raster
    with rasterio.open(raster_out, 'w', **meta) as dst:
        dst.write(output_data, 1)
    return output_data

# Example usage
#input_raster = 'K:\\NAS_Project\\Beluga\\GL\\junk2\\minor_output_raster.tif'
#output_raster = 'K:\\NAS_Project\\Beluga\\GL\\junk2\\new_minor_output_raster.tif'
#output_data = extract_adjacent_to_nodata(input_raster, output_raster)


## Step-5: Calculate area of the grided or subbasin shapefile polygon
def calculate_polygon_areas(vector_in, infield, target_crs_epsg, vector_out):

    # Check if invector is a GeoDataFrame (vector data)
    if isinstance(vector_in, gpd.GeoDataFrame):
        gdf = vector_in
    else:
        # Otherwise, assume it's a file path and load it
        gdf = gpd.read_file(vector_in)

    # Extract the crs of the input data for later use
    input_crs_epsg = gdf.crs
    # Reproject to a projected CRS (e.g = ESRI:102009 for NAD 1983 Lambert North America)
    gdf = gdf.to_crs(target_crs_epsg)
    # Calculate the area of each geometry (in square meters if using ESRI:102009 or similar)
    gdf[infield] = gdf.geometry.area
    # Reproject back to the original shapefile CRS (e.g = EPSG:4326 - WGS 84)
    gdf = gdf.to_crs(input_crs_epsg)
    # Save the output GeoDataFrame with areas as a new shapefile
    gdf.to_file(vector_out)
    # Optionally, return the GeoDataFrame with area data
    return gdf  

## Example usage
# vector_in = "/home/zelalem/scratch/GL/gl_polygon.shp"          # Replace with your input shapefile path
# vector_out = "/home/zelalem/scratch/GL/area_gl_polygon.shp"    # Replace with your desired output path
# infield = name of the column for the area 
# target_crs_epsg = "ESRI:102009"
# Call the function to calculate area
# gdf = calculate_polygon_areas(vector_in, infield, target_crs_epsg, vector_out)


## Step-6: Calculate intersection between polygon and lake / reservoir
def add_intersection_fraction(vector_in1, vector_in2, target_crs_epsg, infield):
    # Load the first vector data
    if isinstance(vector_in1, gpd.GeoDataFrame):
        gdf1 = vector_in1
    else:
        gdf1 = gpd.read_file(vector_in1)
    # Load the second vector data
    if isinstance(vector_in2, gpd.GeoDataFrame):
        gdf2 = vector_in2
    else:
        gdf2 = gpd.read_file(vector_in2)
    # Extract the CRS of the first shapefile
    input_crs_epsg = gdf1.crs
    # Re-project both shapefiles to the target CRS for accurate area calculations
    gdf1 = gdf1.to_crs(target_crs_epsg)
    gdf2 = gdf2.to_crs(target_crs_epsg)
    # Perform the intersection of all geometries in gdf1 with all geometries in gdf2
    # Use a spatial join to find all intersecting pairs
    gdf1['intersection'] = gdf1.geometry.apply(lambda geom: gdf2.geometry.intersection(geom))
    # Filter out invalid intersections (including empty ones)
    gdf1['intersection_area'] = gdf1['intersection'].apply(lambda x: x.area if x.is_valid else 0)
    # Calculate the area of the original geometries
    gdf1['area'] = gdf1.geometry.area
    # Calculate the fraction of intersection
    gdf1[infield] = gdf1['intersection_area'] / gdf1['area']
    # Drop intermediate columns to clean up the result
    gdf1 = gdf1.drop(columns=['intersection', 'intersection_area', 'area'])
    # Re-project the results back to the original CRS
    gdf1 = gdf1.to_crs(input_crs_epsg)
    # Return the GeoDataFrame with the intersection fraction
    return gdf1

# Example usage
# vector_in1 = "path_to_first_shapefile.shp"
# vector_in2 = "path_to_second_shapefile.shp"
# infield = name of the column for the fractional area 
# target_crs_epsg = "ESRI:102009"
# gdf = add_intersection_fraction(vector_in1, vector_in2, target_crs_epsg, infield)

## Step-18: Convert cell id into row and column index
# Step 1: Extract row and column indices
def extract_row_col_indices(raster_in, dataframe_in, longitude_col, latitude_col, indices_out):
    # Open the GeoTIFF raster file
    with rasterio.open(raster_in) as src:
        # Get the transformation from geographic coordinates to pixel coordinates
        transform = src.transform
        # Initialize an empty list to store the indices
        indices = []
        # Loop through each row in the DataFrame (longitude, latitude)
        for _, row in dataframe_in.iterrows():
            lon = row[longitude_col]
            lat = row[latitude_col]
            # Convert the longitude and latitude to row and column indices using the raster's transform
            col, row = ~transform * (lon, lat)  # ~transform gives inverse transformation
            # Check if row or col is NaN or out of bounds
            if np.isnan(col) or np.isnan(row) or col < 0 or col >= src.width or row < 0 or row >= src.height:
                indices.append((None, None))  # Out of bounds or NaN, append None
            else:
                col = int(col)  # Convert to integer for column index
                row = int(row)  # Convert to integer for row index
                indices.append((row, col))
        # Add the indices as a new column to the DataFrame
        dataframe_in[indices_out] = indices

    return dataframe_in


# Step 2: Extract values based on the row and column indices
def extract_values_using_row_col_indices(raster_in, dataframe_in, indices_in, field_out):
    # Open the GeoTIFF raster file
    with rasterio.open(raster_in) as src:
        # Initialize an empty list to store the extracted values
        values = []
        # Read the raster data for the first band (adjust if you have more bands)
        band_data = src.read(1)
        # Get the dimensions of the raster (height and width)
        height, width = band_data.shape
        # Loop through each row in the DataFrame and extract values using the indices
        for _, row in dataframe_in.iterrows():
            # Get the value from the 'LoFinalOut' column
            indices = row[indices_in]
            # If the value is a string, convert it into a tuple
            if isinstance(indices, str):
                try:
                    indices = ast.literal_eval(indices)
                except (ValueError, SyntaxError):
                    values.append(None)  # If conversion fails, append None and skip
                    continue
            # If the value is already a tuple, we assume it has the correct format
            if isinstance(indices, tuple) and len(indices) == 2:
                row_idx, col_idx = indices
            else:
                values.append(None)  # If the tuple is invalid, append None
                continue

            # Check if either index is None or out of bounds and skip this row if so
            if row_idx is None or col_idx is None:
                values.append(None)  # Append None for invalid indices
                continue
            # Check if indices are within bounds of the raster
            if row_idx < 0 or row_idx >= height or col_idx < 0 or col_idx >= width:
                values.append(None)  # Append None if out of bounds
                continue
            # Extract the value from the raster data at the given row and column
            value = band_data[row_idx, col_idx]
            values.append(value)
        # Add the extracted values as a new column to the DataFrame
        dataframe_in[field_out] = values

    return dataframe_in

## Step-4: Rasterize polygon using a given column name of the the polygon for its raster value
def rasterize_polygon(vector_in, raster_in, infield, indtype, raster_out):
    '''
    invector_in: input, vector, the vector to be rasterized.
    infield: input, string. field of input vector to use as a burn-in value.
    infield_dtype: input, string. data type of infield, used to rasterize invector.
    Note: Avaialble dtypes for rasterio: 'int16', 'int32', 'float32', 'float64'(reference: https://test2.biogeo.ucdavis.edu/rasterio/_modules/rasterio/dtypes.html)
    raster_in: input, raster, reference raster to get meta. 
    raster_out: output, raster, path of output raster.    
    '''
    # Check if vector_in is a GeoDataFrame (vector data)
    if isinstance(vector_in, gpd.GeoDataFrame):
        gdf = vector_in
    else:
        # Otherwise, assume it's a file path and load it
        gdf = gpd.read_file(vector_in)   
    # copy and update the metadata from the raster_in for the output
    with rasterio.open(raster_in) as src:
        ref_mask = src.read_masks(1)
        meta = src.meta.copy()
        nodatavals = src.nodatavals

    meta.update(count=1, dtype=indtype, compress='lzw') 
    with rasterio.open(raster_out, 'w+', **meta) as out:
        out_arr = out.read(1)
        # burn the features into the raster and write it out
        # this is where we create a generator of geom, value pairs to use in rasterizing
        shapes = ((geom,value) for geom, value in zip(gdf['geometry'], gdf[infield]))  
        # Areas not covered by input geometries are replaced with a fill value.
        # Note that this process may induce pixels missing if the pixels' center is not within the polygon.
        # reference: https://rasterio.readthedocs.io/en/latest/api/rasterio.features.html
        burned = rasterio.features.rasterize(shapes=shapes, out=out_arr, fill=nodatavals, transform=out.transform)
        burned_ma = np.ma.masked_array(burned, ref_mask==0)
        out.write(burned_ma,1)    
    return burned_ma

# Example usage
# vector_in = 'path_to_polygon_shapefile.shp'
# raster_in = 'path_to_reference raster to get meta.tif'
# infield = input, string. field of input vector to use as a burn-in value.
# indtype = dtypes for rasterio: 'int16', 'int32', 'float32', 'float64'
# raster_out = 'path_to_output_raster_file.tif'
#
# Rasterize the polygon and save the output
# out = rasterize_polygon(vector_in, raster_in, infield, indtype, raster_out)


## Step-11: Assign next_id for every grid based on the given inputs
# Extract the indices from the dataframe: apply lambda function to filter out invalid coordinates (None, None) and '(None, None)'
def extract_valid_indices(gdf, outlets_in):
    indices = []
    for coord in gdf[outlets_in]:
        coord = tuple(ast.literal_eval(coord)) if isinstance(coord, str) else coord
        if coord != '(None, None)' and coord != (None, None) and coord is not None:
            indices.append(coord)
    return np.array(indices)

def read_raster_and_vector(raster_in, vector_in):
    # Read the flow direction raster
    with rasterio.open(raster_in) as src:
        raster_out = src.read(1)

    # Check if vector_in is a GeoDataFrame (input vector data)
    if isinstance(vector_in, gpd.GeoDataFrame):
        vector_out = vector_in
    else:
        # Otherwise, assume it's a file path and load it
        vector_out = gpd.read_file(vector_in)

    return raster_out, vector_out
# use : 
# flow_dir, gdf = read_raster_and_vector(raster_in, vector_in)


def update_movement_indices(flow_dir, idx_yy):
    # Get flow direction definitions and their mappings
    Flowdir_id, direction_map = get_flowdir_and_offsets()
    # Get flow direction for each point
    idx_zz = flow_dir[idx_yy[:, 0], idx_yy[:, 1]]
    # Efficient mapping to direction indices
    direction_indices = np.searchsorted(Flowdir_id, idx_zz)  # Assuming Flowdir_id is sorted
    # New indices based on flow direction
    idx_yy += direction_map[direction_indices]
    return idx_yy
# Example usage
# updated_idx_yy = update_movement_indices(flow_dir, idx_yy)

def search_next_id_while_moving_down(idx_xx, idx_yy, flow_dir, rank_id_grid, next_id_grid):
    while idx_xx.shape[0] > 0:
        idx_yy = update_movement_indices(flow_dir, idx_yy)
        # Assign the next of the modeling grid after the outlet of the grid travels the minimum required river length
        next_id_grid[idx_xx[:, 0], idx_xx[:, 1]] = rank_id_grid[idx_yy[:, 0], idx_yy[:, 1]]
        # Compare values at the positions in next_id_grid and rank_id_grid using idx_xx
        mask = np.equal(next_id_grid[idx_xx[:, 0], idx_xx[:, 1]], rank_id_grid[idx_xx[:, 0], idx_xx[:, 1]])
        # Extract indices where the mask is True (i.e., where the values are equal)
        idx_xx = idx_xx[mask]
        idx_yy = idx_yy[mask]
        # Exit the loop if there are no valid indices remaining
        if idx_xx.shape[0] == 0:
            break
    return next_id_grid
# Example usage
# next_id_grid = search_next_id_while_moving_down(idx_xx, idx_yy, flow_dir, rank_id_grid, next_id_grid)

def assign_next_id(rank_id_grid, flow_direction_path1, vector_in, outlets_in1, outlets_in2, field_in1, field_in2, min_riverlength_in):
    # Get flow direction raster and vector shapefile   
    flow_dir, gdf = read_raster_and_vector(flow_direction_path1, vector_in)
    # Get flow direction definitions and their mappings
    Flowdir_id, direction_map = get_flowdir_and_offsets()
    # Check if rank_id_grid is already defined and has the same shape as flow_dir
    if rank_id_grid.shape != flow_dir.shape:
        raise ValueError("The shape of 'rank_id_grid' does not match the shape of 'flow_direction_grid'.")

    # To avoid disconnection at the edges and short rivers: minimum river length should be used
    if min_riverlength_in >= 1:
        # Extract the indices from the dataframe
        indices = extract_valid_indices(gdf, outlets_in1)
        # Initialize an empty array to store the new grid after moving
        next_id_grid = np.zeros_like(rank_id_grid)
        # Assign rank values to the grid for valid coordinates
        next_id_grid[indices[:, 0], indices[:, 1]] = 1

        # Initialize the indices of the pixcells location (exclude the main outlet) 
        idx_dd = np.argwhere((next_id_grid == 1) & (rank_id_grid != np.nanmax(rank_id_grid)))                     
        idx_xx = idx_dd.copy()
        idx_yy = idx_dd.copy()

        # Ensure the minimum river length is applied first
        for i in range(min_riverlength_in):
            idx_yy = update_movement_indices(flow_dir, idx_yy)
        # Find the next that is different from its rank.
        next_id_grid = search_next_id_while_moving_down(idx_xx, idx_yy, flow_dir, rank_id_grid, next_id_grid)

        # Convert the arrays into a DataFrame
        df = pd.DataFrame({
            field_in1: rank_id_grid[idx_dd[:, 0], idx_dd[:, 1]],
            field_in2: next_id_grid[idx_dd[:, 0], idx_dd[:, 1]]
        })
    else:
        # Extract the indices from the DataFrame
        idx_xx = extract_valid_indices(gdf, outlets_in1)
        idx_yy = extract_valid_indices(gdf, outlets_in2)        
        # Convert the arrays into a DataFrame
        df = pd.DataFrame({
            field_in1: rank_id_grid[idx_xx[:, 0], idx_xx[:, 1]],
            field_in2: rank_id_grid[idx_yy[:, 0], idx_yy[:, 1]]
        })
    # Merge the Rank-Next DataFrame into the polygon shapefile
    gdf = gdf.merge(df[[field_in1, field_in2]], on=field_in1, how='left')

    return gdf


# Optimized function to find all nodes in cycle loops
def find_cycle_nodes(vector_in, rank_id, next_id):

    # Check if vector_in is a GeoDataFrame (vector data)
    if isinstance(vector_in, gpd.GeoDataFrame):
        gdf = vector_in
    else:
        # Otherwise, assume it's a file path and load it
        gdf = gpd.read_file(vector_in)   

    node_map = dict(zip(gdf[rank_id], gdf[next_id]))
    visited_all = set()  # To track all visited nodes across iterations
    cycle_nodes = set()  # To store all unique cycle nodes

    # Function to find all nodes in the cycle starting from a given node
    def find_cycle_nodes_from(start_node):
        visited = set()  # Track visited nodes for this specific traversal
        path = []  # Keep track of the current path
        current_node = start_node
        while current_node is not None:
            if current_node in visited:
                # Cycle detected: return the nodes in the cycle
                cycle_start = current_node
                cycle_nodes_in_path = []
                while path:
                    node = path.pop()
                    cycle_nodes_in_path.append(node)
                    if node == cycle_start:
                        break
                return cycle_nodes_in_path
            if current_node in visited_all:
                return None  # Node already checked in a previous cycle, no need to check again
            visited.add(current_node)
            path.append(current_node)
            current_node = node_map.get(current_node)
        return None  # No cycle detected
    # Check for cycles starting from each node
    for node in node_map.keys():
        if node not in visited_all:  # Only check if the node wasn't visited in a previous cycle
            cycle_nodes_in_path = find_cycle_nodes_from(node)
            if cycle_nodes_in_path:
                cycle_nodes.update(cycle_nodes_in_path)  # Add all nodes in the cycle to the set
                visited_all.update(cycle_nodes_in_path)  # Mark all cycle nodes as visited
    return list(cycle_nodes)  # Convert set to list for final output


# Function to update the netxt_id using Rank to newRank map
def update_next_id(
    df,
    next_col="Next",
    rank_col="Rank",
    new_rank_col="NewRank",
    output_col="NewNext"
):
    """
    Update the next ID using a Rank -> NewRank mapping.
    Values not found in the mapping are assigned NaN.
    The maximum NewRank is assigned a Next value of 0.
    """
    mapping = dict(zip(df[rank_col], df[new_rank_col]))
    df[output_col] = df.apply(
        lambda row: mapping.get(row[next_col], np.nan)
        if pd.notna(row[next_col]) else np.nan,
        axis=1
    )
    # Set the last feature's Next value to 0
    df.loc[df[new_rank_col] == df[new_rank_col].max(), output_col] = 0
    return df

#def update_next_id(row):
#    # If the value in 'Next' corresponds to a rank, update it to the mapped 'NewRank'
#    if pd.notna(row['Next']) and row['Next'] in rank_to_newrank_map:
#        return rank_to_newrank_map[row['Next']]  # Update the Next column based on 'NewRank'
#    else:
#        return np.nan  # If 'Next' is not valid or not in the mapping, return NaN


# Function for Cummulative area Calculation
def calculate_accumulated_area(gdf, GridArea, DrainageArea, RankID, NextID):
    # Create a directed graph from the Node_ID -> Downstream_Node_ID relationship
    G = nx.DiGraph()
    for index, row in gdf.iterrows():
        if pd.notna(row[NextID]):
            G.add_edge(row[RankID], row[NextID])
    # Function to accumulate area from upstream to downstream with memoization
    def accumulate_area_upstream_to_downstream(node, G, gdf, memo={}):
        if node in memo:  # Check if already computed
            return memo[node]
        # Ensure the node exists in the DataFrame
        if node not in gdf[RankID].values:
            return 0  # Return 0 or some default value if the node is not found
        # Get the area for the current node
        current_area = gdf.loc[gdf[RankID] == node, GridArea].values[0]
        # Initialize accumulated_area with current node's area
        accumulated_area = current_area
        # If the node has upstream nodes, accumulate their area as well
        for upstream_node in G.predecessors(node):  # Traverse upstream nodes
            accumulated_area += accumulate_area_upstream_to_downstream(upstream_node, G, gdf, memo)
        # Store the result in memo to avoid recomputation
        memo[node] = accumulated_area
        return accumulated_area
    # Add the accumulated area for each node to the DataFrame
    gdf[DrainageArea] = gdf[RankID].apply(lambda x: accumulate_area_upstream_to_downstream(x, G, gdf))
    return gdf


## Step-7: Function to calculate the distance between two points (centroids) for river length
def calculate_ChnlLength_ChnlSlope(gdf, key_id, elev_col, length_col, slope_col, minslope):
    # Helper function to calculate the distance between two coordinates
    def calculate_distance(lat1, lon1, lat2, lon2):
        if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
            return np.nan
        coords_1 = (lat1, lon1)
        coords_2 = (lat2, lon2)
        return geodesic(coords_1, coords_2).meters

    # Calculate centroid coordinates for each polygon in the shapefile
    #gdf['centroid'] = gdf.geometry.centroid
    #gdf['Lat_Rank'] = gdf['centroid'].y
    #gdf['Lon_Rank'] = gdf['centroid'].x

    # Ensure we have the necessary columns and filter out rows with NaN in 'Rank' column (if any)
    df = gdf[[key_id, 'lat_s', 'lon_s', elev_col]].rename(columns={key_id: 'col_id', 'lat_s': 'lat2', 'lon_s': 'lon2', elev_col: 'Elev2'})
    df = df[df['col_id'].notna()]
    gdf['lat1'] = gdf['lat_s']
    gdf['lon1'] = gdf['lon_s']
    # Merge 'lat2', 'lon2', 'Elev2' columns into the original gdf based on 'Next' (assumed to be the connection key)
    gdf = gdf.merge(df[['col_id', 'lat2', 'lon2', 'Elev2']], left_on='Next', right_on='col_id', how='left')
    # Calculate distances for the 'length_col' (use the helper function inside apply())
    gdf[length_col] = gdf.apply(lambda row: calculate_distance(row['lat1'], row['lon1'], row['lat2'], row['lon2']), axis=1)
    # Calculate slope (elevation difference over distance) - vectorized operation
    gdf[slope_col] = np.where(gdf[length_col] != 0, (gdf[elev_col] - gdf['Elev2']) / gdf[length_col], np.nan)
    # Replace NaNs in slope with 0 and ensure slope is at least 'minslope'
    gdf[slope_col] = np.nan_to_num(gdf[slope_col], nan=0)  # Replace NaNs with 0
    gdf[slope_col] = np.maximum(gdf[slope_col], minslope)  # Ensure slope is >= minslope
    # remove additional columns added for calculation
    gdf = gdf.drop(columns=['col_id', 'lat1', 'lon1', 'lat2', 'lon2', 'Elev2'])
    return gdf
# Use: Calculate 'ChnlLength' and 'ChnlSlope'
# gdf = calculate_ChnlLength_ChnlSlope(gdf, 'Rank', 'Elev', 'ChnlLength', 'ChnlSlope', minslope=1.0e-6)


## Step-8: Calculate Bankfull area in m2 using Andreadis et al. (2013) equation
def compute_bankfull(vector_in, DrainageArea='DA'):
    # Check if invector is a GeoDataFrame (vector data)
    if isinstance(vector_in, gpd.GeoDataFrame):
        gdf = vector_in
    else:
        # Otherwise, assume it's a file path and load it
        gdf = gpd.read_file(vector_in)
    # Calculate the bankfull from the drainage area
    def calculate_bankfull(DA):
        # Based on (Wharton et al., 1989; Sweet and Geratz, 2003): Q = kA^c, where Q is discharge, A is the drainage area, and k and c are coefficients 
        # (Canada wide average is used from Han et al., 2020)
        Qmean = 0.0485 * DA**0.900
        # The Bankfull width and depth equation as derived by Moody and Troutman (2002) 
        BkfWidth = 7.20*Qmean**0.50 
        BkfDepth = 0.27*Qmean**0.39 
        # Bankfull cross-section area of river channel in m2
        BkfArea = BkfWidth * BkfDepth
        return max(1.0, BkfArea)  
    # Ensure the 'DA' column exists in the GeoDataFrame
    if DrainageArea not in gdf.columns:
        raise ValueError("The shapefile must contain a 'DrainageArea' column.")
    # Calculate Bankfull for each row and create a new column
    gdf['Bankfull'] = gdf[DrainageArea].apply(calculate_bankfull)
    gdf['Bankfull'] = gdf['Bankfull'].where(gdf[DrainageArea] > 0, np.nan)
    return gdf
# Example usage
# gdf = compute_bankfull(gdf, DrainageArea='DA')



## Step-9: calculate strahler stream order for river classification and possible reclassification function
def calculate_strahler_order(gdf, rank_col='Rank', next_node_col='Next', river_class_col='IAK', da_col='DA1'):
    # remove "river_class_col" if it exists
    gdf = gdf.copy()
    gdf = gdf.drop(columns=[river_class_col], errors='ignore')
    # Filter rows where rank_col is NaN, indicating outlet nodes
    df = gdf[~gdf[rank_col].isna()].copy()
    # Sort the DataFrame by drainage area (DA) in descending order to iterate downstream to upstream
    df = df.sort_values(by=da_col)
    # Initialize Strahler order to NaN
    df[river_class_col] = np.nan
    # Build a dictionary to store Strahler orders
    strahler_dict = {}
    # Keep track of child (upstream) relationships
    upstream_dict = df.groupby(next_node_col)[rank_col].apply(list).to_dict()
    # Find headwater nodes (nodes that are not listed in the Next column)
    headwaters = set(df[rank_col]) - set(df[next_node_col].dropna())
    # Start with headwaters, assigning order = 1
    for node in headwaters:
        strahler_dict[node] = 1
    # Iteratively compute Strahler orders downstream
    changed = True
    while changed:
        changed = False
        for _, row in df.iterrows():
            node = row[rank_col]
            if node in strahler_dict:
                continue  # already processed
            upstream_nodes = [n for n in upstream_dict.get(node, []) if n in strahler_dict]

            if len(upstream_nodes) != len(upstream_dict.get(node, [])):
                continue  # Wait until all upstream nodes are computed
            upstream_orders = [strahler_dict[n] for n in upstream_nodes]
            if not upstream_orders:
                continue  # No upstream info yet
            max_order = max(upstream_orders)
            count_max = upstream_orders.count(max_order)
            # Apply Strahler rule
            if count_max >= 2:
                strahler_dict[node] = max_order + 1
            else:
                strahler_dict[node] = max_order
            changed = True
    # Assign final orders back to the DataFrame
    df[river_class_col] = df[rank_col].map(strahler_dict)
    # Merge the Strahler order back into the original dataframe
    gdf = gdf.merge(df[[rank_col, river_class_col]], on=rank_col, how='left')
    # Replace values <= 0 with NaN in 'river_class' column
    gdf[river_class_col] = gdf[river_class_col].where(gdf[river_class_col] > 0, np.nan)
    return gdf

# Function to classify the strahler stream orders using three different method as below.
def classify_strahler_orders_jenks(gdf, rank_col='Rank', river_class_col='IAK', reclass_col='IAK5', IAKmax=5):
    """
    Classifies Strahler orders into IAKmax classes using Jenks Natural Breaks method.
    Handles NaN values by excluding them before classification.
    """
    # remove "reclass_col" if it exists
    gdf = gdf.copy()
    gdf = gdf.drop(columns=[reclass_col], errors='ignore')

    # Drop NaN values and create a copy
    df = gdf.dropna(subset=[rank_col]).copy()
    orders = np.array(df[river_class_col])
    # Get Jenks breaks
    breaks = jenkspy.jenks_breaks(orders, IAKmax)
    # Remove duplicate breaks
    breaks = np.unique(breaks)
    # Ensure the number of breaks is at least IAKmax + 1, as pd.cut requires one more bin edge than the number of classes
    if len(breaks) < IAKmax + 1:
        # If there are fewer breaks than expected, extend the breaks to at least IAKmax + 1
        breaks = np.linspace(min(orders), max(orders), IAKmax + 1)
    # Define labels as integers from 1 to IAKmax
    labels = [i+1 for i in range(IAKmax)]
    # Classify the orders into bins
    classes = pd.cut(orders, bins=breaks, labels=labels, include_lowest=True, duplicates='drop')
    # Assign the classified orders to the new column in the dataframe
    df[reclass_col] = classes.astype(int)
    # Merge the reclassified column back into the original dataframe
    gdf = gdf.merge(df[[rank_col, reclass_col]], on=rank_col, how='left')
    # Replace non-positive values with NaN in the reclassified column
    gdf[reclass_col] = gdf[reclass_col].where(gdf[reclass_col] > 0, np.nan)
    return gdf

def classify_strahler_orders_quantile(gdf, rank_col='Rank', river_class_col='IAK', reclass_col='IAK5', IAKmax=5):
    """
    Classifies Strahler orders into IAKmax classes using quantile classification.
    Handles NaN values by excluding them before classification.
    """
    # Drop NaN values and create a copy
    df = gdf.dropna(subset=[rank_col]).copy()
    orders = np.array(df[river_class_col])
    # Calculate the percentile-based bin edges
    bins = np.percentile(orders, np.linspace(0, 100, IAKmax + 1))
    # Remove duplicate bin edges if any
    bins = np.unique(bins)
    # Ensure the number of bins is at least IAKmax + 1 for pd.cut to work properly
    if len(bins) < IAKmax + 1:
        bins = np.linspace(min(orders), max(orders), IAKmax + 1)
    # Define labels as integers from 1 to IAKmax
    labels = [i + 1 for i in range(IAKmax)]
    # Classify the orders into bins
    classes = pd.cut(orders, bins=bins, labels=labels, include_lowest=True, duplicates='drop')
    # Assign the classified orders to the new column in the dataframe
    df[reclass_col] = classes.astype(int)
    # Merge the reclassified column back into the original dataframe
    gdf = gdf.merge(df[[rank_col, reclass_col]], on=rank_col, how='left')
    # Replace non-positive values with NaN in the reclassified column
    gdf[reclass_col] = gdf[reclass_col].where(gdf[reclass_col] > 0, np.nan)
    return gdf

def classify_strahler_orders_equal(gdf, rank_col='Rank', river_class_col='IAK', reclass_col='IAK5', IAKmax=5):
    """
    Classifies Strahler orders into IAKmax classes using equal interval classification.
    Handles NaN values by excluding them before classification.
    """
    df = gdf.dropna(subset=[rank_col]).copy()  # Explicitly create a copy after dropping NaN
    orders = np.array(df[river_class_col])
    min_val, max_val = orders.min(), orders.max()
    bins = np.linspace(min_val, max_val, IAKmax + 1)
    labels = [i+1 for i in range(IAKmax)]  # Labels as integers from 1 to IAKmax
    classes = pd.cut(orders, bins=bins, labels=labels, include_lowest=True)
    df[reclass_col] = classes.astype(int)  # Ensure 'river_class' is an integer type
    # Merge the river_class back into the original dataframe
    gdf = gdf.merge(df[[rank_col, reclass_col]], on=rank_col, how='left')
    # Replace values <= 0 with NaN in 'river_class' column
    gdf[reclass_col] = gdf[reclass_col].where(gdf[reclass_col] > 0, np.nan)
    return gdf

## Step-9.2: River Classification based on drainage area and calculate Channel Density
# Assuming you have a GeoDataFrame named 'gdf' with a column 'DA'
# Number of bins (same as IAKmax)
def river_class_using_da(gdf, DrainageArea='DA1', river_class_col='IAK', IAKmax=5):
    # Initialize the river class with IAKmax
    gdf[river_class_col] = 0
    # Replace non-positive values in the DrainageArea column with NaN
    gdf.loc[gdf[DrainageArea] <= 0, DrainageArea] = np.nan  
    # Log transformation of drainage area, avoiding log(0) and negative values
    gdf['LogDA'] = np.log(gdf[DrainageArea])
    # Calculate quantiles based on a condition for log-transformed drainage area, ignoring NaN values
    if IAKmax == 5:
        # Predefined quantiles [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]
        quantiles = np.nanquantile(gdf['LogDA'], [0.0, 0.1, 0.25, 0.5, 0.75, 0.9])
    else:
        # Equally spaced quantiles based on IAKmax
        quantiles = np.nanquantile(gdf['LogDA'], np.linspace(0, 1, IAKmax + 1))
    # Classify log-transformed drainage area into 'IAK' classes based on quantiles
    for i in range(IAKmax):
        gdf.loc[gdf['LogDA'] >= quantiles[i], river_class_col] = i + 1
    # Set 'IAK' to 0 for the entries with NaN in 'LogDA' (for non-positive drainage areas)
    gdf.loc[np.isnan(gdf['LogDA']), river_class_col] = 0
    # Drop the extra column for calculation
    gdf = gdf.drop(columns=['LogDA'])

## Step-9.3: R# Calculate Channel Density (Chnl) based on a given stream order values 
def compute_channel_density(gdf, river_class_col='IAK5', ChannelDensity='Chnl'):
    gdf[ChannelDensity] = gdf[river_class_col]
    # Max value of the channel density, replace 0 with negative infinity to find the max
    max_value = gdf[ChannelDensity].replace(0, float('-inf')).max()
    # Calculate the inverse channel density
    gdf[ChannelDensity] = gdf[ChannelDensity].map(lambda x: max_value + 1 - x if x != 0 else 0)
    return gdf

# Example usage: Calculate the Strahler stream order
# gdf = calculate_strahler_order(gdf, rank_col='Rank', next_node_col='Next', river_class_col='IAK', da_col='DA1')
# Example usage: Classify using different methods
# gdf = classify_strahler_orders_jenks(gdf, rank_col='Rank', river_class_col='IAK', reclass_col='IAK5', IAKmax=5)
# gdf = classify_strahler_orders_equal(gdf, rank_col='Rank', river_class_col='IAK', reclass_col='IAK5', IAKmax=5)
# gdf = classify_strahler_orders_quantile(gdf, rank_col='Rank', river_class_col='IAK', reclass_col='IAK5', IAKmax=5)
## Example usage: river_class_using_da
# gdf = river_class_using_da(gdf, DrainageArea='DA1', river_class_col='IAK', IAKmax=5)
## Example usage: compute_channel_density
# gdf = compute_channel_density(gdf, river_class_col='IAK5', ChannelDensity='Chnl')


## Working function ## Update the 30 meter LandSat Land cover map for Glacier using RGI2000_v7p0 map
def update_and_reclassify_raster(
    input_raster_path: str,
    input_shapefile_path: str,
    output_raster_path: str,
    reclass_map: dict = None,  # default None means no reclassification
    new_value: int = 19,
    threshold: float = 0.5,
    replace_value: int = 16,
    target_value: int = 19,
    block_size: int = 1024,
    upscale_factor: int = 4
):
    """
    Update raster pixels where at least `threshold` fraction of the pixel is covered by input polygons,
    then optionally reclassify the entire raster using `reclass_map`.

    Parameters:
        input_raster_path (str): Path to input raster (GeoTIFF).
        input_shapefile_path (str): Path to input polygon shapefile.
        output_raster_path (str): Path to write modified raster.
        reclass_map (dict or None): Dictionary mapping old raster values to new ones, or None to skip.
        new_value (int): Value to assign to updated pixels.
        threshold (float): Fractional coverage (0.0–1.0) required to update pixel.
        replace_value (int): Value to replace before updating.
        target_value (int): Value indicating glacier in original raster (used for replacement).
        block_size (int): Size of processing window.
        upscale_factor (int): Resolution multiplier for fractional coverage.
    """
    print("Loading shapefile...")
    gdf = gpd.read_file(input_shapefile_path)

    with rasterio.open(input_raster_path) as src:
        gdf = gdf.to_crs(src.crs)
        gdf['geometry'] = gdf['geometry'].buffer(0)
        gdf = gdf[gdf.is_valid & (~gdf.is_empty)]

        raster_meta = src.meta.copy()
        input_compression = src.profile.get('compress')
        if input_compression:
            raster_meta['compress'] = input_compression

        print(f"Processing raster in blocks (block size: {block_size}, upscale: {upscale_factor})...")
        with rasterio.open(output_raster_path, 'w', **raster_meta) as dst:
            for row_off in range(0, src.height, block_size):
                for col_off in range(0, src.width, block_size):
                    win_height = min(block_size, src.height - row_off)
                    win_width = min(block_size, src.width - col_off)
                    window = Window(col_off, row_off, win_width, win_height)

                    data = src.read(1, window=window)

                    window_transform = src.window_transform(window)
                    x_min, y_max = window_transform * (0, 0)
                    x_max, y_min = window_transform * (win_width, win_height)

                    bbox = gpd.GeoSeries([box(x_min, y_min, x_max, y_max)], crs=src.crs)
                    clipped_polys = gpd.clip(gdf, bbox)

                    if clipped_polys.empty:
                        data[data == target_value] = replace_value
                    else:
                        high_res_height = win_height * upscale_factor
                        high_res_width = win_width * upscale_factor
                        high_res_transform = rasterio.Affine(
                            window_transform.a / upscale_factor,
                            window_transform.b,
                            window_transform.c,
                            window_transform.d,
                            window_transform.e / upscale_factor,
                            window_transform.f
                        )

                        high_res_mask = rasterize(
                            [(geom, 1) for geom in clipped_polys.geometry if geom is not None],
                            out_shape=(high_res_height, high_res_width),
                            transform=high_res_transform,
                            all_touched=False,
                            fill=0,
                            dtype=np.uint8
                        )

                        reshaped = high_res_mask.reshape(
                            win_height, upscale_factor,
                            win_width, upscale_factor
                        )
                        fractional_coverage = reshaped.mean(axis=(1, 3))

                        data[data == target_value] = replace_value
                        data[fractional_coverage >= threshold] = new_value

                    if reclass_map is not None:
                        vectorized_reclass = np.vectorize(lambda x: reclass_map.get(x, x))
                        data = vectorized_reclass(data).astype(data.dtype)

                    dst.write(data, 1, window=window)

    print(f"Raster update complete.\nSaved to: {output_raster_path}")

# Classification using keman clustering of geospatial data
def classify_terrain_kmeans(
    raster_path,
    output_path,
    raster_type='aspect',  # 'aspect', 'slope', or 'elevation'
    k_range=range(2, 9),
    max_samples=50000,
    use_silhouette=False,
    show_plot=False
):
    """
    Fast classification of a single terrain raster (aspect, slope, or elevation) using K-Means clustering.
    Prints mean values, direction labels (for aspect), and pixel counts for each cluster.
    """
    # Validate raster_type
    valid_types = ['aspect', 'slope', 'elevation']
    if raster_type not in valid_types:
        raise ValueError(f"raster_type must be one of {valid_types}")

    # Load raster
    with rasterio.open(raster_path) as src:
        data = src.read(1)
        profile = src.profile
        nodata = src.nodatavals[0] if src.nodatavals else -9999  # Default to -9999 if nodata not specified

    # Filter valid values
    if raster_type == 'aspect':
        valid_mask = (data >= 0) & (data <= 360)
    elif raster_type == 'slope':
        valid_mask = (data >= 0)
    else:  # elevation
        valid_mask = (data != nodata) & (~np.isnan(data)) & (data != -9999)

    data_valid = data[valid_mask]

    if data_valid.size == 0:
        raise ValueError(f"No valid {raster_type} data found.")

    # Prepare data for clustering
    if raster_type == 'aspect':
        # Convert aspect to radians and unit circle
        data_rad = np.deg2rad(data_valid)
        X_all = np.stack([np.cos(data_rad), np.sin(data_rad)], axis=1)
    else:
        # Normalize slope or elevation
        X_all = (data_valid - np.min(data_valid)) / (np.max(data_valid) - np.min(data_valid))
        X_all = X_all.reshape(-1, 1)

    # Subsample for K selection
    if data_valid.size > max_samples:
        idx = np.random.choice(data_valid.size, max_samples, replace=False)
        X_sample = X_all[idx]
    else:
        X_sample = X_all

    # Determine optimal K
    best_k = None
    scores = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init='auto')
        labels = km.fit_predict(X_sample)
        score = silhouette_score(X_sample, labels) if use_silhouette else km.inertia_
        scores.append(score)

    if not use_silhouette:
        best_k = k_range[np.argmin(np.gradient(scores))]
    else:
        best_k = k_range[np.argmax(scores)]

    if show_plot:
        plt.figure()
        plt.plot(list(k_range), scores, marker='o')
        plt.title("K Selection: " + ("Silhouette Score" if use_silhouette else "Inertia (Elbow Method)"))
        plt.xlabel("Number of Clusters (K)")
        plt.ylabel("Score")
        plt.grid(True)
        plt.show()

    # Final clustering on all data
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init='auto')
    final_labels = kmeans.fit_predict(X_all)

    # Rebuild raster
    clustered_raster = np.full(data.shape, -1, dtype=np.int32)
    clustered_raster[valid_mask] = final_labels

    # Save output
    profile.update(dtype='int32', compress='lzw')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(clustered_raster, 1)

    print(f"[DONE] Saved clustered raster to: {output_path}")

    # Calculate and print cluster statistics
    print(f"\n{raster_type.capitalize()} Cluster Statistics:")
    for cluster_id in range(best_k):
        cluster_mask = final_labels == cluster_id
        cluster_pixels = np.sum(cluster_mask)
        cluster_data = data_valid[cluster_mask]

        # Calculate mean
        mean_value = np.mean(cluster_data) if cluster_pixels > 0 else 0

        print(f"Cluster {cluster_id}:")
        print(f"  Pixel Count: {cluster_pixels}")
        if raster_type == 'aspect':
            cluster_cos = X_all[cluster_mask][:, 0]
            cluster_sin = X_all[cluster_mask][:, 1]
            mean_cos = np.mean(cluster_cos) if cluster_pixels > 0 else 0
            mean_sin = np.mean(cluster_sin) if cluster_pixels > 0 else 0
            mean_angle_rad = np.arctan2(mean_sin, mean_cos)
            mean_angle_deg = (np.rad2deg(mean_angle_rad)) % 360
            direction = angle_to_cardinal(mean_angle_deg)
            print(f"  Mean Aspect: {mean_angle_deg:.2f}° ({direction})")
        else:
            unit = '°' if raster_type == 'slope' else 'm'
            print(f"  Mean {raster_type.capitalize()}: {mean_value:.2f} {unit}")

    return best_k, output_path


def angle_to_cardinal(angle_deg):
    """Convert azimuth angle in degrees to cardinal direction."""
    directions = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
    idx = int((angle_deg + 22.5) % 360 // 45)
    return directions[idx]



# Reclassify any given input raster based on a given rules for reclassification
def reclassify_raster(input_path: str, output_path: str, 
                      reclass_rules: List[Tuple[Union[Tuple, str, float], float]] = None, 
                      one_to_one_rules: Dict[Union[float, int], Union[float, int]] = None) -> None:
    """
    Reclassify a raster based on classification rules and/or one-to-one mappings.
    Output is always uint8 with 255 as nodata. Reclassified values are capped at 254.
    """
    if not (reclass_rules or one_to_one_rules):
        raise ValueError("At least one of reclass_rules or one_to_one_rules must be provided")

    with rasterio.open(input_path) as src:
        profile = src.profile
        data = src.read(1)
        input_nodata = src.nodatavals[0] if src.nodatavals else None

        # Create output array initialized with 255 (nodata)
        output_data = np.full(data.shape, 255, dtype=np.uint8)

        # Create valid data mask (exclude nodata if present)
        valid_mask = np.ones_like(data, dtype=bool)
        if input_nodata is not None:
            valid_mask = data != input_nodata

        # Apply one-to-one mappings
        if one_to_one_rules:
            for input_val, output_val in one_to_one_rules.items():
                mask = (data == input_val) & valid_mask
                output_val_uint8 = int(np.clip(round(output_val), 0, 254))
                output_data[mask] = output_val_uint8

        # Apply reclassification rules
        if reclass_rules:
            for rule, output_val in reclass_rules:
                if isinstance(rule, tuple):
                    min_val, max_val, *inclusivity = rule
                    inclusivity = inclusivity[0] if inclusivity else 'both'

                    if inclusivity == 'both':
                        mask = (data >= min_val) & (data <= max_val)
                    elif inclusivity == 'none':
                        mask = (data > min_val) & (data < max_val)
                    elif inclusivity == 'left':
                        mask = (data >= min_val) & (data < max_val)
                    elif inclusivity == 'right':
                        mask = (data > min_val) & (data <= max_val)
                    else:
                        raise ValueError(f"Invalid inclusivity specifier: '{inclusivity}'")

                elif isinstance(rule, str):
                    rule = rule.strip()
                    try:
                        if rule.startswith('<='):
                            mask = data <= float(rule[2:])
                        elif rule.startswith('>='):
                            mask = data >= float(rule[2:])
                        elif rule.startswith('<'):
                            mask = data < float(rule[1:])
                        elif rule.startswith('>'):
                            mask = data > float(rule[1:])
                        else:
                            mask = data == float(rule)
                    except ValueError:
                        raise ValueError(f"Invalid rule format: '{rule}'")

                else:
                    # Exact match
                    mask = data == rule

                mask &= valid_mask
                output_val_uint8 = int(np.clip(round(output_val), 0, 254))
                output_data[mask] = output_val_uint8

        # Finalize profile
        profile.update(dtype=rasterio.uint8, nodata=255)

        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(output_data, 1)



# Combine two or more raster using a given rule for combination
def get_pixel_size_in_meters(transform, width, height, src_crs, target_crs="EPSG:3857"):
    transformer = Transformer.from_crs(src_crs, target_crs, always_xy=True)
    left, bottom, right, top = array_bounds(height, width, transform)
    x1, y1 = transformer.transform(left, top)
    x2, y2 = transformer.transform(right, bottom)
    pixel_width_m = abs(x2 - x1) / width
    pixel_height_m = abs(y2 - y1) / height
    return (pixel_width_m, pixel_height_m)

def combine_rasters(
    raster_paths,
    output_path,
    combination_rules,
    default_value=0,
    nodata_output_value=255,
    rule_priority=None,
    target_crs=None
):
    assert len(raster_paths) in (2, 3), "Function only supports 2 or 3 rasters."

    pixel_sizes = []
    shapes = []
    crs_list = []
    transforms = []
    profiles = []

    for path in raster_paths:
        with rasterio.open(path) as src:
            shapes.append((src.height, src.width))
            crs_list.append(src.crs)
            transforms.append(src.transform)
            profiles.append(src.profile.copy())

            pixel_size_m = get_pixel_size_in_meters(
                src.transform, src.width, src.height, src.crs
            )
            pixel_sizes.append(pixel_size_m)

    pixel_sizes_scalar = [max(ps) for ps in pixel_sizes]
    finest_idx = int(np.argmin(pixel_sizes_scalar))

    target_crs = target_crs if target_crs else crs_list[finest_idx]

    with rasterio.open(raster_paths[finest_idx]) as ref_src:
        target_shape = (ref_src.height, ref_src.width)
        target_transform = ref_src.transform

    arrays = []
    nodata_masks = []

    for path in raster_paths:
        with rasterio.open(path) as src:
            masked_data = src.read(1, masked=True)
            src_nodata = src.nodata if src.nodata is not None else nodata_output_value

            dst_data = np.full(target_shape, nodata_output_value, dtype=np.uint8)

            reproject(
                source=masked_data.filled(src_nodata).astype(np.uint8),
                destination=dst_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=target_transform,
                dst_crs=target_crs,
                resampling=Resampling.nearest,
                src_nodata=src_nodata,
                dst_nodata=nodata_output_value
            )

            nodata_mask = (dst_data == nodata_output_value)
            arrays.append(dst_data)
            nodata_masks.append(nodata_mask)

    stacked = np.stack(arrays, axis=0)
    nodata_combined = np.any(np.stack(nodata_masks, axis=0), axis=0)

    out_array = np.full(stacked.shape[1:], default_value, dtype=np.uint8)
    out_array[nodata_combined] = nodata_output_value

    rules_to_apply = rule_priority if rule_priority else combination_rules.keys()

    for combo in rules_to_apply:
        if len(combo) != stacked.shape[0]:
            raise ValueError(f"Rule {combo} length does not match number of rasters.")

        mask = np.ones_like(out_array, dtype=bool)

        for i, val in enumerate(combo):
            if val == "ANY":
                mask &= (stacked[i] != nodata_output_value)
            elif isinstance(val, float) and np.isnan(val):
                mask &= (stacked[i] == nodata_output_value)
            else:
                mask &= (stacked[i] == val)

        result_value = combination_rules[combo]
        out_array[mask] = int(np.clip(round(result_value), 0, 254))  # Cap to 254

    output_profile = profiles[finest_idx]
    output_profile.update(
        dtype=rasterio.uint8,
        count=1,
        nodata=nodata_output_value,
        crs=target_crs,
        transform=target_transform,
        width=target_shape[1],
        height=target_shape[0]
    )

    with rasterio.open(output_path, 'w', **output_profile) as dst:
        dst.write(out_array, 1)


# Function to reproject elevation and calculate the slope-aspect and reproject to elevation native projection
def compress_raster(input_path, output_path, creation_options=None):
    """
    Compress a raster file with given creation options using gdal.Translate.
    """
    if creation_options is None:
        creation_options = ['COMPRESS=DEFLATE', 'BIGTIFF=YES']

    gdal.Translate(
        output_path,
        input_path,
        creationOptions=creation_options
    ).FlushCache()

def is_geographic(crs):
    """
    Check if a CRS is geographic (lat/lon).
    Accepts CRS as EPSG string or WKT or similar.
    """
    srs = osr.SpatialReference()
    srs.SetFromUserInput(crs)
    return srs.IsGeographic() == 1

def process_dem_all_products(input_path,
                             output_elevation_path,
                             output_slope_path,
                             output_aspect_path,
                             src_crs='EPSG:4326',
                             mid_crs='ESRI:102009',
                             creation_options=None):
    """
    Processes DEM to create elevation, slope, and aspect products,
    reprojected back to src_crs if input DEM is geographic, with
    separate compression step using gdal.Translate.
    """

    if creation_options is None:
        creation_options = ['COMPRESS=DEFLATE', 'BIGTIFF=YES']

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_proj_dem = os.path.join(temp_dir, 'temp_proj_dem.tif')
        temp_slope = os.path.join(temp_dir, 'temp_slope.tif')
        temp_aspect = os.path.join(temp_dir, 'temp_aspect.tif')
        temp_proj_dem_compressed = os.path.join(temp_dir, 'temp_proj_dem_compressed.tif')

        # Step 1: Only reproject if input DEM is geographic
        if is_geographic(src_crs):
            warp_to_mid_options = gdal.WarpOptions(
                format='GTiff',
                srcSRS=src_crs,
                dstSRS=mid_crs
            )
            gdal.Warp(temp_proj_dem, input_path, options=warp_to_mid_options).FlushCache()
        else:
            # If input DEM is already projected, just copy it
            gdal.Translate(temp_proj_dem, input_path).FlushCache()

        # Step 1b: Compress the projected DEM (separate step using gdal.Translate)
        compress_raster(temp_proj_dem, temp_proj_dem_compressed, creation_options=creation_options)

        # Step 2: Compute slope and aspect on compressed projected DEM
        for calc_type, temp_path in [('slope', temp_slope), ('aspect', temp_aspect)]:
            gdaldem_cmd = [
                'gdaldem',
                calc_type,
                temp_proj_dem_compressed,
                temp_path,
                '-alg', 'Horn',
                '-compute_edges'
            ]
            subprocess.run(gdaldem_cmd, check=True)

        # Step 3: Reproject slope and aspect back to src_crs
        warp_back_options = gdal.WarpOptions(
            format='GTiff',
            srcSRS=mid_crs,
            dstSRS=src_crs
        )
        gdal.Warp(output_slope_path, temp_slope, options=warp_back_options).FlushCache()
        compress_raster(output_slope_path, output_slope_path, creation_options=creation_options)

        gdal.Warp(output_aspect_path, temp_aspect, options=warp_back_options).FlushCache()
        compress_raster(output_aspect_path, output_aspect_path, creation_options=creation_options)

        # Step 4: Reproject elevation back to src_crs only if it was reprojected initially
        if is_geographic(src_crs):
            gdal.Warp(output_elevation_path, temp_proj_dem_compressed, options=warp_back_options).FlushCache()
            compress_raster(output_elevation_path, output_elevation_path, creation_options=creation_options)

# Example usage:
#process_dem_all_products(
#    input_path=geo_elev,
#    output_elevation_path=lcc_elev,
#    output_slope_path=slope_out,
#    output_aspect_path=aspect_out,
#    src_crs='EPSG:4326',
#    mid_crs='ESRI:102009',
#    creation_options=None
#)


# Function for SVF calculation based on Dozier & Frew 1990
# ------------------------------------------------------------
# Horizon angle (unchanged)
# ------------------------------------------------------------
@njit(parallel=True, fastmath=True)
def horizon_angle(dem, mask, dx, dy, azimuth, max_dist):

    nrows, ncols = dem.shape
    out = np.empty((nrows, ncols), dtype=np.float32)

    sx = math.sin(azimuth)
    sy = -math.cos(azimuth)

    step = 0.5
    max_steps = int(max_dist / (min(dx, dy) * step))

    for r in prange(nrows):
        for c in range(ncols):

            if not mask[r, c]:
                out[r, c] = np.nan
                continue

            z0 = dem[r, c]
            best = -1e30

            for s in range(1, max_steps + 1):

                rr = r + sy * s * step
                cc = c + sx * s * step

                if rr < 0 or rr >= nrows - 1 or cc < 0 or cc >= ncols - 1:
                    break

                r0 = int(rr)
                c0 = int(cc)

                if not mask[r0, c0]:
                    continue

                z = dem[r0, c0]

                dz = z - z0
                dist = math.sqrt(((rr - r) * dy) ** 2 +
                                  ((cc - c) * dx) ** 2)

                alpha = math.atan2(dz, dist)

                if alpha > best:
                    best = alpha

            out[r, c] = best

    return out


# ------------------------------------------------------------
# SINGLE FUNCTION: SVF pipeline (input → output)
# ------------------------------------------------------------
def compute_svf(
    dem_path,
    out_path=None,
    n_angles=32,
    max_dist=1000,
    nodata_out=-9999
):
    """
    Compute SVF (Dozier & Frew 1990) from a DEM.

    Parameters
    ----------
    dem_path : str
        Input DEM raster path
    out_path : str or None
        If provided, saves SVF raster
    n_angles : int
        Number of azimuth directions
    max_dist : float
        Maximum ray-marching distance
    nodata_out : float
        Output nodata value

    Returns
    -------
    svf : np.ndarray
        Sky View Factor raster
    """

    with rasterio.open(dem_path) as src:

        dem = src.read(1).astype(np.float32)

        if src.nodata is not None:
            dem = np.where(dem == src.nodata, np.nan, dem)

        dx = abs(src.transform.a)
        dy = abs(src.transform.e)

        mask = ~np.isnan(dem)

        svf = np.zeros_like(dem, dtype=np.float32)

        angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)

        for az in angles:
            alpha = horizon_angle(dem, mask, dx, dy, az, max_dist)
            svf += np.cos(alpha) ** 2

        svf /= n_angles
        svf[~mask] = np.nan

        # optional write
        if out_path is not None:
            profile = src.profile.copy()
            profile.update(dtype="float32", nodata=nodata_out, compress="lzw")

            out = np.where(np.isnan(svf), nodata_out, svf)

            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(out, 1)

    return svf

# Example useage
#svf = compute_svf(
#    dem_path=elev_lcc_path,
#    out_path=sfv_lcc_path,
#    n_angles=32,
#    max_dist=1000
#)



# For small area: Curvature calculation for windspeed correction
    # -------------------------------------------------------------------------------------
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
    # -------------------------------------------------------------------------------------
# ==========================================================
# Estimate MicroMet curvature length scale η
# ==========================================================
def estimate_curve_len_scale(
    topo,
    dx,
    nodata=None,
    smooth_sigma=2.0,
    sample_step=10,
    max_points=2000,
    max_eta=1000.0
):
    """
    Estimate MicroMet curve_len_scale (η) from ridge-valley spacing.

    Notes
    -----
    This is NOT part of the original SnowModel/MicroMet code.
    It is an automatic estimation based on DEM morphology.

    Returns
    -------
    eta : float
        Recommended curvature length scale (m).
    """

    z = topo.copy()

    # ------------------------------------------
    # Handle nodata
    # ------------------------------------------
    if nodata is not None:

        if np.isnan(nodata):
            mask = np.isnan(z)
        else:
            mask = (z == nodata)

        if np.any(mask):

            valid = ~mask

            if np.any(valid):
                mean_z = np.mean(z[valid])
            else:
                return 200.0

            z[mask] = mean_z

    # ------------------------------------------
    # Smooth DEM
    # ------------------------------------------
    z_smooth = gaussian_filter(z, sigma=smooth_sigma)

    # ------------------------------------------
    # Curvature proxy
    # ------------------------------------------
    curv = laplace(z_smooth)

    ridge_thresh = np.percentile(curv, 90)
    valley_thresh = np.percentile(curv, 10)

    ridges = np.argwhere(curv > ridge_thresh)
    valleys = np.argwhere(curv < valley_thresh)

    if len(ridges) == 0 or len(valleys) == 0:
        return 200.0

    # ------------------------------------------
    # Downsample
    # ------------------------------------------
    ridges = ridges[::sample_step]
    valleys = valleys[::sample_step]

    if len(ridges) > max_points:
        ridges = ridges[:max_points]

    if len(valleys) > max_points:
        valleys = valleys[:max_points]

    # ------------------------------------------
    # Physical coordinates
    # ------------------------------------------
    ridge_xy = ridges[:, [1, 0]] * dx
    valley_xy = valleys[:, [1, 0]] * dx

    # ------------------------------------------
    # Nearest ridge-valley spacing
    # ------------------------------------------
    dists = cdist(ridge_xy, valley_xy)

    nearest = np.min(dists, axis=1)

    eta = float(np.median(nearest))

    # ------------------------------------------
    # Safety limits
    # ------------------------------------------
    eta = max(2.0 * dx, eta)

    if max_eta is not None:
        eta = min(max_eta, eta)

    return eta


# ==========================================================
# Exact MicroMet curvature stencil
# ==========================================================
@njit(cache=True)
def compute_curvature_micromet(
    topo,
    inc,
    deltaxy
):

    nrows, ncols = topo.shape

    curvature = np.empty(
        (nrows, ncols),
        dtype=np.float64
    )

    axial_scale = 1.0 / (
        16.0 * inc * deltaxy
    )

    diag_scale = 1.0 / (
        math.sqrt(2.0) *
        16.0 *
        inc *
        deltaxy
    )

    for i in range(nrows):

        for j in range(ncols):

            im = max(0, i - inc)
            ip = min(nrows - 1, i + inc)

            jm = max(0, j - inc)
            jp = min(ncols - 1, j + inc)

            zc = topo[i, j]

            n = topo[im, j]
            s = topo[ip, j]

            w = topo[i, jm]
            e = topo[i, jp]

            nw = topo[im, jm]
            ne = topo[im, jp]

            sw = topo[ip, jm]
            se = topo[ip, jp]

            axial = (
                4.0 * zc
                - n
                - s
                - w
                - e
            ) * axial_scale

            diag = (
                4.0 * zc
                - nw
                - ne
                - sw
                - se
            ) * diag_scale

            curvature[i, j] = axial + diag

    return curvature


# ==========================================================
# Main driver
# ==========================================================
def calculate_micromet_curvature(
    raster_path,
    output_path,
    curve_len_scale=None,
    normalization="none",
    max_eta=1000.0
):
    """
    Calculate MicroMet / SnowModel terrain curvature.

    Parameters
    ----------
    raster_path : str

    output_path : str

    curve_len_scale : float or None
        Curvature length scale η (m).

        If None, η is estimated from ridge-valley spacing.

    normalization : str

        "none"
            Raw curvature

        "Liston2006"
            Source-code normalization

        "range"
            Maps Cmin→-0.5 and Cmax→+0.5

    max_eta : float
        Upper bound for automatically estimated η.

    Returns
    -------
    curvature : ndarray

    inc : int

    curve_len_scale : float
    """

    normalization = normalization.lower()

    with rasterio.open(raster_path) as src:

        topo = src.read(1).astype(np.float64)

        profile = src.profile.copy()

        transform = src.transform

        nodata = src.nodata

        dx = abs(transform.a)
        dy = abs(transform.e)

    # ------------------------------------------
    # Grid spacing
    # ------------------------------------------
    deltaxy = 0.5 * (dx + dy)

    # ------------------------------------------
    # Determine η
    # ------------------------------------------
    if curve_len_scale is None:

        curve_len_scale = estimate_curve_len_scale(
            topo,
            dx,
            nodata=nodata,
            max_eta=max_eta
        )

        print(
            f"Estimated curve_len_scale (η) = "
            f"{curve_len_scale:.2f} m"
        )

    else:

        print(
            f"Using curve_len_scale (η) = "
            f"{curve_len_scale:.2f} m"
        )

    # ------------------------------------------
    # Fortran NINT equivalent
    # ------------------------------------------
    inc = max(
        1,
        int(
            np.floor(
                curve_len_scale / deltaxy + 0.5
            )
        )
    )

    print(f"MicroMet inc = {inc}")
    print(
        f"Effective stencil distance = "
        f"{inc * deltaxy:.2f} m"
    )

    # ------------------------------------------
    # Handle nodata
    # ------------------------------------------
    if nodata is not None:

        if np.isnan(nodata):
            mask = np.isnan(topo)
        else:
            mask = topo == nodata

        topo_work = topo.copy()

        if np.any(mask):

            valid = ~mask

            mean_z = np.mean(
                topo_work[valid]
            )

            topo_work[mask] = mean_z

    else:

        mask = None
        topo_work = topo

    # ------------------------------------------
    # Curvature
    # ------------------------------------------
    curvature = compute_curvature_micromet(
        topo_work,
        inc,
        deltaxy
    )

    # ------------------------------------------
    # Restore nodata
    # ------------------------------------------
    if mask is not None:
        curvature[mask] = np.nan

    # ------------------------------------------
    # Normalization
    # ------------------------------------------
    valid = np.isfinite(curvature)

    if np.any(valid):

        if normalization == "none":

            pass

        elif normalization == "Liston2006":

            curve_max = max(
                0.001,
                np.max(
                    np.abs(curvature[valid])
                )
            )

            curvature[valid] /= (
                2.0 * curve_max
            )

        elif normalization == "range":

            cmin = np.min(
                curvature[valid]
            )

            cmax = np.max(
                curvature[valid]
            )

            if cmax > cmin:

                curvature[valid] = (
                    curvature[valid]
                    - 0.5 * (cmax + cmin)
                ) / (cmax - cmin)

            else:

                curvature[valid] = 0.0

        else:

            raise ValueError(
                "normalization must be one of "
                "['none', 'Liston2006', 'range']"
            )

    # ------------------------------------------
    # Output raster
    # ------------------------------------------
    profile.update(
        dtype=rasterio.float32,
        count=1,
        compress="lzw"
    )

    out_arr = curvature.astype(
        np.float32
    )

    if nodata is not None:

        profile["nodata"] = nodata

        out_arr[
            np.isnan(out_arr)
        ] = nodata

    with rasterio.open(
        output_path,
        "w",
        **profile
    ) as dst:

        dst.write(out_arr, 1)

    return (
        curvature,
        inc,
        curve_len_scale
    )

# Example usage
#curvature, inc, eta = calculate_micromet_curvature(
#    elev_lcc_path,
#    curvature_path,
#    curve_len_scale=None,      # auto-estimate η
#    normalization="snowmodel"
#)
#print("η =", eta)
#print("inc =", inc)


# Polish small GRUs fractions for computation efficiency 
def aggregate_grus_fraction(input_grus, nonveg_grus, glacier_grus, key_id, startcolname, 
                           minimum_gl_fraction, minimum_nonveg_fraction, minimum_veg_fraction):
    """
    Normalize and adjust GRU fractions based on category thresholds for computational efficiency.

    Parameters:
    - input_grus (pd.DataFrame): DataFrame with GRU fraction columns.
    - nonveg_grus (list): List of non-vegetated GRU column names.
    - glacier_grus (list): List of glacier GRU column names.
    - key_id (str): Column name for sorting.
    - startcolname (str): Prefix for GRU columns.
    - minimum_gl_fraction (float): Minimum fraction threshold for glacier GRUs.
    - minimum_nonveg_fraction (float): Minimum fraction threshold for nonveg GRUs.
    - minimum_veg_fraction (float): Minimum fraction threshold for veg GRUs.

    Returns:
    - pd.DataFrame: Adjusted DataFrame with normalized GRU fractions.
    """
    # Validate inputs
    if not isinstance(input_grus, pd.DataFrame):
        raise ValueError("input_grus must be a pandas DataFrame")
    if key_id not in input_grus.columns:
        raise ValueError(f"key_id '{key_id}' not found in input_grus columns")
    if not all(isinstance(x, (int, float)) and x >= 0 for x in 
               [minimum_gl_fraction, minimum_nonveg_fraction, minimum_veg_fraction]):
        raise ValueError("Minimum fractions must be non-negative numbers")

    # Create a copy to avoid modifying the input
    input_grus = input_grus.copy()

    # Sort by key_id
    input_grus = input_grus.sort_values(by=key_id).reset_index(drop=True)

    # Identify all GRU columns
    all_grus = [col for col in input_grus.columns if col.startswith(startcolname)]
    if not all_grus:
        raise ValueError(f"No columns found starting with '{startcolname}'")

    # Ensure mutually exclusive categories
    glacier_grus = [col for col in all_grus if col in (glacier_grus or [])]
    nonveg_grus = [col for col in all_grus if col in (nonveg_grus or []) and col not in glacier_grus]
    veg_grus = [col for col in all_grus if col not in (glacier_grus + nonveg_grus)]

    # Validate category columns
    invalid_cols = set(glacier_grus + nonveg_grus) - set(all_grus)
    if invalid_cols:
        raise ValueError(f"Invalid GRU columns: {invalid_cols}")

    # Normalize fractions (row sums = 1)
    row_sums = input_grus[all_grus].sum(axis=1).replace(0, 1)
    input_grus[all_grus] = input_grus[all_grus].div(row_sums, axis=0)

    # Calculate original category sums
    for grus, label in zip([glacier_grus, nonveg_grus, veg_grus], ['gl', 'nonveg', 'veg']):
        if grus:
            input_grus[f'{label}_grus_sum'] = input_grus[grus].sum(axis=1)
        else:
            input_grus[f'{label}_grus_sum'] = 0.0

    # Apply minimum fraction thresholds
    for col in all_grus:
        threshold = (minimum_gl_fraction if col in glacier_grus else 
                     minimum_nonveg_fraction if col in nonveg_grus else 
                     minimum_veg_fraction)
        input_grus[col] = input_grus[col].where(input_grus[col] >= threshold, 0)

    # Calculate new category sums after thresholding
    for grus, label in zip([glacier_grus, nonveg_grus, veg_grus], ['gl', 'nonveg', 'veg']):
        if grus:
            input_grus[f'{label}_grus_sum_new'] = input_grus[grus].sum(axis=1)
        else:
            input_grus[f'{label}_grus_sum_new'] = 0.0

    input_grus['all_grus_sum_new'] = input_grus[all_grus].sum(axis=1)

    # Renormalize fractions to preserve original category sums
    for grus, label in zip([glacier_grus, nonveg_grus, veg_grus], ['gl', 'nonveg', 'veg']):
        if grus:
            # Compute scaling factor: original_sum / new_sum
            scale = input_grus[f'{label}_grus_sum'] / input_grus[f'{label}_grus_sum_new']
            scale = scale.replace([np.inf, -np.inf], 0).fillna(1)
            # Apply scaling to individual GRUs
            input_grus[grus] = input_grus[grus].mul(scale, axis=0)

    # Final normalization to ensure row sums = 1
    row_sums_new = input_grus[all_grus].sum(axis=1).replace(0, 1)
    input_grus[all_grus] = input_grus[all_grus].div(row_sums_new, axis=0)

    # Drop intermediate columns
    cols_to_drop = [f'{label}_grus_sum' for label in ['gl', 'nonveg', 'veg']] + \
                   [f'{label}_grus_sum_new' for label in ['gl', 'nonveg', 'veg']] + \
                   ['all_grus_sum_new']
    input_grus.drop(columns=[col for col in cols_to_drop if col in input_grus.columns], 
                    inplace=True)

    return input_grus

## # Example use
# glacier_grus = ['frac_19']                                   # List of GRUs (Glacierd)
# nonveg_grus = ['frac_16', 'frac_17', 'frac_18', 'frac_19']   # List of GRUs (Glacier, Water, Urban, Barrenland)
# minimum_gl_fraction=0.01
# minimum_veg_fraction=0.05 
# minimum_nonveg_fraction=0.01
# startcolname = 'frac_'
# key_id = 'ID_s'
# input_grus = aggregate_grus_fraction(input_grus, nonveg_grus, glacier_grus, key_id, startcolname, minimum_gl_fraction, minimum_nonveg_fraction, minimum_veg_fraction)



# Function to calculate the number of positive fraction GRUs to evaluate the level of polishing 
def count_positive_fractions(df, prefix='frac_'):
    # Identify columns starting with the prefix
    frac_cols = [col for col in df.columns if col.startswith(prefix)]
    if not frac_cols:
        raise ValueError(f"No columns found starting with '{prefix}'")
    # Count values > 0 for each matching column
    counts = df[frac_cols].gt(0).sum()
    # Add total count of all positive values in these columns
    total_count = df[frac_cols].gt(0).sum().sum()
    counts['total'] = total_count
    return counts
# Example use:
# Count positive values in 'frac_' columns
# result = count_positive_fractions(df)
# print("Count of values > 0 in each 'frac_' column:")
# print(result)


# Crop any given raster of projection by shapefile
def crop_raster(inraster, invector, outraster, compression='LZW'):
    '''inraster: input, raster, raster to be cropped.
       invector: input, vector, provide crop extent.
      outraster: output, raster, output raster after crop.'''

    # Validate compression option
    valid_compressions = ['LZW', 'DEFLATE', 'NONE']
    if compression.upper() not in valid_compressions:
        raise ValueError(f"Compression must be one of {valid_compressions}")

    # open crop extent
    in_gdf = gpd.read_file(invector) 
    shapes = in_gdf['geometry']    

    # crop raster with the invector extent
    with rasterio.open(inraster) as src:
        src_crs = src.crs
        dtype = src.dtypes[0]              # Preserve input raster datatype

        if src_crs == in_gdf.crs:          # check projection consistency
            shapes = in_gdf['geometry']
        else:
            in_gdf = in_gdf.to_crs(src_crs)
            shapes = in_gdf['geometry']
            print('Input raster and vector have different projections; vector reprojected.')

        # Get crop window and transform
        out_arr, out_transform = rasterio.mask.mask(src, shapes, crop=True)
        out_meta = src.meta.copy()

    # update the new cropped meta info
    out_meta.update({"driver":    "GTiff",
                     "height":    out_arr.shape[1],
                     "width":     out_arr.shape[2],
                     "dtype":     dtype,
                     "compress":  compression.upper(),
                     "transform": out_transform})

    # write cropped raster data
    with rasterio.open(outraster, 'w', **out_meta) as outf:
        out_arr_ma = np.ma.masked_array(out_arr)
        outf.write(out_arr_ma)            
    return

## Function to rearrage and join the aggregated parameters from zonal statistics into the mother shapefile
def pivot_attribute_dataframe(df_main, df_data, id_col='ID', gru_col='GRUs', value_col='Slope', prefix='Slope_'):
    """
    Merge a GeoDataFrame with an attribute DataFrame and pivot values into separate columns.

    Parameters:
    - df_main (GeoDataFrame): Main GeoDataFrame with 'ID' and geometry.
    - df_data (DataFrame): DataFrame with 'ID', 'GRUs', and attribute column to pivot.
    - id_col (str): Column name for the ID field.
    - gru_col (str): Column name for the GRUs field.
    - value_col (str): Column name for the value to pivot.
    - prefix (str): Prefix for the new pivoted columns.

    Returns:
    - GeoDataFrame: GeoDataFrame with pivoted columns and preserved geometry.
    """
    # Ensure GRUs are integers for clean column names
    df_data = df_data.copy()
    df_data[gru_col] = df_data[gru_col].astype(int)

    # Pivot df_data to wide format
    pivot_df = df_data.pivot(index=id_col, columns=gru_col, values=value_col)
    pivot_df.columns = [f"{prefix}{int(col)}" for col in pivot_df.columns]
    pivot_df = pivot_df.reset_index()

    # Merge with the GeoDataFrame
    df_merged = pd.merge(df_main, pivot_df, on=id_col, how='left')

    # Convert back to GeoDataFrame
    gdf_result = gpd.GeoDataFrame(df_merged, geometry=df_main.geometry.name, crs=df_main.crs)

    return gdf_result


## Custome exact extract function for aspect aggregation
def custom_circular_mean(angles, weights=None):
    """Compute weighted circular mean for angular data (0–360 degrees)."""
    angles_rad = np.deg2rad(angles)
    complex_vals = np.exp(1j * angles_rad)

    # Use np.average for weighted mean, fallback to np.mean if no weights
    weighted_sum = np.average(complex_vals, weights=weights)

    mean_angle = np.angle(weighted_sum, deg=True)
    return mean_angle + 360 if mean_angle < 0 else mean_angle

def circular_mean_zonal(values, fractions):
    """Apply weighted circular mean with coverage fractions."""
    valid_mask = ~np.isnan(values)
    if not valid_mask.any():
        return np.nan

    valid_values = values[valid_mask]
    valid_fractions = fractions[valid_mask]

    # Avoid division if sum is zero
    fraction_sum = valid_fractions.sum()
    if fraction_sum == 0:
        return np.nan

    valid_fractions /= fraction_sum
    return custom_circular_mean(valid_values, valid_fractions)


# Extract river network from flow accumulation
def convert_facc_river_network(input_file, output_file, threshold, compression="deflate"):
    with rasterio.open(input_file) as src:
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="float32",
            count=1,
            nodata=np.nan,
            compress=compression,
            tiled=True,
            blockxsize=256,
            blockysize=256
        )
        transform = src.transform
        crs = src.crs
        # Check coordinate system
        if crs is not None and crs.is_projected:
            projected = True
            print(f"Projected CRS detected ({crs}). Using native pixel size.")
        else:
            projected = False
            print(f"Geographic CRS detected ({crs}). Applying latitude correction.")
        pixel_width = abs(transform.a)
        pixel_height = abs(transform.e)
        with rasterio.open(output_file, "w", **profile) as dst:
            for ji, window in src.block_windows(1):
                # Read block only
                data = src.read(1, window=window).astype(np.float32)
                # Handle NoData
                if src.nodata is not None:
                    data[data == src.nodata] = np.nan
                # Apply flow accumulation threshold
                valid = data >= threshold
                data[~valid] = np.nan
                if projected:
                    # -------------------------------------
                    # Projected CRS: pixel dimensions already meters
                    # -------------------------------------
                    dx = pixel_width
                    dy = pixel_height

                    river_length = np.sqrt(
                        dx**2 + dy**2
                    )
                    data[valid] = river_length
                else:
                    # -------------------------------------
                    # Geographic CRS: adjust longitude scale
                    # -------------------------------------
                    row_start = window.row_off
                    rows = np.arange(
                        row_start,
                        row_start + window.height
                    )
                    # Latitude for each row
                    latitudes = (
                        transform.f +
                        rows * transform.e
                    )
                    # Expand latitude to block size
                    lat_grid = np.repeat(
                        latitudes[:, None],
                        window.width,
                        axis=1
                    )
                    # East-west pixel length
                    dx = (
                        np.cos(lat_grid * np.pi / 180.0)
                        * 111320.0
                        * pixel_width
                    )
                    # North-south pixel length
                    dy = 111320.0 * pixel_height
                    river_length = np.sqrt(dx**2 + dy**2)
                    data[valid] = river_length[valid]
                # Write block
                dst.write(data.astype(np.float32), 1, window=window)


# Function to add iwf, lake, or any other flag based on area
def flag_by_overlap_fraction(
    polygon_file,
    overlap_file,
    output_crs_epsg,
    threshold_fraction,
    fraction_field="overlap_frac",
    flag_field="overlap_flag"
):
    """
    Calculates the fraction of area in polygon_file that overlaps with overlap_file.
    Flags 1 if fraction < threshold, 2 otherwise.
    """

    # Load shapefiles
    # Check if invector is a GeoDataFrame (vector data1)
    if isinstance(polygon_file, gpd.GeoDataFrame):
        gdf1 = polygon_file
    else:
        # Otherwise, assume it's a file path and load it
        gdf1 = gpd.read_file(polygon_file)

    # Check if invector is a GeoDataFrame (vector data2)
    if isinstance(overlap_file, gpd.GeoDataFrame):
        gdf2 = overlap_file
    else:
        # Otherwise, assume it's a file path and load it
        gdf2 = gpd.read_file(overlap_file)

    # Save original CRS to reproject back later
    original_crs = gdf1.crs

    # Reproject to a projected CRS for area calculation
    gdf1 = gdf1.to_crs(output_crs_epsg)
    gdf2 = gdf2.to_crs(output_crs_epsg)

    # Clean geometries: drop empty or None geometries
    gdf1 = gdf1[gdf1.geometry.notnull() & ~gdf1.geometry.is_empty]
    gdf2 = gdf2[gdf2.geometry.notnull() & ~gdf2.geometry.is_empty]

    # Ensure all geometries are valid
    gdf1["geometry"] = gdf1["geometry"].buffer(0)
    gdf2["geometry"] = gdf2["geometry"].buffer(0)

    # Union of all geometries in gdf2 for faster intersection
    overlap_union = unary_union(gdf2.geometry)

    # Store original polygon areas
    gdf1["_area"] = gdf1.geometry.area

    # Calculate intersection area safely
    overlap_areas = []
    for geom in gdf1.geometry:
        if geom is None or geom.is_empty:
            overlap_areas.append(0)
            continue
        try:
            inter = geom.intersection(overlap_union)
            if inter.is_empty or not inter.is_valid:
                overlap_areas.append(0)
            else:
                overlap_areas.append(inter.area)
        except Exception as e:
            warnings.warn(f"Intersection failed for a geometry: {e}")
            overlap_areas.append(0)

    # Calculate overlap fraction
    gdf1[fraction_field] = [
        oa / a if a > 0 else 0
        for oa, a in zip(overlap_areas, gdf1["_area"])
    ]

    # Assign flag based on threshold
    gdf1[flag_field] = gdf1[fraction_field].apply(lambda frac: 1 if frac < threshold_fraction else 2)

    # Drop helper columns
    gdf1.drop(columns=["_area"], inplace=True)

    # Reproject back to original CRS
    gdf1 = gdf1.to_crs(original_crs)

    return gdf1


# Function to calculate zonal statistics
"""
Accepts either a GeoDataFrame or a vector file path.
Automatically reprojects the vector to the raster CRS.
Falls back to a temporary shapefile if exact_extract cannot use a GeoDataFrame directly.
Supports the GRU fraction (unique + frac) workflow.
Can optionally return the raw exact_extract output.
Preserves your existing handling of multi-band rasters, repeated IDs, and GRU pivoting.
"""
# ======================================================
# Circular statistics functions
# ======================================================
def custom_circular_mean(
    values,
    weights=None,
    ignore_zero=False,
):
    """
    Calculate circular mean for angles in degrees.
    Range: 0-360
    """
    values = np.asarray(values)
    valid = ~np.isnan(values)
    if ignore_zero:
        valid &= values != 0
    
    if valid.sum() == 0:
        return np.nan
    values = values[valid]

    if weights is not None:
        weights = np.asarray(weights)[valid]
        if weights.sum() == 0:
            return np.nan
        weights = weights / weights.sum()
    radians = np.deg2rad(values)
    complex_values = np.exp(
        1j * radians
    )
    if weights is None:
        mean_complex = np.mean(
            complex_values
        )
    else:
        mean_complex = np.average(
            complex_values,
            weights=weights
        )
    mean_angle = np.angle(
        mean_complex,
        deg=True
    )
    if mean_angle < 0:
        mean_angle += 360
    return mean_angle

def circular_mean(values):
    return custom_circular_mean(
        values,
        ignore_zero=True,        
    )
# ======================================================
# Main function
# ======================================================
def add_zonal_parameter(
    gdf,
    raster_path,
    vector=None,
    statistic="mean",
    prefix=None,
    id_col="ID_s",
    do_reproject=True,
    return_raw=False,
    unique_fraction=False,
    gru_raster_path=None,
    pivot_gru=False,
    circular=False,
    resampling_method=Resampling.nearest,
):
    """
    General zonal statistics function.
    Modes
    -----
    1. Normal statistics
       Example:
       elevation mean per polygon
    2. Landcover fraction
       statistic=["unique","frac"]
       unique_fraction=True
    3. GRU conditioned statistics
       gru_raster_path provided
       Output:
       COMID |
       mean_elev_GRU_1 |
       mean_elev_GRU_2

    4. Circular statistics
       circular=True
       Used for:
       aspect
       wind direction
       azimuth
    Parameters
    ----------
    gdf :
        Polygon GeoDataFrame
    raster_path :
        Continuous raster
        Examples:
        elevation
        slope
        aspect
    gru_raster_path :
        GRU categorical raster
    circular :
        Use circular mean
    """
    
    # --------------------------------------------------
    # Select polygons
    # --------------------------------------------------
    if vector is not None:
        # Explicit extraction geometry supplied
        if isinstance(vector, gpd.GeoDataFrame):
            extract_gdf = vector.copy()
        elif isinstance(vector, str):
            extract_gdf = gpd.read_file(vector)
        else:
            raise TypeError(
                "vector must be a GeoDataFrame or a file path."
            )
    else:
        # Use gdf argument
        if isinstance(gdf, gpd.GeoDataFrame):
            extract_gdf = gdf.copy()
        elif isinstance(gdf, str):
            extract_gdf = gpd.read_file(gdf)
        else:
            raise TypeError(
                "gdf must be a GeoDataFrame or a vector file path."
            )

    # ==================================================
    # GRU CONDITIONED WORKFLOW
    # ==================================================
    if gru_raster_path is not None:
        # ----------------------------------------------
        # Read GRU grid
        # ----------------------------------------------
        with rasterio.open(
            gru_raster_path
        ) as gru_src:
            gru_crs = gru_src.crs
            gru_transform = gru_src.transform
            gru_width = gru_src.width
            gru_height = gru_src.height
            gru_profile = gru_src.profile.copy()

        # ----------------------------------------------
        # Reproject polygons
        # ----------------------------------------------
        if extract_gdf.crs != gru_crs:
            extract_gdf = extract_gdf.to_crs(
                gru_crs
            )

        # ----------------------------------------------
        # Resample raster to GRU grid
        # ----------------------------------------------
        aligned_raster = tempfile.mktemp(
            suffix=".tif"
        )
        with rasterio.open(
            raster_path
        ) as src:
            raster_array = np.empty(
                (
                    gru_height,
                    gru_width
                ),
                dtype="float32"
            )
            reproject(
                source=rasterio.band(src,1),
                destination=raster_array,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=gru_transform,
                dst_crs=gru_crs,
                #resampling=Resampling.bilinear
                resampling=resampling_method
            )
        profile = gru_profile.copy()
        profile.update(
            dtype="float32",
            count=1,
            nodata=-9999
        )
        with rasterio.open(
            aligned_raster,
            "w",
            **profile
        ) as dst:

            dst.write(
                raster_array,
                1
            )
        # ----------------------------------------------
        # Extract values by GRU
        # ----------------------------------------------
        output = []
        with rasterio.open(
            gru_raster_path
        ) as gru_src, rasterio.open(
            aligned_raster
        ) as raster_src:
            for _, row in extract_gdf.iterrows():
                geom = [
                    row.geometry
                ]
                gru_data,_ = mask(
                    gru_src,
                    geom,
                    crop=True
                )
                raster_data,_ = mask(
                    raster_src,
                    geom,
                    crop=True
                )
                gru_values = gru_data[0]
                values = raster_data[0]
                valid = (
                    (gru_values != gru_src.nodata)
                    &
                    (values != -9999)
                )
                if valid.sum() == 0:
                    continue
                df = pd.DataFrame(
                    {
                        "GRU":
                            gru_values[valid],
                        "value":
                            values[valid]
                    }
                )
                if circular:
                    summary = (
                        df.groupby("GRU")
                        ["value"]
                        .agg(circular_mean)
                        .reset_index()
                    )
                else:
                    summary = (
                        df.groupby("GRU")
                        ["value"]
                        .agg(statistic)
                        .reset_index()
                    )
                summary[id_col] = row[id_col]
                output.append(
                    summary
                )
        result = pd.concat(
            output,
            ignore_index=True
        )
        # ----------------------------------------------
        # Pivot GRU output
        # ----------------------------------------------
        if pivot_gru:
            pivot = (
                result
                .pivot_table(
                    index=id_col,
                    columns="GRU",
                    values="value",
                    aggfunc="mean"
                )
                .reset_index()
            )
            pivot.columns = [
                id_col
                if c == id_col
                else
                f"{prefix or statistic}_GRU_{int(c)}"
                for c in pivot.columns
            ]

            return extract_gdf.merge(
                pivot,
                on=id_col,
                how="left"
            )

        return result

    # ==================================================
    # STANDARD EXACT EXTRACT
    # ==================================================
    if do_reproject:
        with rasterio.open(
            raster_path
        ) as src:
            raster_crs = src.crs
        if extract_gdf.crs != raster_crs:
            extract_gdf = extract_gdf.to_crs(
                raster_crs
            )
    # --------------------------------------------------
    # Normal or circular extraction
    # --------------------------------------------------
    if circular:
        results = exact_extract(
            raster_path,
            extract_gdf,
            circular_mean,
            include_cols=[id_col],
            output="pandas"
        )
    else:
        results = exact_extract(
            raster_path,
            extract_gdf,
            statistic,
            include_cols=[id_col],
            output="pandas"
        )
    if return_raw:
        return results
        
    # ==================================================
    # Landcover fraction
    # ==================================================
    if unique_fraction:
        frac_df = results[
            [id_col]
        ].copy()
        for idx,row in results.iterrows():
            if row["unique"] is None:
                continue
            for value, frac in zip(
                row["unique"],
                row["frac"]
            ):
                frac_df.loc[
                    idx,
                    f"frac_{int(value)}"
                ] = frac
        return extract_gdf.merge(
            frac_df,
            on=id_col,
            how="left"
        )

    # ==================================================
    # Standard output
    # ==================================================
    stat_cols = [
        c for c in results.columns
        if c != id_col
    ]
    if len(stat_cols) == 1:
        if prefix:
            results = results.rename(
                columns={stat_cols[0]: prefix}
            )
    else:
        results = results.rename(
            columns={
                col: f"{prefix}_{i+1}"
                for i, col in enumerate(stat_cols)
            }
        )

    return extract_gdf.merge(
        results,
        on=id_col,
        how="left"
    )


# Function to create parameter tuples
def create_parameter_tuples(gdf, parameter_map, decimals=3):
    """
    Combine parameter columns into tuple-valued columns.
    Handles:
    - GRU-based columns:
        Elev_1, Elev_2, ...
    - Multi-band columns:
        meshSAND_1, meshSAND_2, ...
    - Single columns:
        meshSAND
    Parameters
    ----------
    gdf : GeoDataFrame
        Input dataframe.
    parameter_map : dict
        Mapping of output tuple name to column prefix.
        Example:
        {
            "elevation": "Elev_",
            "slope": "Slope_",
            "sand": "meshSAND_",
            "clay": "meshCLAY_",
        }
    decimals : int
        Number of decimal places.
    Returns
    -------
    GeoDataFrame
    """
    for new_col, prefix in parameter_map.items():

        # Find matching columns
        cols = [
            c for c in gdf.columns
            if c.startswith(prefix)
        ]
        if not cols:
            raise ValueError(
                f"No columns found for prefix '{prefix}'"
            )
        # Sort numbered columns correctly
        def sort_key(col):
            try:
                return int(col.split("_")[-1])
            except ValueError:
                return 0
        cols = sorted(cols, key=sort_key)
        # Create tuple
        gdf[new_col] = (
            gdf[cols]
            .fillna(0)
            .apply(
                lambda row: tuple(
                    round(float(v), decimals)
                    for v in row
                ),
                axis=1,
            )
        )
        gdf = gdf.drop(
            columns=[col for col in gdf.columns if col.startswith(
                prefix)])
    return gdf



# Function to convert, fill and clean the data
def convert_fill_and_clean_data(
    df,
    process_cols,
    max_val=100,
):
    """
    Clean selected numeric columns.
    Parameters
    ----------
    df : pandas.DataFrame
    process_cols : list
        List of columns to clean.
    max_val : float, default=100
        Maximum allowed value for general soil properties.
    """

    df = df.copy()
    for col in process_cols:
        # Skip columns that do not exist
        if col not in df.columns:
            print(f"Warning: '{col}' not found.")
            continue

        # Convert to numeric (invalid strings become NaN)
        df[col] = pd.to_numeric(df[col], errors='coerce')

        # Relative Depth to bedrock
        if 'BDRICM' in col:
            df.loc[df[col] == 9999, col] = np.nan
            df[col] /= 100
            df[col] = df[col].clip(lower=0.1, upper=2.0)

        # Absolute Depth to bedrock
        elif 'BDTICM' in col:
            df.loc[df[col] == 9999, col] = np.nan
            df[col] /= 100
            df[col] = df[col].clip(lower=0.1, upper=4.1)

        # Soil organic carbon → Soil organic matter
        elif 'SOC' in col:
            # Replace values greater than 100.0 with NaN
            # df.loc[df[col] * 0.01 * 1.72 > 100.0, col] = np.nan
            # df[col] *= 0.01 * 1.72
            df.loc[df[col]*1.72 > 100.0, col] = np.nan
            df[col] *= 1.72

        # Sand or Clay
        elif 'SAND' in col or 'CLAY' in col:
            df.loc[df[col] > 100, col] = np.nan

        # Compute drainage density
        elif col == "RivLen":
            df["dd"] = df["RivLen"] / df["GridArea"]
            df.loc[df["RivLen"] <= 0.0, "dd"] = np.nan           

    # Sort and fill
    if 'ID_s' in df.columns:
        df = df.sort_values('ID_s')
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    return df


# Function to read NetCDF file of geopotential height from Climate forcing data
# It return resampled elevation of the climate forcing and delta (high resolution - low resolution)
def load_raster_metadata(raster_path):
    """Read CRS, transform, shape, and data from a high-res raster."""
    with rasterio.open(raster_path) as src:
        crs = src.crs
        transform = src.transform
        shape = (src.height, src.width)
        raster_data = src.read(1)
        nodata = src.nodata
    return crs, transform, shape, raster_data, nodata
    
def build_rotated_pole_crs(rotated_pole_attrs):
    """Build a pyproj CRS object from CF-convention rotated_pole metadata."""
    try:
        return CRS.from_cf({
            "grid_mapping_name": "rotated_latitude_longitude",
            "grid_north_pole_latitude": rotated_pole_attrs.get("grid_north_pole_latitude"),
            "grid_north_pole_longitude": rotated_pole_attrs.get("grid_north_pole_longitude"),
            "north_pole_grid_longitude": rotated_pole_attrs.get("north_pole_grid_longitude", 0.0)
        })
    except Exception as e:
        raise ValueError(f"[ERROR] Could not build CRS from rotated_pole metadata: {e}")

def resample_rotated_netcdf(
    netcdf_path,
    highres_raster_path,
    output_path='resampled_output.tif',
    diff_output_path='difference_output.tif',
    variable_name=None,
    time_index=0
):
    """Resample rotated NetCDF variable to high-res raster grid and compute difference."""
#    print(f"[INFO] Loading NetCDF: {netcdf_path}")
    ds = xr.open_dataset(netcdf_path)

    if variable_name is None:
        variable_name = list(ds.data_vars.keys())[0]
#        print(f"[INFO] Auto-selected variable: {variable_name}")

    if variable_name not in ds:
        raise ValueError(f"[ERROR] Variable '{variable_name}' not found in NetCDF file.")

    var = ds[variable_name]

    # Select time slice
    if "time" in var.dims:
#        print(f"[INFO] Selecting time index {time_index}")
        var = var.isel(time=time_index)

    # Attach lat/lon if present
    if "lat" in ds and "lon" in ds:
        var = var.assign_coords(lat=ds["lat"], lon=ds["lon"])

    # Set spatial dimensions and CRS
    var.rio.set_spatial_dims(x_dim="rlon", y_dim="rlat", inplace=True)

    if "rotated_pole" in ds:
        rotated_pole_attrs = ds["rotated_pole"].attrs
        crs_obj = build_rotated_pole_crs(rotated_pole_attrs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
#            print(f"[INFO] Built CRS from rotated_pole:\n{crs_obj.to_wkt()}")
        var.rio.write_crs(crs_obj, inplace=True)
    else:
        raise ValueError("[ERROR] 'rotated_pole' coordinate not found in NetCDF file.")

    # Close dataset after reading everything
    ds.close()

    # Load high-res raster metadata and data
    raster_crs, raster_transform, raster_shape, raster_data, raster_nodata = load_raster_metadata(highres_raster_path)

    # Reproject and resample
#    print("[INFO] Reprojecting and resampling to high-res raster grid...")
    var_reprojected = var.rio.reproject(
        raster_crs,
        shape=raster_shape,
        transform=raster_transform,
        resampling=Resampling.bilinear
    )

    # Save reprojected variable
    var_reprojected.rio.to_raster(output_path)
#    print(f"[SUCCESS] Resampled output saved to: {output_path}")

    # Compute difference
#    print("[INFO] Computing difference between resampled and high-res raster...")
    resampled_data = var_reprojected.values
    difference = resampled_data - raster_data

    # Mask nodata values
    if raster_nodata is not None:
        difference = np.where(raster_data == raster_nodata, np.nan, difference)

    # Save difference raster
    with rasterio.open(
        diff_output_path,
        "w",
        driver="GTiff",
        height=raster_shape[0],
        width=raster_shape[1],
        count=1,
        dtype=difference.dtype,
        crs=raster_crs,
        transform=raster_transform,
        nodata=np.nan
    ) as dst:
        dst.write(difference, 1)
#    print(f"[SUCCESS] Difference output saved to: {diff_output_path}")



# Function to Reorder GRUs to match the ordering required by the Prairie Blowing Snow Model (PBSM),
# which assumes a specific sequence of land cover classes for snow redistribution.
def reorder_gru_dimension(input_file, output_file, new_order):
    """
    Reorder all variables containing the GRU dimension in a NetCDF file.
    Parameters
    ----------
    input_file : str
        Input NetCDF file.
    output_file : str
        Output NetCDF file.
    new_order : list or array-like
        New ordering of the GRU dimension.
    """
    ds = xr.open_dataset(input_file)
    # --------------------------------------------------
    # Detect the GRU dimension (case-insensitive)
    # --------------------------------------------------
    gru_dim = next(
        (dim for dim in ds.dims if dim.lower() == "ngru"),
        None
    )
    if gru_dim is None:
        raise ValueError(
            f"No GRU dimension found. Dataset dimensions are: {list(ds.dims)}"
        )
    # --------------------------------------------------
    # Validate new_order
    # --------------------------------------------------
    ngru = ds.sizes[gru_dim]
    if len(new_order) != ngru:
        raise ValueError(
            f"new_order has length {len(new_order)}, "
            f"but '{gru_dim}' has size {ngru}."
        )
    print(f"Detected GRU dimension: '{gru_dim}'")
    print(f"Reordering using {new_order}\n")
    reordered = []
    # --------------------------------------------------
    # Reorder every variable containing the GRU dimension
    # --------------------------------------------------
    for var in ds.data_vars:
        if gru_dim in ds[var].dims:
            ds[var] = ds[var].isel({gru_dim: new_order})
            reordered.append(var)
    # --------------------------------------------------
    # Reorder coordinate if it exists
    # --------------------------------------------------
    if gru_dim in ds.coords:
        ds = ds.assign_coords(
            {gru_dim: ds[gru_dim].isel({gru_dim: new_order})}
        )
    # --------------------------------------------------
    # Save output
    # --------------------------------------------------
    ds.to_netcdf(output_file)
    ds.close()
    print(f"Finished writing: {output_file}")
    print(f"Reordered {len(reordered)} variable(s):")
    for var in reordered:
        print(f"  - {var}")


# Function to compare two netcdf files 
def compare_netcdf(
    file1,
    file2,
    atol=1e-3,
    rtol=1e-3,
    max_differences=20,
):
    """
    Compare two MESH NetCDF files by matching spatial locations.
    Supports:
        - subbasin + Rank
        - subbasin + lon/lat
        - regular lat/lon grids
        - rotated grids
        - variables with extra dimensions:
            (ngru, subbasin)
            (nsol, subbasin)
            (subbasin)

    """

    results = {}
    with xr.open_dataset(file1) as ds1, xr.open_dataset(file2) as ds2:
        print("=" * 80)
        print("NetCDF Comparison")
        print("=" * 80)
        ##############################################################
        # Determine spatial matching method
        ##############################################################
        def identify_location(ds):
            # MESH subbasin using Rank
            if (
                "subbasin" in ds.dims
                and "Rank" in ds.coords
            ):
                return "Rank"

            # MESH subbasin using lon/lat
            if (
                "subbasin" in ds.dims
                and "lon" in ds.coords
                and "lat" in ds.coords
            ):
                return "lonlat"
                
            # Regular/rotated grids
            if (
                ("lat" in ds.coords or "rlat" in ds.coords)
                and
                ("lon" in ds.coords or "rlon" in ds.coords)
            ):
                return "grid"

            return None

        loc1 = identify_location(ds1)
        loc2 = identify_location(ds2)
        print("\nSpatial matching:")
        print("File 1:", loc1)
        print("File 2:", loc2)
        
        ##############################################################
        # Reorder datasets by spatial location
        ##############################################################
        if loc1 == "Rank" and loc2 == "Rank":
            print("Aligning using Rank")
            ds1 = ds1.sortby("Rank")
            ds2 = ds2.sortby("Rank")
        elif loc1 == "lonlat" and loc2 == "lonlat":
            print("Aligning using lon/lat")
            ds1 = ds1.set_index(
                subbasin=["lon", "lat"]
            )
            ds2 = ds2.set_index(
                subbasin=["lon", "lat"]
            )
            ds1, ds2 = xr.align(
                ds1,
                ds2,
                join="inner"
            )
        else:
            print(
                "Using normal xarray coordinate alignment"
            )
        ##############################################################
        # Variables
        ##############################################################
        vars1 = set(ds1.data_vars)
        vars2 = set(ds2.data_vars)
        if vars1 != vars2:
            print("\nVariable mismatch")
            print(
                "Only in file1:",
                sorted(vars1-vars2)
            )
            print(
                "Only in file2:",
                sorted(vars2-vars1)
            )
        common = sorted(
            vars1 & vars2
        )
        for var in common:
            print("\n" + "-"*80)
            print(
                f"Variable : {var}"
            )
            ##############################################################
            # Skip CRS and coordinate reference variables
            ##############################################################
            if var in [
                "crs",
                "rotated_pole",
                "spatial_ref"
            ]:
                print(
                    "Skipping coordinate reference variable"
                )
                results[var] = {
                    "identical": True,
                    "reason": "metadata variable"
                }
                continue

            da1 = ds1[var]
            da2 = ds2[var]
            if var == "crs":
                print("CRS attributes file1:")
                print(ds1[var].attrs)
                print("CRS attributes file2:")
                print(ds2[var].attrs)
                continue
            ##########################################################
            # Align variable coordinates
            ##########################################################
            try:

                da1, da2 = xr.align(
                    da1,
                    da2,
                    join="exact"
                )
            except Exception as e:
                print(
                    "Coordinate mismatch:"
                )
                print(e)
                results[var] = {
                    "identical": False,
                    "reason": str(e),
                }
                continue

            ##########################################################
            # Shape check
            ##########################################################
            if da1.shape != da2.shape:
                print(
                    "Shape mismatch:",
                    da1.shape,
                    da2.shape
                )
                results[var] = {
                    "identical": False,
                    "reason": "shape mismatch"
                }
                continue
                
            ##########################################################
            # Compare
            ##########################################################
            if not np.issubdtype(
                da1.dtype,
                np.number
            ):
                same = da1.equals(da2)
                results[var] = {
                    "identical": same
                }
                continue

            mask = np.isclose(
                da1.values,
                da2.values,
                atol=atol,
                rtol=rtol,
                equal_nan=True
            )
            
            if np.all(mask):
                print(
                    "✓ Identical within tolerance"
                )
                results[var] = {
                    "identical": True,
                    "n_diff": 0,
                }
                continue

            ##########################################################
            # Differences
            ##########################################################
            diff = (
                da1.values -
                da2.values
            )
            bad = np.argwhere(
                ~mask
            )
            rows = []
            for index in bad[:max_differences]:
                index = tuple(index)
                row = {}

                # Dimension indices
                for dim, i in zip(
                    da1.dims,
                    index
                ):
                    row[dim] = i

                # Add Rank/location information
                if "subbasin" in da1.dims:
                    sb_index = (
                        index[
                            da1.dims.index(
                                "subbasin"
                            )
                        ]
                    )
                    if "Rank" in ds1.coords:
                        row["Rank"] = int(
                            ds1.Rank.values[
                                sb_index
                            ]
                        )
                    if "lon" in ds1:

                        row["lon"] = float(
                            ds1.lon.values[
                                sb_index
                            ]
                        )
                    if "lat" in ds1:

                        row["lat"] = float(
                            ds1.lat.values[
                                sb_index
                            ]
                        )
                row["File1"] = da1.values[index]
                row["File2"] = da2.values[index]
                row["Difference"] = diff[index]
                row["Abs Difference"] = abs(
                    diff[index]
                )
                rows.append(row)
            table = pd.DataFrame(rows)
            maxabs = np.nanmax(
                np.abs(diff)
            )
            meanabs = np.nanmean(
                np.abs(diff)
            )
            print(
                f"Differences      : {len(bad)}"
            )

            print(
                f"Maximum abs diff : {maxabs:.6g}"
            )

            print(
                f"Mean abs diff    : {meanabs:.6g}"
            )
            display(table)
            results[var] = {
                "identical": False,
                "n_diff": len(bad),
                "max_abs_diff": maxabs,
                "mean_abs_diff": meanabs,
                "table": table,
            }
    return results


# Function to subset SoilGrid 2.0 data for domain of a given river basin
gdal.UseExceptions()
from pyproj import Transformer

# Function to convert lat-long bounding box into homolosine_bbox in meters and vice versa
def homolosine_to_lonlat_bbox(bbox):
    """
    Convert a Goode Homolosine bounding box in meters
    to a WGS84 longitude/latitude bounding box.

    Parameters
    ----------
    bbox : tuple
        (xmin, ymin, xmax, ymax) in meters.

    Returns
    -------
    tuple
        (lonmin, latmin, lonmax, latmax) in degrees.
    """

    xmin, ymin, xmax, ymax = bbox

    transformer = Transformer.from_crs(
        "ESRI:54052",   # Goode Homolosine
        "EPSG:4326",    # WGS84 lon/lat
        always_xy=True
    )

    corners = [
        transformer.transform(xmin, ymin),
        transformer.transform(xmin, ymax),
        transformer.transform(xmax, ymin),
        transformer.transform(xmax, ymax),
    ]

    lons = [lon for lon, lat in corners]
    lats = [lat for lon, lat in corners]

    return (
        min(lons),  # lonmin
        min(lats),  # latmin
        max(lons),  # lonmax
        max(lats)   # latmax
    )

# Scaling function to multiply the values by a give scaling factor based on the dataset
def scale_raster_inplace(tif_path, scale_factor=0.1):
    """
    Multiply raster values by scale_factor in-place.
    Safe for very large GeoTIFFs.
    """
    ds = gdal.Open(tif_path, gdal.GA_Update)
    if ds is None:
        raise RuntimeError(f"Cannot open {tif_path}")
    band = ds.GetRasterBand(1)
    nodata = band.GetNoDataValue()
    bx, by = band.GetBlockSize()
    xsize, ysize = band.XSize, band.YSize
    for y in range(0, ysize, by):
        rows = min(by, ysize - y)
        for x in range(0, xsize, bx):
            cols = min(bx, xsize - x)
            data = band.ReadAsArray(x, y, cols, rows).astype("float32")
            if nodata is not None:
                mask = data != nodata
                data[mask] *= scale_factor
            else:
                data *= scale_factor
            band.WriteArray(data, x, y)
    band.FlushCache()
    ds = None
    
# Fuction to download the soilgrid dataset
IGH_PROJ = "+proj=igh +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +no_defs"
SOILGRIDS_BASE = "/vsicurl/https://files.isric.org/soilgrids/latest/data/"
def download_soilgrids_roi(
    bb_igh,
    layers,
    depths,
    out_dir,
    res=250,
    keep_igh=False,
    scale_factor=0.1
):
    os.makedirs(out_dir, exist_ok=True)

    for layer in layers:
        for depth in depths:
            print(f"Processing {layer} {depth}...")
            vrt_url = f"{SOILGRIDS_BASE}{layer}/{layer}_{depth}_mean.vrt"
            out_igh = os.path.join(out_dir, f"{layer}_{depth}_igh.tif")
            out_ll = os.path.join(out_dir, f"{layer}_{depth}_wgs84.tif")
            # --- Step 1: Warp to IGH ---
            gdal.Warp(
                out_igh,
                vrt_url,
                outputBounds=bb_igh,
                dstSRS=IGH_PROJ,
                xRes=res,
                yRes=res,
                format="GTiff",
                multithread=True,
                warpOptions=["NUM_THREADS=ALL_CPUS"],
                creationOptions=[
                    "TILED=YES",
                    "COMPRESS=DEFLATE",
                    "PREDICTOR=2",
                    "BIGTIFF=YES"
                ]
            )
            # --- Step 2: Warp to WGS84 ---
            gdal.Warp(
                out_ll,
                out_igh,
                dstSRS="EPSG:4326",
                format="GTiff",
                multithread=True,
                warpOptions=["NUM_THREADS=ALL_CPUS"],
                creationOptions=[
                    "TILED=YES",
                    "COMPRESS=DEFLATE",
                    "PREDICTOR=2",
                    "BIGTIFF=YES"
                ]
            )
            # --- Step 3: SCALE FINAL RASTER (×0.1) ---
            scale_raster_inplace(out_ll, scale_factor)
            if not keep_igh:
                os.remove(out_igh)
            print(f"✓ Saved & scaled: {out_ll}")
    print("All SoilGrids layers processed successfully.")


## Function that combine many geotiff file into a single multiband geotiff
def depth_key(path):
    match = re.search(r'_(\d+)-(\d+)cm_', path)
    return (int(match.group(1)), int(match.group(2)))
def combine_geotiffs(pattern, output_path):
    file_list = sorted(glob.glob(pattern), key=depth_key)
    if not file_list:
        print("❌ No matching GeoTIFF files found.")
        return
    # Delete existing output file if it exists (to avoid read errors)
    if os.path.exists(output_path):
        os.remove(output_path)
    src_files = [rasterio.open(fp) for fp in file_list]
    # Read all bands from all files
    all_bands = []
    for src in src_files:
        for i in range(1, src.count + 1):
            band = src.read(i)
            all_bands.append(band)
    # Stack all bands into a single array
    stacked_array = np.stack(all_bands)
    # Use metadata from the first file
    ref = src_files[0]
    meta = ref.meta.copy()
    meta.update({
        "count": stacked_array.shape[0],
        "driver": "GTiff",
        "compress": "DEFLATE"  # Apply LZW compression
    })
    # Write to output file
    with rasterio.open(output_path, "w", **meta) as dst:
        for i in range(stacked_array.shape[0]):
            dst.write(stacked_array[i], i + 1)
    print(f"✅ Combined raster saved to: {output_path}")


## Function to calculate Soil parameters for MESH interval soil layer:
def calculate_weights(gsde_intervals, mesh_intervals):
    gsde_start = np.array([s for s, _ in gsde_intervals])
    gsde_end   = np.array([e for _, e in gsde_intervals])
    weights_all = []
    for (m_start, m_end) in mesh_intervals:
        overlap_start = np.maximum(m_start, gsde_start)
        overlap_end   = np.minimum(m_end, gsde_end)
        w = np.maximum(0, overlap_end - overlap_start)
        total = w.sum()
        if total == 0:
            w[:] = 0
        else:
            w = w / total
        weights_all.append(w)
    return np.array(weights_all, dtype=np.float32)
def save_weights_to_csv(weights_used, gsde_intervals, mesh_intervals, output_folder, project_name="soil_weights"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_folder, f"{project_name}_weights_{timestamp}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Mesh Interval"] + [f"{s}-{e} m" for s, e in gsde_intervals])
        for (m_start, m_end), w in zip(mesh_intervals, weights_used):
            writer.writerow([f"{m_start}-{m_end} m"] + [float(f"{x:.6f}") for x in w])
def apply_weights_to_geotiff(input_path, output_path, mesh_intervals, weights_used):
    if os.path.exists(output_path):
        os.remove(output_path)

    with rasterio.open(input_path) as src:
        meta = src.meta.copy()
        meta.update({
            "count": len(mesh_intervals),
            "dtype": "float32",
            "compress": "DEFLATE",
            "nodata": np.nan
        })
        with rasterio.open(output_path, "w", **meta) as dst:
            for ji, window in src.block_windows():
                block = src.read(window=window).astype(np.float32)
                B, h, w = block.shape
                if src.nodata is not None:
                    block = np.where(block == src.nodata, np.nan, block)
                out_block = np.einsum("mb, bhw -> mhw", weights_used, block)
                for band_idx in range(len(mesh_intervals)):
                    dst.write(out_block[band_idx], band_idx + 1, window=window)
def process_soil_folder(folder_path, gsde_intervals, mesh_intervals, soil_properties):
    weights_used = calculate_weights(gsde_intervals, mesh_intervals)
    save_weights_to_csv(weights_used, gsde_intervals, mesh_intervals, folder_path)
    for prop in soil_properties:
        matches = glob.glob(os.path.join(folder_path, f"*{prop}*.tif"))
        if not matches:
            continue
        input_path = matches[0]
        output_path = os.path.join(
            folder_path,
            f"{os.path.splitext(os.path.basename(input_path))[0]}_mesh_weighted.tif"
        )
        apply_weights_to_geotiff(input_path, output_path, mesh_intervals, weights_used)





#######################################################
## Function to be removed as they are redundent
#######################################################

# Apply exact extract function with reprojection
def reproject_exact_extract(input_raster, input_vector, method, var_name, key_id):
    # Open the input raster
    with rasterio.open(input_raster) as src:
        raster_crs = src.crs

    # Check if invector is a GeoDataFrame (vector data)
    if isinstance(input_vector, gpd.GeoDataFrame):
        gdf = input_vector
    else:
        # Otherwise, assume it's a file path and load it
        gdf = gpd.read_file(input_vector)

    # Reproject the GeoDataFrame to the raster's CRS if needed
    if gdf.crs != raster_crs:
        gdf = gdf.to_crs(raster_crs)  # Update gdf with reprojected version

    # Temporarily save the GeoDataFrame to a temporary shapefile
    with tempfile.NamedTemporaryFile(suffix=".shp", delete=False) as tmp_file:
        temp_path = tmp_file.name  # Get the path to the temporary file
        # Ensure we save the shapefile components (shp, shx, dbf, etc.) correctly
        temp_shapefile_path = temp_path.replace('.shp', '')  # Remove the .shp extension
        # Save the GeoDataFrame to a shapefile format (with all necessary components)
        gdf.to_file(temp_shapefile_path, driver="ESRI Shapefile")

        # Perform the extraction with the temporary shapefile path
        gdf1 = exact_extract(input_raster, temp_shapefile_path, method, include_cols=key_id, output='pandas')

        # Optionally, delete the temporary shapefile components after use
        tmp_file.close()  # Close the temporary file to allow deletion
        [os.remove(f"{temp_shapefile_path}.{ext}") for ext in ['shp', 'shx', 'dbf', 'cpg', 'prj'] if os.path.exists(f"{temp_shapefile_path}.{ext}")]

    # Handle the results based on var_name
    if var_name.strip():  # If var_name is not empty or a space
        gdf1 = gdf1.rename(columns={method: var_name})
        # Merge the table into the GeoDataFrame using the key_id
        gdf = gdf.merge(gdf1[[key_id, var_name]], on=key_id, how='left')
    else:
        # Copy a dataframe with the primary key (ID_s)
        gru_frac = gdf1[[key_id]].copy()
        # Flatten the 'unique' and 'frac' lists into a new DataFrame with each unique value as a column.
        for idx, row in gdf1.iterrows():
            for i, unique_value in enumerate(row['unique']):
                if i < len(row['frac']):  # Only add frac if index exists
                    gru_frac.loc[idx, f"frac_{unique_value}"] = row['frac'][i]

        # Reorder columns to ensure 'frac_1', 'frac_2', ..., 'frac_n'
        # First, sort the columns that start with 'frac_'
        frac_columns = sorted([col for col in gru_frac.columns if col.startswith('frac_')], key=lambda x: int(x.split('_')[1]))
        # Reorder the DataFrame so that 'ID_s' comes first
        ordered_columns = [key_id] + frac_columns
        gru_frac = gru_frac[ordered_columns]
        gdf = gru_frac
    return gdf 
    
# Example useinput_raster
# df = reproject_exact_extract(slope_path, forcing_polygon_path1, ["unique", "frac"], '', 'ID_s')

## Preparing the forcing polygon and the GRUs polygon that is cropped by basin boundary if required for zona statistics
def process_shapefiles(grus_shp1, forcing_shp2, output_shp):
    """
    Read three shapefiles, reproject to the CRS of the third, clip the first by the second,
    and intersect the result with the third. Save the output as a new shapefile.

    Parameters:
    input_shp1 (str): Path to the first shapefile - GRUs
    input_shp2 (str): Path to the third shapefile - Forcing
    output_shp (str): Path to save the output shapefile - intersection of Forcing and GRUs
    """
    try:
        # Read the shapefiles
        gdf1 = gpd.read_file(grus_shp1)
        gdf2 = gpd.read_file(forcing_shp2)

        # Get the CRS of the third shapefile
        target_crs = gdf2.crs

        # Reproject the first shapefile to match the second shapefile's CRS
        if gdf1.crs != target_crs:
            gdf1 = gdf1.to_crs(target_crs)

        # Perform the intersection with the third shapefile
        final_gdf = gpd.overlay(gdf1, gdf2, how='intersection')

        # Save the result to a new shapefile
        final_gdf.to_file(output_shp)
        print(f"Output shapefile saved to: {output_shp}")

        return final_gdf

    except Exception as e:
        print(f"An error occurred: {str(e)}")
        return None


## Convert Raster into shapefile
def raster_to_polygon(raster_path, output_shp, value_field='value'):
    """
    Convert a raster to a polygon shapefile, attach raster values to attribute table,
    and dissolve polygons with the same values.

    Parameters:
    - raster_path: Path to input raster file
    - output_shp: Path to output shapefile
    - value_field: Name of the attribute field for raster values (default: 'value')
    """
    # Open the raster
    with rasterio.open(raster_path) as src:
        # Read the raster data
        raster_data = src.read(1)
        # Get the affine transform
        transform = src.transform
        # Get CRS
        crs = src.crs

    # Convert raster to shapes (polygons)
    shapes = features.shapes(raster_data, transform=transform)

    # Prepare lists for geometries and values
    geometries = []
    values = []

    # Extract shapes and values
    for geom, value in shapes:
        # Skip invalid values (e.g., nodata)
        if value != src.nodata and not np.isnan(value):
            geometries.append(shape(geom))
            values.append(value)

    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame({
        value_field: values,
        'geometry': geometries
    }, crs=crs)

    # Dissolve polygons by value
    gdf_dissolved = gdf.dissolve(by=value_field, as_index=False)

    # Save to shapefile
    gdf_dissolved.to_file(output_shp, driver='ESRI Shapefile')
    print(f"Shapefile saved to: {output_shp}")


# In[ ]:




