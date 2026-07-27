import json
import numpy as np
import datetime as dt
import xarray as xr
from collections import namedtuple
from pathlib import Path

import pandas as pd

import os
import boto3
import botocore

from rasterio.crs import CRS
from meteodatalab.operators import regrid
from meteodatalab import ogd_api

import swiss_weatherdata.gbm as gbm

# ---------------------------------------------------------------------------
# Module-level parameter lookup table (loaded once from JSON)
# ---------------------------------------------------------------------------

WeatherVarInfo = namedtuple("WeatherVarInfo", ["suffix", "shortname"])

_DATA_DIR = Path(__file__).resolve().parent / "static_files"
with open(_DATA_DIR / "param_info.json") as _f:
    _PARAM_INFO = json.load(_f)

_ALLOWED_MODELS = frozenset(m for p in _PARAM_INFO.values() for m in p)
_PARAMETERS = frozenset(_PARAM_INFO)

# ---------------------------------------------------------------------------
# Model configuration constants for ICON-CH models
# ---------------------------------------------------------------------------

_MODEL_DOMAIN = {
    'ICON-CH1': [5.0, 11.0, 45.0, 48.5],
    'ICON-CH2': [5.0, 11.0, 45.0, 48.5],
}

_MAX_LEADTIME = {
    'ICON-CH1': 33,
    'ICON-CH2': 120,
    'ICON-D2': 48,
    'ICON-EU': 120,
}

# Parameters whose forecast values are accumulated over time (use differencing)
_INTEGRATED_PARAMS = frozenset(['ppn'])

# Weather-parameter metadata used by aggregate_grid / plotting
_WEATHER_PARAMETERS = {
    'model_relief': {'longName': 'model relief',            'type': 'time-invariant'},
    't2m':          {'longName': '2m temperature',           'type': 'single-level', 'temporalAggregation': 'instant'},
    'ppn':          {'longName': 'total precipitation',      'type': 'single-level', 'temporalAggregation': 'accumulation since run time'},
    'tcc':          {'longName': 'total cloud cover',        'type': 'single-level', 'temporalAggregation': 'instant'},
    'hcc':          {'longName': 'high level clouds',        'type': 'single-level', 'temporalAggregation': 'instant'},
    'mcc':          {'longName': 'mid level clouds',         'type': 'single-level', 'temporalAggregation': 'instant'},
    'lcc':          {'longName': 'low level clouds',         'type': 'single-level', 'temporalAggregation': 'instant'},
    'snow':         {'longName': 'snow probability',         'type': 'single-level'},
    'u10m':         {'longName': 'wind eastward component',  'type': 'single-level', 'temporalAggregation': 'instant'},
    'v10m':         {'longName': 'wind northward component', 'type': 'single-level', 'temporalAggregation': 'instant'},
}

# Domain bounds as stored in the retrieved grib files
_NWP_AVAILABLE_DOMAIN = {
    'ICON-D2': {
        'HRES': {'lon_min': 4, 'lon_max': 12, 'lat_min': 45, 'lat_max': 49},
        'ENS':  {'lon_min': 4, 'lon_max': 12, 'lat_min': 45, 'lat_max': 49},
    },
    'ICON-EU': {
        'HRES': {'lon_min': -5, 'lon_max': 25, 'lat_min': 40, 'lat_max': 55},
        'ENS':  {'lon_min': -5, 'lon_max': 25, 'lat_min': 40, 'lat_max': 55},
    },
    'ECMWF': {
        'HRES': {'lon_min': -5, 'lon_max': 25, 'lat_min': 40, 'lat_max': 55},
        'ENS':  {'lon_min': -5, 'lon_max': 25, 'lat_min': 40, 'lat_max': 55},
    },
}

# Default map display domains (Switzerland-centric)
_NWP_CH_DOMAIN = {
    'ICON-D2': {
        'HRES': {'lon_min': 5.5, 'lon_max': 10.75, 'lat_min': 45.5, 'lat_max': 48},
        'ENS':  {'lon_min': 5.5, 'lon_max': 10.75, 'lat_min': 45.5, 'lat_max': 48},
    },
    'ICON-EU': {
        'HRES': {'lon_min': 2.5, 'lon_max': 12.75, 'lat_min': 44, 'lat_max': 49},
        'ENS':  {'lon_min': 2.5, 'lon_max': 12.75, 'lat_min': 44, 'lat_max': 49},
    },
    'ECMWF': {
        'HRES': {'lon_min': -5, 'lon_max': 25, 'lat_min': 40, 'lat_max': 55},
        'ENS':  {'lon_min': -5, 'lon_max': 25, 'lat_min': 40, 'lat_max': 55},
    },
    'ICON-CH2': {
        'HRES': {'lon_min': 5.3, 'lon_max': 11.0, 'lat_min': 45.5, 'lat_max': 48.1},
        'ENS':  {'lon_min': 5.3, 'lon_max': 11.0, 'lat_min': 45.5, 'lat_max': 48.1},
    },
}

_NWP_GRID_STEP = {
    'ICON-CH1': {
        'HRES': 0.01,
        'ENS':  0.01,
    },
    'ICON-CH2': {
        'HRES': 0.02,
        'ENS':  0.02,
    },
    'ICON-D2': {
        'HRES': 0.02,
        'ENS':  0.02,
    },
    'ICON-EU': {
        'HRES': 0.125,
        'ENS':  0.25,
    },
    'ECMWF': {
        'HRES': 0.25,
        'ENS':  0.25,
    },
}

# Named geographic sub-regions
_REGIONS = {
    'leman':     {'lon_min': 5.75, 'lon_max': 7.25, 'lat_min': 46,   'lat_max': 46.75},
    'trois-lacs': {'lon_min': 6.25, 'lon_max': 7.75, 'lat_min': 46.5, 'lat_max': 47.375},
}

# Borders, lakes and rivers for Switzerland and Alps:
_BORDERS_FILENAMES = ['swiss_border', 'swiss_lakes', 'swiss_rivers', 'alps_borders', 'alps_lakes', 'alps_rivers']


def td64tohours(td64):
    """Convert a numpy timedelta64 to hours as an integer.

    Parameters
    ----------
    td64 : numpy.timedelta64
        The timedelta to convert.

    Returns
    -------
    int
        The number of whole hours represented by *td64*.

    Examples
    --------
    >>> td64tohours(np.timedelta64(3, 'h'))
    3
    >>> td64tohours(np.timedelta64(90, 'm'))
    1
    """
    return int(td64 / np.timedelta64(1, 'h'))


def np64todt(dt64, tzaware=True):
    """Convert a numpy.datetime64 object to a datetime.datetime object.

    Parameters
    ----------
    dt64 : numpy.datetime64
        The datetime64 value to convert.
    tzaware : bool, optional
        If ``True`` (default), return a timezone-aware datetime with
        ``datetime.timezone.utc``.  If ``False``, return a naive datetime.

    Returns
    -------
    datetime.datetime
        The corresponding datetime object.
    """
    unix_epoch = np.datetime64(0, 's')
    one_second = np.timedelta64(1, 's')
    seconds_since_epoch = (dt64 - unix_epoch) / one_second
    ts = dt.datetime.fromtimestamp(seconds_since_epoch, tz=dt.timezone.utc)

    if not tzaware:
        ts = ts.replace(tzinfo=None)

    return ts


def get_lt_from_vt(vt, mrun):
    """Compute the forecast lead time from a valid time and a model run time.

    Calculates the difference between the valid time and the model run time,
    returning the result as an integer number of hours.

    Parameters
    ----------
    vt : str or datetime
        The valid time (verification time) of the forecast. If a string,
        it must be in the format ``"%Y%m%d%H"`` (e.g., ``"2025022612"`).
        Timezone-naive strings are assumed UTC.
    mrun : str or datetime
        The model run (initialization) time. If a string, it must be in
        the format ``"%Y%m%d%H"`` (e.g., ``"2025022600"`).
        Timezone-naive strings are assumed UTC.

    Returns
    -------
    int
        Lead time in hours which is defined as vt - mrun.

    Raises
    ------
    ValueError
        If *vt* or *mrun* strings do not match the expected format, or
        if the resulting lead time is negative (i.e. *vt* is before *mrun*).

    Examples
    --------
    >>> get_lt_from_vt("2025022612", "2025022600")
    12
    """

    if isinstance(vt, str):
        vt = dt.datetime.strptime(vt, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    if isinstance(mrun, str):
        mrun = dt.datetime.strptime(mrun, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    if vt.tzinfo is None:
        vt = vt.replace(tzinfo=dt.timezone.utc)
    if mrun.tzinfo is None:
        mrun = mrun.replace(tzinfo=dt.timezone.utc)
    output = vt - mrun

    lt = int(output.total_seconds() / 3600)
    if lt < 0:
        raise ValueError(
            f"Negative lead time ({lt} h): valid time {vt} is before model run {mrun}."
        )

    return lt


def weathervarInfo(modelName, parameter):
    """Look up model-specific naming information for a weather parameter.

    Maps a generic internal parameter name to the corresponding file-name
    suffix and short name used by a given NWP model.  The mapping is read
    from ``data/param_info.json`` at module import time.

    Parameters
    ----------
    modelName : str
        Name of the NWP model.  Must be one of the models listed in the
        JSON table (currently ``'ECMWF'``, ``'ICON-EU'``, ``'ICON-D2'``,
        ``'ICON-CH2'``, ``'ICON-CH1'``).
    parameter : str
        Internal (generic) name of the meteorological parameter, e.g.
        ``'t2m'``, ``'ppn'``, ``'u10m'``.  Must be one of the parameters
        listed in the JSON table.

    Returns
    -------
    WeatherVarInfo
        A named tuple with fields:

        - ``suffix`` (*str*) - the file-name suffix used by *modelName*
          for this parameter.
        - ``shortname`` (*str*) - the short (GRIB/netCDF) variable name
          used by *modelName* for this parameter.

        Supports both attribute access (``info.suffix``) and subscript
        access (``info['suffix']``).

    Raises
    ------
    ValueError
        If *modelName* is not a known model, *parameter* is not a known
        parameter, or the requested combination is not available.

    Examples
    --------
    >>> weathervarInfo('ICON-CH2', 't2m')
    WeatherVarInfo(suffix='t2m', shortname='T_2M')
    """
    if modelName not in _ALLOWED_MODELS:
        raise ValueError(
            f"Unknown model '{modelName}'. "
            f"Supported models are: {', '.join(sorted(_ALLOWED_MODELS))}"
        )

    if parameter not in _PARAMETERS:
        raise ValueError(
            f"Unknown parameter '{parameter}'. "
            f"Supported parameters are: {', '.join(sorted(_PARAMETERS))}"
        )

    model_entry = _PARAM_INFO[parameter].get(modelName)
    if model_entry is None:
        raise ValueError(
            f"Parameter '{parameter}' is not available for model '{modelName}'."
        )

    return WeatherVarInfo(**model_entry)


def crop_domain(hc, region=None):
    """Crop a forecast DataArray to a named geographic region.

    Selects a latitude/longitude sub-domain from *hc* based on the
    requested *region*.  The region can be the full model domain, the
    Switzerland-centric domain, or one of the predefined named regions.

    Parameters
    ----------
    hc : xarray.DataArray
        Forecast DataArray with ``latitude`` and ``longitude`` coordinates
        and ``modelName`` / ``modelType`` attributes.
    region : str, optional
        Region identifier.  Accepted values:

        * ``'whole-domain'`` - full available model domain.
        * ``'ch-domain'`` - Switzerland-centric domain.
        * Any key defined in ``_REGIONS`` (e.g. ``'leman'``).

        If ``None``, the data is returned unchanged.

    Returns
    -------
    xarray.DataArray
        The spatially cropped DataArray.

    Raises
    ------
    ValueError
        If *region* is not recognised.
    """
    if region is None:
        return hc

    model_name = hc.attrs['modelName']
    model_type = hc.attrs['modelType']

    if region == 'whole-domain':
        bounds = _NWP_AVAILABLE_DOMAIN[model_name][model_type]
    elif region == 'ch-domain':
        bounds = _NWP_CH_DOMAIN[model_name][model_type]
    elif region in _REGIONS:
        bounds = _REGIONS[region]
    else:
        valid = ['whole-domain', 'ch-domain'] + list(_REGIONS)
        raise ValueError(
            f"Unknown region '{region}'. "
            f"Supported regions are: {', '.join(valid)}"
        )

    return hc.sel(
        latitude=slice(bounds['lat_max'], bounds['lat_min']),
        longitude=slice(bounds['lon_min'], bounds['lon_max']),
    )


def _validate_model_and_type(modelName, modelType):
    """Validate that a model name / model type combination is supported.

    Checks *modelName* against the set of known NWP models and
    *modelType* against the forecast types available for that model.

    Parameters
    ----------
    modelName : str
        Name of the NWP model (e.g. ``'ICON-CH1'``, ``'ECMWF'``).
    modelType : str
        Forecast type, typically ``'HRES'`` (deterministic) or
        ``'ENS'`` (ensemble).

    Returns
    -------
    tuple of (str, str)
        The validated ``(modelName, modelType)`` pair, unchanged.

    Raises
    ------
    ValueError
        If *modelName* is not a supported model, or *modelType* is not
        a valid type for the given model.
    """
    ALLOWED_MODELS = {
        'ECMWF': ['ENS', 'HRES'],
        'ICON-EU': ['ENS', 'HRES'],
        'ICON-D2': ['ENS', 'HRES'],
        'ICON-CH1': ['ENS', 'HRES'],
        'ICON-CH2': ['ENS', 'HRES']
    }

    if modelName not in ALLOWED_MODELS:
        raise ValueError(f"Model '{modelName}' is not supported. "
                        f"Supported models are: {', '.join(ALLOWED_MODELS.keys())}")

    if modelType not in ALLOWED_MODELS[modelName]:
        raise ValueError(f"Model type '{modelType}' is not supported for model '{modelName}'. "
                        f"Supported types are: {', '.join(ALLOWED_MODELS[modelName])}")

    return modelName, modelType


def _event_probability(forecasts, thresholds, exceeds):
    """Compute the joint event probability across ensemble members.

    For each variable, checks whether the ensemble member forecasts exceed
    (or fall below) the corresponding threshold.  The joint event is
    considered to occur for an ensemble member only when *all* individual
    conditions are satisfied simultaneously.  The returned probability is
    the fraction of ensemble members for which the joint event occurs.

    Parameters
    ----------
    forecasts : numpy.ndarray
        Array of shape ``(n_variables, n_members)`` containing the forecast
        values for each variable and ensemble member at a single grid point.
    thresholds : array-like
        Sequence of length ``n_variables`` with the threshold value for each
        variable.
    exceeds : array-like of bool
        Sequence of length ``n_variables``.  If ``True``, the condition for
        the corresponding variable is *forecast > threshold*; if ``False``,
        it is *forecast < threshold*.

    Returns
    -------
    float
        Joint event probability in the range [0, 1].
    """
    occurrences = []
    for idx in range(forecasts.shape[0]):
        if exceeds[idx]:
            occurrences.append(forecasts[idx] > thresholds[idx])
        else:
            occurrences.append(forecasts[idx] < thresholds[idx])

    event_occurences = np.sum(np.stack(occurrences), 0)
    event_proba = np.sum(event_occurences == len(forecasts)) / len(event_occurences)

    return event_proba


def probability_grid(da_list, thresholds, exceeds, output_grid_name=None, output_grid_description=None):
    """Compute a gridded joint event probability from ensemble forecast fields.

    Given one or more ensemble ``xarray.DataArray`` fields, this function
    calculates, at every grid point, the fraction of ensemble members for
    which **all** specified conditions are met simultaneously (joint event).

    Parameters
    ----------
    da_list : list of xarray.DataArray
        List of ensemble forecast DataArrays for different meteorological parameters,
        each with dimensions ``(member, time, latitude, longitude)``.
        All arrays must share the same spatial grid and number of ensemble members.
    thresholds : array-like
        Threshold value for each meteorological parameter (same length as *da_list*).
    exceeds : array-like of bool
        For each variable, ``True`` means the event condition is
        *forecast > threshold*; ``False`` means *forecast < threshold*.
    output_grid_name : str, optional
        Name assigned to the resulting DataArray.  When set to ``'snow'``,
        specialised snow-probability metadata is added.
    output_grid_description : str, optional
        Custom description stored in the ``paramDescription`` attribute of
        the output.  Ignored when *output_grid_name* is ``'snow'``.

    Returns
    -------
    xarray.DataArray
        2-D DataArray with dimensions ``(latitude, longitude)`` containing
        the joint event probability (in [0, 1]) at each grid point. The array
        carries metadata attributes inherited from the input fields, with
        ``fcstType`` set to ``'probability'``.
    """
    multiarray = np.stack(da_list, axis=0)
    proba_array = np.zeros_like(multiarray[0,0,:,:,:]) # parameter, mem, lead_time, latitude, longitude
    for lt in range(multiarray.shape[2]):
        for lat in range(multiarray.shape[3]):
            for lon in range(multiarray.shape[4]):
                proba_array[lt,lat,lon] = _event_probability(multiarray[:,:,lt,lat,lon], thresholds, exceeds)

    print(proba_array.shape)
    proba_da = xr.DataArray(
        proba_array,
        dims=['lead_time', 'latitude', 'longitude'],
        coords=dict(
            lead_time= da_list[0].coords['lead_time'].data,
            latitude= da_list[0].coords['latitude'].data,
            longitude= da_list[0].coords['longitude'].data,
            valid_time= ('lead_time', da_list[0].coords['valid_time'].data)
        ),
        attrs=da_list[0].attrs
    )
    proba_da.name = output_grid_name

    proba_da.attrs['modelName'] = da_list[0].modelName
    proba_da.attrs['modelType'] = da_list[0].modelType
    proba_da.attrs['fcstType'] = 'probability'
    proba_da.attrs['units'] = None
    proba_da.coords['latitude'].attrs = da_list[0].coords['latitude'].attrs

    if output_grid_name == 'snow':
        proba_da.attrs['paramDescription'] = f"probability of snow (ppn > {thresholds[0]} mm and t2m < {thresholds[1]}°C)"
        proba_da.attrs['aggregDescription'] = f"over last {proba_da.fcstFrame.seconds / 3600:.0f} hours"
        proba_da.attrs['eventDescription'] = ''
    else:
        if output_grid_description is not None:
            proba_da.attrs['paramDescription'] = output_grid_description
            proba_da.attrs['eventDescription'] = ''
        else:
            if len(da_list) == 1:
                proba_da.attrs['paramDescription'] = da_list[0].paramDescription
                exceeds_str = 'exceeding' if exceeds[0] is True else 'not exceeding'
                proba_da.attrs['eventDescription'] = f"probability of {exceeds_str} {thresholds[0]} {da_list[0].units}"
            else:
                proba_da.attrs['eventDescription'] = ''

    return proba_da


def define_regular_grid(xmin, xmax, ymin, ymax, nx, ny):
    """Define a regular latitude-longitude grid for regridding.

    Creates a :class:`RegularGrid` in the EPSG:4326 (WGS 84) coordinate
    reference system, spanning the specified bounding box with the given
    number of grid points.

    Parameters
    ----------
    xmin : float
        Minimum longitude of the grid domain (degrees East).
    xmax : float
        Maximum longitude of the grid domain (degrees East).
    ymin : float
        Minimum latitude of the grid domain (degrees North).
    ymax : float
        Maximum latitude of the grid domain (degrees North).
    nx : int
        Number of grid points in the longitudinal (x) direction.
    ny : int
        Number of grid points in the latitudinal (y) direction.

    Returns
    -------
    regrid.RegularGrid
        A regular grid object that can be passed to regridding operators.

    Examples
    --------
    >>> grid = define_regular_grid(5.3, 11.0, 45.5, 48.1, 100, 50)
    """

    reg_grid = regrid.RegularGrid(
        CRS.from_string("epsg:4326"), nx, ny, xmin, xmax, ymin, ymax
    )

    return reg_grid


def get_ogd_icon(modelName, parameter, lead_times, target_grid, perturbed=False):
    """Retrieve ICON forecast data from the OGD API and regrid it.

    Downloads NWP (Numerical Weather Prediction) data for the requested
    ICON model from the MeteoSwiss Open Government Data API, regrids it
    onto the supplied regular latitude-longitude grid, and returns it as
    an :class:`xarray.DataArray` with standardised coordinates and
    metadata.

    Parameters
    ----------
    modelName : str
        Name of the ICON model to query. Accepted values are
        ``"ICON-CH1"`` and ``"ICON-CH2"``.
    parameter : str
        GRIB short name of the weather variable to retrieve
        (e.g., ``"T_2M"``, ``"TOT_PREC"``).
    lead_times : list of int
        Forecast lead times in hours (e.g., ``[0, 1, 2, 3]``).
    target_grid : regrid.RegularGrid
        Regular grid onto which the native ICON data is remapped
        (see :func:`define_regular_grid`).
    perturbed : bool, optional
        If ``True``, request the ensemble (ENS) forecast; if ``False``
        (default), request the deterministic (HRES) forecast.

    Returns
    -------
    xarray.DataArray
        Regridded forecast field with dimensions ``(mem, lead_time,
        latitude, longitude)`` and attributes ``modelName``,
        ``modelType``, ``units``, and ``long_name``.

    Raises
    ------
    ValueError
        If *modelName* is not ``"ICON-CH1"`` or ``"ICON-CH2"``.

    Examples
    --------
    >>> grid = define_regular_grid(5.8, 10.6, 45.7, 47.9, 950, 500)
    >>> da = get_ogd_icon("ICON-CH1", "T_2M", [0, 6, 12], grid)
    """

    iso8601_prefix = "P0DT"
    lead_times_iso8601 = [iso8601_prefix + str(lt) + 'H' for lt in lead_times]

    if perturbed:
        modelType = 'ENS'
    else:
        modelType = 'HRES'

    if modelName == 'ICON-CH1':
        coll_name = "ogd-forecasting-icon-ch1"
    elif modelName == 'ICON-CH2':
        coll_name = "ogd-forecasting-icon-ch2"
    else:
        raise ValueError('Bad value for argument "modelName" !')

    print("Download NWP data in native grid...")
    req = ogd_api.Request(
        collection=coll_name,
        variable=parameter,
        ref_time="latest",
        perturbed=perturbed,
        lead_time=lead_times_iso8601,
    )

    ## Download data from OGD API:
    nwp_data = ogd_api.get_from_ogd(req)
    ## Regrid data onto a regular lat/lon grid:
    print("Regrid data onto a regular lat/lon grid...")
    hc = regrid.iconremap(nwp_data, target_grid)

    ## Round to 2 digits:
    #hc = hc.round(2)

    # Squeeze the 'z' and 'ref_time' dimension if they exist:
    dims_to_squeeze = [dim for dim in ['z', 'ref_time'] if dim in hc.dims]
    if dims_to_squeeze:
        hc = hc.squeeze(dims_to_squeeze)

    # Rename some coordinates:
    hc = hc.rename({
        'eps': 'mem',
        'x': 'longitude',
        'y': 'latitude',
        'lat': 'latitude_mesh',
        'lon': 'longitude_mesh',
        'ref_time': 'run_time'
    })

    hc = hc.assign_coords(longitude=('longitude', hc.coords['longitude_mesh'][0, :].values))
    hc = hc.assign_coords(latitude=('latitude', hc.coords['latitude_mesh'][:, 0].values))

    # Add some attributes:
    hc.attrs['modelName'] = modelName
    hc.attrs['modelType'] = modelType
    hc.attrs['units'] = hc.parameter['units']
    hc.attrs['long_name'] = hc.parameter['name']

    return hc


def checkLatestMrun(modelName, modelType, timerun=True):
    """Return the latest available model run on AWS S3.

    Lists all forecast files stored under
    ``s3://meteadvice-meteodata/forecasts/nwps/<modelName>/<modelType>/``
    and returns the most recent model-run timestamp.

    Parameters
    ----------
    modelName : str
        NWP model name.  Supported values are ``'ECMWF'``,
        ``'ICON-EU'``, and ``'ICON-D2'``.
    modelType : str
        Forecast type: ``'ENS'`` or ``'HRES'``.
    timerun : bool, optional
        If ``True`` (default), parse the full date **and** hour from
        the file name.  If ``False``, parse the date only (hour is
        dropped).

    Returns
    -------
    datetime.datetime or None
        Timezone-aware (UTC) datetime of the latest model run, or
        ``None`` if no files are found for the given model/type.

    Raises
    ------
    ValueError
        If *modelName* or *modelType* is not in the set of supported
        values.

    Examples
    --------
    >>> latest = checkLatestMrun('ECMWF', 'HRES')
    >>> print(latest)
    2026-02-27 00:00:00+00:00

    >>> checkLatestMrun('ICON-EU', 'ENS', timerun=False)
    datetime.datetime(2026, 2, 27, 0, 0, tzinfo=datetime.timezone.utc)
    """

    if modelName not in ['ECMWF', 'ICON-EU', 'ICON-D2']:
        raise ValueError('Not allowed value for argument "modelName" !')

    if modelType not in ['ENS', 'HRES']:
        raise ValueError('Not allowed value for argument "modelType" !')

    s3 = boto3.resource('s3')
    bucket_name = 'meteadvice-meteodata'
    prefix = 'forecasts/nwps/' + modelName + '/' + modelType + '/'
    bucket = s3.Bucket(bucket_name)
    allRuns = []
    for file in bucket.objects.filter(Prefix=prefix):
        filename = file.key.rsplit('/', 1)[1]
        if filename != '':
            mrunstr=filename.rsplit('.', 1)[0].rsplit('_')[1]
            if timerun:
                mrun=dt.datetime.strptime(mrunstr,'%Y%m%d%H%M')
            else:
                mrun=dt.datetime.strptime(mrunstr[0:-4],'%Y%m%d')
            allRuns.append(mrun)

    if len(allRuns) > 0:
        latestRun = max(allRuns).replace(tzinfo=dt.timezone.utc)
    else:
        print(f'No data available for model {modelName} {modelType}')
        latestRun = None

    return latestRun


def fetchAWSs3(localpath, bucketname, remotepath, filename):
    """Download a file from an AWS S3 bucket to a local directory.

    If the file already exists locally, the download is skipped.
    Requires the ``boto3`` and ``botocore`` packages as well as valid
    AWS credentials accessible to the default ``boto3`` credential chain.

    Parameters
    ----------
    localpath : str
        Path to the local directory where the file will be saved.
    bucketname : str
        Name of the AWS S3 bucket (e.g. ``"my-nwp-bucket"``).
    remotepath : str
        Key prefix (directory path) inside the S3 bucket.  The full
        object key is built as ``remotepath + filename``.
    filename : str
        Name of the file to download.

    Returns
    -------
    None

    Raises
    ------
    botocore.exceptions.ClientError
        Re-raised for any S3 error **other than** a 404 (object not
        found).  A 404 is caught and reported via ``print``.
    """
    path2localfile = os.path.join(localpath, filename)
    ishere = os.path.isfile(path2localfile)
    if not ishere:
        print('Fetching NWP data from AWS S3...')
        os.makedirs(localpath, exist_ok=True)
        path2remotefile = remotepath + filename
        s3_client = boto3.client('s3')
        try:
            s3_client.download_file(bucketname, path2remotefile, path2localfile)
            print('fetched file: ' + filename)
        except botocore.exceptions.ClientError as e:
            if e.response['Error']['Code'] == "404":
                print("The requested remote s3 object (file) does not exist.")
            else:
                raise
    else:
        print('NWP data already present locally')

    return None


def _parse_mrun(mrun):
    """Normalise *mrun* to a UTC-aware datetime and its string form.

    Parameters
    ----------
    mrun : str or datetime.datetime
        Model-run time.  A string must use the format ``"%Y%m%d%H00"``.

    Returns
    -------
    tuple of (datetime.datetime, str)
        A UTC-aware datetime and its ``"%Y%m%d%H00"`` string
        representation.

    Raises
    ------
    TypeError
        If *mrun* is neither a string nor a datetime object.
    """
    if isinstance(mrun, dt.datetime):
        mrun_string = mrun.strftime('%Y%m%d%H00')
        mrun = mrun.replace(tzinfo=dt.timezone.utc)
    elif isinstance(mrun, str):
        mrun_string = mrun
        mrun = dt.datetime.strptime(mrun, '%Y%m%d%H00').replace(tzinfo=dt.timezone.utc)
    else:
        raise TypeError('Argument "mrun" must be a string or a datetime object!')
    return mrun, mrun_string


def _nc_filename(model_prefix, mrun_string, param_suffix):
    """Build a NetCDF filename from its components.

    Returns
    -------
    str
        Filename of the form
        ``"<model_prefix>_<mrun_string>_<param_suffix>.nc"``.
    """
    return f"{model_prefix}_{mrun_string}_{param_suffix}.nc"


def _sanitize_attrs_for_netcdf(da):
    """Remove or stringify attributes that xarray cannot serialise to NetCDF.

    Modifies *da* in place and returns it for convenience.

    Parameters
    ----------
    da : xarray.DataArray
        The DataArray whose ``.attrs`` should be cleaned.

    Returns
    -------
    xarray.DataArray
        The same object, with problematic attributes removed or
        converted to strings.
    """
    for name in list(da.attrs):
        value = da.attrs[name]
        # Remove non-serializable earthkit objects
        if hasattr(value, '__class__') and 'earthkit' in str(type(value)):
            del da.attrs[name]
        # Convert to string if it's a complex object
        elif not isinstance(value, (str, int, float, list, tuple, bytes, type(None))):
            da.attrs[name] = str(value)
    return da


# ---------------------------------------------------------------------------
# Private back-ends for gridget()
# ---------------------------------------------------------------------------

def _gridget_aws(modelName, modelType, parameter, paramInfo, mrun=None,
                 index_by_vt=False, path2cachedata=None):
    """Fetch gridded NWP data from AWS S3.

    Called by :func:`gridget` for ECMWF, ICON-EU, and ICON-D2.
    """
    model_prefix = modelName.lower()
    paramSuffix = paramInfo.suffix
    cache_root = path2cachedata if path2cachedata is not None else '/data/meteodata/forecasts/nwps/'
    localpath = os.path.join(cache_root, modelName, modelType)

    print(f"Fetching from AWS S3 {modelName} data for parameter "
          f"{parameter} (suffix {paramSuffix})")

    if mrun is None:
        mrun = checkLatestMrun(modelName, modelType)
        print(f"Latest available run for model {modelName} is: {mrun}")
    else:
        print(f"Considering model run: {mrun}")

    mrun, mrun_string = _parse_mrun(mrun)

    bucketname = 'meteadvice-meteodata'
    remotepath = f"forecasts/nwps/{modelName}/{modelType}/"
    filename = _nc_filename(model_prefix, mrun_string, paramSuffix)
    fetchAWSs3(localpath, bucketname, remotepath, filename)

    path2localfile = os.path.join(localpath, filename)
    if not os.path.isfile(path2localfile):
        raise FileNotFoundError(
            f"File '{filename}' was not downloaded. "
            f"It likely does not exist on S3 for model {modelName} {modelType} run {mrun_string}."
        )

    # Read netCDF file and import its content into an xarray:
    ds = xr.open_dataset(path2localfile, decode_timedelta=True)
    ds = ds.transpose('mem', 'lead_time', 'latitude', 'longitude')
    hypercube = ds.get(paramInfo.shortname)
    hypercube.name = parameter

    # Add a "valid_time" coordinate:
    # Note: before saving with ds.to_netcdf in the upstream service
    # "gathering", valid_time is stored as a coordinate, but after
    # opening with xr.open_dataset it becomes a data variable.
    valid_times = [np64todt(t, tzaware=False) for t in ds.valid_time.values]
    hypercube.coords['valid_time'] = ('lead_time', valid_times)
    if index_by_vt:
        hypercube = hypercube.swap_dims({'lead_time': 'valid_time'})

    hypercube.attrs['modelName'] = modelName
    hypercube.attrs['modelType'] = modelType

    return hypercube


def _gridget_ogd(modelName, modelType, parameter, paramInfo, mrun=None,
                 leadTimes=None, path2cachedata=None):
    """Fetch gridded NWP data from the MCH OGD API.

    Called by :func:`gridget` for ICON-CH1 and ICON-CH2.
    """
    model_prefix = modelName.lower()
    paramSuffix = paramInfo.suffix
    cache_root = path2cachedata if path2cachedata is not None else '/data/meteodata/forecasts/nwps/'
    localpath = os.path.join(cache_root, modelName, modelType)

    # Try to load from local cache when mrun is specified with default lead times:
    if mrun is not None and leadTimes is None:
        mrun, mrun_string = _parse_mrun(mrun)
        filename = _nc_filename(model_prefix, mrun_string, paramSuffix)
        path2localfile = os.path.join(localpath, filename)
        print(f"Check if the following nwp data is already cached on local disk: {filename}")
        if os.path.isfile(path2localfile):
            print("Requested data is available locally, loading it...")
            return xr.open_dataarray(path2localfile)
        else:
            print(f"Nwp data for requested model run is not available locally.")

    print(f"Retrieve latest available run from MCH OpenData")
    xmin, xmax, ymin, ymax = _MODEL_DOMAIN[modelName]
    gs = _NWP_GRID_STEP[modelName][modelType]
    nx = round((xmax - xmin) / gs)
    ny = round((ymax - ymin) / gs)
    reg_grid = define_regular_grid(xmin, xmax, ymin, ymax, nx, ny)

    hypercube = get_ogd_icon(
        modelName=modelName,
        parameter=paramInfo.shortname,
        lead_times=leadTimes if leadTimes is not None else np.arange(0, _MAX_LEADTIME[modelName] + 1),
        target_grid=reg_grid,
        perturbed=(modelType == 'ENS'),
    )
    hypercube.name = parameter

    if leadTimes is None:  # save to local file only if default lead times are retrieved
        _sanitize_attrs_for_netcdf(hypercube)

        mrun_string = np64todt(
            hypercube.coords['run_time'].values, tzaware=False
        ).strftime('%Y%m%d%H00')
        print(f"Latest model run is {mrun_string}")
        filename = _nc_filename(model_prefix, mrun_string, paramSuffix)
        path2localfile = os.path.join(localpath, filename)
        print(f"Saving data to {path2localfile}")
        os.makedirs(localpath, exist_ok=True)
        hypercube.to_netcdf(path2localfile)

    return hypercube


def _apply_unit_conversion(aggr, parameter, source_units):
    """Convert units in-place on *aggr* and return the new units string."""
    if parameter == 't2m' and source_units == 'K':
        aggr = aggr - 273.15
        aggr.attrs['units'] = 'C'
    elif parameter == 'ppn':
        aggr.attrs['units'] = 'mm'
    elif parameter in ('u10m', 'v10m') and source_units in ('m s-1', 'm s**-1'):
        aggr = aggr * 3.6
        aggr.attrs['units'] = 'km h-1'
    return aggr


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def gridget(modelName, modelType, parameter, mrun=None, index_by_vt=False, leadTimes=None, squeeze_mem_dim=True, path2cachedata=None):
    """Retrieve NWP gridded forecast data and return it as an xarray DataArray.

    For ``ECMWF``, ``ICON-EU``, and ``ICON-D2`` the data is fetched from
    AWS S3 (wrapping :func:`checkLatestMrun` and :func:`fetchAWSs3`).
    For ``ICON-CH1`` and ``ICON-CH2`` the data is downloaded directly
    from the MeteoSwiss Open Government Data API via
    :func:`get_ogd_icon`.  In both cases the result is cached as a
    local NetCDF file so that subsequent calls for the same model run
    are served from disk.

    Parameters
    ----------
    modelName : str
        NWP model name.  Supported values are ``'ECMWF'``,
        ``'ICON-EU'``, ``'ICON-D2'``, ``'ICON-CH1'``, and
        ``'ICON-CH2'``.
    modelType : str
        Forecast type: ``'HRES'`` (deterministic) or ``'ENS'``
        (ensemble).
    parameter : str
        Internal (generic) parameter name (e.g. ``'t2m'``, ``'ppn'``).
        Must be a key recognised by :func:`weathervarInfo`.
    mrun : str or datetime, optional
        Model-run (initialisation) time.  A string must use the format
        ``"%Y%m%d%H00"`` (e.g. ``"2025022600"``).  If ``None``
        (default), the latest available run is determined automatically.
    index_by_vt : bool, optional
        If ``True``, swap the time dimension to valid time instead of
        lead time.  Only used for the AWS-based models.  Default is
        ``False``.
    leadTimes : array-like of int, optional
        Forecast lead times (hours) to retrieve.  Only used for
        ``ICON-CH1`` / ``ICON-CH2``.  If ``None`` (default), all
        available lead times up to the model maximum are retrieved.
    squeeze_mem_dim : bool, optional
        If ``True``, the default, squeeze the mem dimension if model is deterministic (HRES).
    path2cachedata : str, optional
        Directory under which downloaded/cached data is stored, as
        ``<path2cachedata>/<modelName>/<modelType>/``.  Accepts relative
        paths (e.g. ``"data"`` for a ``data`` subfolder of the current
        working directory, or ``"."`` for the current working directory
        itself) as well as absolute paths.  If ``None`` (default), the
        default location ``/data/meteodata/forecasts/nwps/`` is
        used.

    Returns
    -------
    xarray.DataArray
        Gridded forecast field.  For ensemble runs (``modelType='ENS'``)
        the dimensions are ``(mem, lead_time, latitude, longitude)``;
        for deterministic runs (``modelType='HRES'``) the ``mem``
        dimension is squeezed so the dimensions are
        ``(lead_time, latitude, longitude)``.

    Raises
    ------
    ValueError
        If *modelName* or *modelType* is not supported (see
        :func:`_validate_model_and_type`), or if *parameter* is not
        available for the requested model.
    TypeError
        If *mrun* is neither a string nor a datetime object.
    """
    modelName, modelType = _validate_model_and_type(modelName, modelType)
    paramInfo = weathervarInfo(modelName, parameter)

    if modelName in ('ECMWF', 'ICON-EU', 'ICON-D2'):
        hc = _gridget_aws(modelName, modelType, parameter, paramInfo,
                              mrun=mrun, index_by_vt=index_by_vt, path2cachedata=path2cachedata)
    else:
        hc = _gridget_ogd(modelName, modelType, parameter, paramInfo,
                              mrun=mrun, leadTimes=leadTimes, path2cachedata=path2cachedata)

    if squeeze_mem_dim and modelType == 'HRES' and 'mem' in hc.dims:
        hc = hc.squeeze('mem')

    hc = _apply_unit_conversion(hc, parameter, hc.units)

    # attach metadata
    mrun = np64todt(hc.coords['run_time'].data)
    param_meta = _WEATHER_PARAMETERS.get(parameter, {})

    hc.name = parameter
    hc.attrs.update({
        #'fcstFrame':         dt.timedelta(hours=fcstFrame) if fcstFrame is not None else dt.timedelta(0),
        'modelrun':          mrun,
        # 'modelName':         hc.modelName,
        # 'modelType':         hc.modelType,
        'paramType':         param_meta.get('type', 'unknown'),
        'paramDescription':  param_meta.get('longName', parameter),
        'aggregDescription': param_meta.get('temporalAggregation', 'unknown'),
        'fcstType':          ('all_members' if hc.modelType == 'ENS' else 'deterministic')
    })

    return hc


def _extract_run_time(hc):
    """Return the model run time from *hc* as a :class:`datetime.datetime`."""
    raw = hc.coords['run_time'].values
    try:
        return raw.item().to_pydatetime()
    except AttributeError:
        return np64todt(raw)


# Supported aggregation functions for instantaneous parameters
_AGGREGATION_FUNCS = {
    'min':  lambda da: da.min(dim='lead_time'),
    'max':  lambda da: da.max(dim='lead_time'),
    'mean': lambda da: da.mean(dim='lead_time'),
}


# ---------------------------------------------------------------------------
# Private back-ends for aggregate_grid()
# ---------------------------------------------------------------------------

def _aggregate_integrated(hc, lt, fcstFrame):
    """Aggregate an integrated (accumulated) parameter by differencing."""
    lt_td = dt.timedelta(hours=lt)

    if fcstFrame is None:
        idx_current = np.where(hc.coords['lead_time'] == np.timedelta64(lt, 'h'))[0][0]
        sl_beg = hc.isel(lead_time=idx_current - 1)
        sl_end = hc.sel(lead_time=lt_td)
        fcstFrame = (sl_end.coords['lead_time'].item() - sl_beg.coords['lead_time'].item()) / (3600 * 1e9)
        return sl_end - sl_beg, fcstFrame

    if lt == fcstFrame:
        return hc.sel(lead_time=lt_td), fcstFrame

    sl_beg = hc.sel(lead_time=lt_td - dt.timedelta(hours=fcstFrame))
    sl_end = hc.sel(lead_time=lt_td)
    return sl_end - sl_beg, fcstFrame


def _aggregate_instant(hc, lt, fcstFrame, aggregType):
    """Aggregate an instantaneous parameter over *fcstFrame* hours."""
    lt_td = dt.timedelta(hours=lt)

    if fcstFrame is None:
        return hc.sel(lead_time=lt_td)

    if aggregType is None:
        raise RuntimeError('Argument "aggregType" must be provided for this parameter!')

    if aggregType not in _AGGREGATION_FUNCS:
        raise RuntimeError(f'Aggregation type "{aggregType}" not supported '
                           f'(choose from {list(_AGGREGATION_FUNCS)})')

    sc = hc.sel(lead_time=slice(lt_td - dt.timedelta(hours=fcstFrame), lt_td))
    return _AGGREGATION_FUNCS[aggregType](sc)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def aggregate_grid(hc, lt=0, vt=None, fcstFrame=None, aggregType=None):
    """Select and optionally aggregate a forecast field for a single lead time.

    Parameters
    ----------
    hc : xarray.DataArray
        Forecast data with at least a ``lead_time`` dimension.
    lt : int, optional
        Lead time in hours (default 0).
    vt : datetime, optional
        Valid time; if given it overrides *lt*.
    fcstFrame : int or None, optional
        Duration in hours over which the data is aggregated.
    aggregType : {'min', 'max', 'mean'} or None, optional
        Aggregation method for instantaneous parameters.
    """
    mrun = _extract_run_time(hc)

    # valid time overrides explicit lead time
    if vt is not None:
        lt = get_lt_from_vt(vt, mrun)
        print(f"requested lead time (in hours) is: {lt}")

    # validate lead time against model maximum
    max_lt = _MAX_LEADTIME.get(hc.modelName)
    if max_lt is not None and lt > max_lt:
        raise ValueError(
            f"Maximum lead time for model {hc.modelName} is {max_lt} hours ahead!"
        )

    parameter = hc.name

    # compute the aggregated / selected field
    if parameter in _INTEGRATED_PARAMS:
        if aggregType is not None and aggregType != 'sum':
            print(f"Warning: ignoring aggregType={aggregType} as cumulated parameter (aggregType='sum')")
        aggregType = 'sum'
        aggr, fcstFrame = _aggregate_integrated(hc, lt, fcstFrame)
    else:
        aggr = _aggregate_instant(hc, lt, fcstFrame, aggregType)

    # attach metadata
    mrun = np64todt(aggr.coords['run_time'].data)
    param_meta = _WEATHER_PARAMETERS.get(parameter, {})

    aggr.name = parameter
    aggr.attrs.update({
        'fcstFrame':         dt.timedelta(hours=fcstFrame) if fcstFrame is not None else dt.timedelta(0),
        'modelrun':          mrun,
        'modelName':         hc.modelName,
        'modelType':         hc.modelType,
        'paramType':         param_meta.get('type', 'unknown'),
        'paramDescription':  param_meta.get('longName', parameter),
        'aggregDescription': (f"{aggregType} over last {fcstFrame:0.0f} hours"
                              if fcstFrame is not None else None),
        'fcstType':          ('all_members' if hc.modelType == 'ENS' else 'deterministic')
    })
    if 'units' not in aggr.attrs:
        aggr.attrs['units'] = hc.units

    return aggr


def compute_ensemble_quantile(da, q_value):
    """Reduce ensemble members to a single quantile field.

    Parameters
    ----------
    da : xarray.DataArray
        Data with a ``mem`` (ensemble member) dimension, typically the
        output of :func:`aggregate_grid`.
    q_value : float
        Quantile probability in the range [0, 1].

    Returns
    -------
    xarray.DataArray
        The quantile field with the ``mem`` dimension collapsed.
        The attributes ``fcstType`` and ``fcstQuantile`` are set
        on the result.
    """
    quantile_da = da.quantile(q_value, dim='mem', keep_attrs=True)
    quantile_da.attrs['fcstType'] = 'quantile'
    quantile_da.attrs['fcstQuantile'] = q_value
    return quantile_da


def aggregate_hc(hc, leadTimes, fcstFrame, **kwargs):
    """Aggregate a forecast field over multiple lead times.

    Wraps :func:`aggregate_grid` and concatenates the results along a
    new ``lead_time`` dimension.  A ``valid_time`` coordinate is added
    automatically.

    Parameters
    ----------
    hc : xarray.DataArray
        Forecast data with at least a ``lead_time`` dimension.
    leadTimes : array-like of int
        Lead times in hours to aggregate over.
    fcstFrame : int or None
        Duration in hours of the aggregation window forwarded to
        :func:`aggregate_grid`.
    **kwargs
        Additional keyword arguments forwarded to
        :func:`aggregate_grid` (e.g. ``aggregType``).

    Returns
    -------
    xarray.DataArray
        Concatenated result with dimensions
        ``(lead_time, latitude, longitude)`` — plus ``mem`` first
        when the model type is ensemble.
    """
    if len(leadTimes) == 0:
        raise ValueError("leadTimes must not be empty")

    aggr_all = [
        aggregate_grid(hc, lt=int(lt), fcstFrame=fcstFrame, **kwargs)
        for lt in leadTimes
    ]

    lt_arr = np.array(leadTimes, dtype='timedelta64[h]')
    # drops remaining coords 'lead_time' which occurs if aggr is obtained from hc.sel
    # (otherwise aggr is obtained from a difference of two slices and thus with no lead_time)
    # if not all da have the coords 'lead_time' present, an error occurs
    aggr_all = [da.drop_vars('lead_time', errors='ignore') for da in aggr_all]
    concatenated = xr.concat(
        aggr_all,
        dim=xr.Variable('lead_time', lt_arr),
    )

    # add valid-time coordinate
    mrun = hc.coords['run_time'].values
    concatenated = concatenated.assign_coords(
        valid_time=('lead_time', mrun + lt_arr),
    )

    # reorder dimensions – include 'mem' only for ensemble data
    if 'mem' in concatenated.dims:
        concatenated = concatenated.transpose('mem', 'lead_time', 'latitude', 'longitude')
    else:
        concatenated = concatenated.transpose('lead_time', 'latitude', 'longitude')

    return concatenated


# ---------------------------------------------------------------------------
# Spatial interpolation
# ---------------------------------------------------------------------------

def getRelief(modelName, modelType, mrun=None):
    """Download and import a NWP model orography into an xarray DataArray.

    Parameters
    ----------
    modelName : str
        NWP model name (``'ICON-EU'`` or ``'ICON-D2'``).
    modelType : str
        Forecast type (``'ENS'`` or ``'HRES'``).
    mrun : str or datetime, optional
        Model-run time as a ``'%Y%m%d%H00'`` string or a datetime object.
        If ``None`` (default), the latest available model run is retrieved.

    Returns
    -------
    xarray.DataArray
        2-D DataArray with ``latitude`` / ``longitude`` coordinates
        containing the model surface elevation (HSURF).

    Raises
    ------
    TypeError
        If *mrun* is neither a string nor a datetime object.
    ValueError
        If *modelName* is not a supported ICON model.
    """
    if mrun is None:
        mrun = checkLatestMrun(modelName, modelType)

    mrun, mrun_string = _parse_mrun(mrun)

    localpath = '/data/meteodata/forecasts/nwps/' + modelName + '/' + modelType + '/'
    bucketname = 'meteadvice-meteodata'
    remotepath = 'forecasts/nwps/' + modelName + '/' + modelType + '/'

    model_prefix = modelName.lower()  # e.g. 'icon-eu', 'icon-d2'
    if modelName not in ('ICON-EU', 'ICON-D2'):
        raise ValueError(
            f"Model '{modelName}' is not supported by getRelief. "
            f"Supported models are: ICON-EU, ICON-D2"
        )

    filename = f'{model_prefix}_{mrun_string}_hsurf.nc'

    fetchAWSs3(localpath, bucketname, remotepath, filename)

    ds = xr.open_dataset(localpath + filename)
    tmp = ds.get('h')
    lons = tmp.coords['longitude'].values
    lats = tmp.coords['latitude'].values

    # Recreate a DataArray to ensure proper indexing later:
    da = xr.DataArray(tmp.values, coords=[('latitude', lats), ('longitude', lons)])
    da.name = 'model_relief'
    da.attrs = tmp.attrs
    da.attrs['run_time'] = mrun
    da.attrs['modelName'] = modelName
    da.attrs['modelType'] = modelType

    return da


def _build_locations_info(locations, lat=None, lon=None, height=None):
    """Build a DataFrame of location metadata.

    If *lat*, *lon*, and *height* are all provided they are used directly.
    Otherwise the locations are looked up in the SMN station catalogue via
    ``gbm.get_stations_info``.

    Parameters
    ----------
    locations : list of str
        Site abbreviations (e.g. ``['GVE', 'PAY', 'SIO']``).
    lat, lon : array-like or None
        Latitudes / longitudes for the sites.
    height : array-like or None
        Heights (m a.s.l.) for the sites.

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns ``site_abbr``, ``lat``, ``lon`` and
        (when available) ``height``, ``site_name``.
    """
    if lat is not None and lon is not None and height is not None:
        return pd.DataFrame({
            'site_abbr': locations,
            'height': height,
            'lon': lon,
            'lat': lat,
        })

    smn_info = gbm.get_stations_info(network='smn')
    info = smn_info.loc[smn_info.station_abbr.isin(locations)]
    return info[
        ['station_abbr', 'station_name', 'station_height_masl',
         'station_coordinates_wgs84_lon', 'station_coordinates_wgs84_lat']
    ].rename(columns={
        'station_abbr': 'site_abbr',
        'station_name': 'site_name',
        'station_height_masl': 'height',
        'station_coordinates_wgs84_lon': 'lon',
        'station_coordinates_wgs84_lat': 'lat',
    })


def _find_nearest_grid_index(grid_coords, value):
    """Return the index of the nearest grid coordinate <= *value*.

    Parameters
    ----------
    grid_coords : numpy.ndarray
        Sorted 1-D array of grid coordinate values.
    value : float
        Target coordinate.

    Returns
    -------
    int
        Index into *grid_coords*.
    """
    return int(np.sum(grid_coords <= value)) - 1


def _attach_point_metadata(pntfcsts, hc, mrun, model_name, model_type, interpol_method):
    """Attach common metadata to an interpolated point-forecast DataArray.

    Parameters
    ----------
    pntfcsts : xarray.DataArray
        The point-forecast array to annotate (modified in-place).
    hc : xarray.DataArray
        The source gridded forecast (used for attribute look-up).
    mrun : datetime.datetime
        Model-run time (UTC-aware).
    model_name, model_type : str
        Model identifiers.
    interpol_method : str
        Interpolation method name stored as metadata.

    Returns
    -------
    xarray.DataArray
        The annotated *pntfcsts* (same object).
    """
    pntfcsts.coords['valid_time'] = ('lead_time', hc.coords['valid_time'].values)
    pntfcsts.coords['fcstFrame'] = hc.attrs['fcstFrame']
    pntfcsts.coords['run_time'] = mrun
    pntfcsts.attrs['aggregDescription'] = hc.attrs['aggregDescription']
    pntfcsts.attrs['interpol_method'] = interpol_method
    pntfcsts.attrs['modelName'] = model_name
    pntfcsts.attrs['modelType'] = model_type
    pntfcsts.attrs['paramDescription'] = hc.attrs['paramDescription']
    pntfcsts.name = hc.name
    return pntfcsts


def space_interpolate(hc, locations=None, lat=None, lon=None, height=None,
                      interpolMethod=None, nhdsize=None, flatten_nhood=True):
    """Spatially interpolate gridded NWP data to a set of point locations.

    Parameters
    ----------
    hc : xarray.DataArray
        Gridded forecast with dimensions
        ``(mem, lead_time, latitude, longitude)`` and model metadata
        attributes (``modelName``, ``modelType``, …).
    locations : list of str
        Site abbreviations (e.g. ``['GVE', 'PAY', 'SIO']``).
    lat, lon, height : array-like, optional
        Coordinates for the sites.  If not provided, the SMN station
        catalogue is queried via ``gbm.get_stations_info``.
    interpolMethod : {'linear', 'nearest', 'nhood', 'sounding'}
        Spatial interpolation method.
    nhdsize : int, optional
        Half-size of the neighbourhood box (required for ``'nhood'`` and
        ``'sounding'``).
    flatten_nhood : bool, default ``True``
        Only used when *interpolMethod* is ``'nhood'``.  If ``True``, the
        extracted neighbourhood is flattened and all grid-point times member
        values are concatenated along the ``mem`` dimension.  If ``False``,
        a dictionary of DataArrays (one per location, preserving the 2-D
        spatial box) is returned instead.

    Returns
    -------
    xarray.DataArray or dict of xarray.DataArray
        If *interpolMethod* is ``'nhood'`` **and** *flatten_nhood* is
        ``False``, a dictionary keyed by location abbreviation is
        returned.  In all other cases a single DataArray with an
        additional ``site`` dimension is returned.

    Raises
    ------
    RuntimeError
        If required arguments are missing or *interpolMethod* is unknown.
    """
    _VALID_METHODS = frozenset({'linear', 'nearest', 'nhood', 'sounding'})
    _MODELS_WITH_SOUNDING_AVAILABLE = frozenset({'ICON-CH1', 'ICON-CH2', 'ECMWF'})
    if interpolMethod not in _VALID_METHODS:
        raise RuntimeError(
            f"Interpolation method '{interpolMethod}' is not available. "
            f"Supported methods: {', '.join(sorted(_VALID_METHODS))}"
        )

    if interpolMethod in ('nhood', 'sounding') and nhdsize is None:
        raise RuntimeError(
            f'Argument "nhdsize" must be provided for interpolation method "{interpolMethod}".'
        )

    mrun = np64todt(hc.coords['run_time'].values)
    model_name = hc.attrs['modelName']
    model_type = hc.attrs['modelType']

    # Sounding not yet available for ICON-CH* (no model relief)
    if model_name in _MODELS_WITH_SOUNDING_AVAILABLE and interpolMethod == 'sounding':
        print(
            f"Interpolation method 'sounding' is not available for {model_name}; "
            "falling back to 'linear'."
        )
        interpolMethod = 'linear'

    locations_info = _build_locations_info(locations, lat, lon, height)

    # ------------------------------------------------------------------
    # linear / nearest  –  xarray built-in interpolation
    # ------------------------------------------------------------------
    if interpolMethod in ('linear', 'nearest'):
        site_abbrs = locations_info['site_abbr'].values.astype(str)
        lats = xr.DataArray(locations_info['lat'].values, dims='site',
                            coords={'site': site_abbrs})
        lons = xr.DataArray(locations_info['lon'].values, dims='site',
                            coords={'site': site_abbrs})
        pntfcsts = hc.interp(latitude=lats, longitude=lons,
                             method=interpolMethod)
        pntfcsts = pntfcsts.transpose('site', 'lead_time', 'mem')
        pntfcsts.coords['run_time'] = mrun
        return pntfcsts

    # ------------------------------------------------------------------
    # nhood  –  neighbourhood extraction
    # ------------------------------------------------------------------
    if interpolMethod == 'nhood':
        grid_lons = hc.coords['longitude'].values
        grid_lats = hc.coords['latitude'].values

        if flatten_nhood:
            pntfcsts_list = []
        else:
            pntfcsts = {}

        for loc in locations:
            loc_info = locations_info.loc[locations_info.site_abbr == loc]
            loc_lat = loc_info['lat'].item()
            loc_lon = loc_info['lon'].item()

            idx_lon = _find_nearest_grid_index(grid_lons, loc_lon)
            idx_lat = _find_nearest_grid_index(grid_lats, loc_lat)

            fcstbox = hc.isel(
                latitude=slice(idx_lat - nhdsize + 1, idx_lat + nhdsize + 1),
                longitude=slice(idx_lon - nhdsize + 1, idx_lon + nhdsize + 1),
            )

            if flatten_nhood:
                n_flat = (2 * nhdsize) ** 2 * fcstbox.sizes['mem']
                fcst_tmp = np.empty((fcstbox.sizes['lead_time'], n_flat))
                for lt in range(fcst_tmp.shape[0]):
                    fcst_tmp[lt, :] = fcstbox[lt, :, :, :].values.flatten()

                fcst_loc = xr.DataArray(
                    fcst_tmp, dims=['lead_time', 'mem'],
                    coords={'lead_time': fcstbox.coords['lead_time'].values},
                )
                fcst_loc.coords['site'] = loc
                fcst_loc.coords['latitude'] = loc_lat
                fcst_loc.coords['longitude'] = loc_lon
                pntfcsts_list.append(fcst_loc)
            else:
                fcstbox.coords['site'] = loc
                fcstbox.coords['valid_time'] = ('lead_time', hc.coords['valid_time'].values)
                pntfcsts[loc] = fcstbox

        if not flatten_nhood:
            return pntfcsts

        pntfcsts = xr.concat(pntfcsts_list, dim='site')
        return _attach_point_metadata(pntfcsts, hc, mrun, model_name,
                                      model_type, interpolMethod)

    # ------------------------------------------------------------------
    # sounding  –  polynomial height fitting over a neighbourhood
    # ------------------------------------------------------------------
    grid_lons = hc.coords['longitude'].values
    grid_lats = hc.coords['latitude'].values

    relief = getRelief(model_name, model_type, mrun)

    pntfcsts_list = []
    for loc in locations:
        loc_info = locations_info.loc[locations_info.site_abbr == loc]
        loc_lat = loc_info['lat'].item()
        loc_lon = loc_info['lon'].item()
        loc_height = loc_info['height'].item()

        idx_lon = _find_nearest_grid_index(grid_lons, loc_lon)
        idx_lat = _find_nearest_grid_index(grid_lats, loc_lat)

        # Determine polynomial degree: linear if location is a local
        # extremum w.r.t. the four nearest grid-point heights, else cubic.
        square = relief.isel(
            latitude=slice(idx_lat, idx_lat + 2),
            longitude=slice(idx_lon, idx_lon + 2),
        )
        if np.min(square.values) < loc_height < np.max(square.values):
            deg_polyfit = 3
        else:
            deg_polyfit = 1

        fcstbox = hc.isel(
            latitude=slice(idx_lat - nhdsize + 1, idx_lat + nhdsize + 1),
            longitude=slice(idx_lon - nhdsize + 1, idx_lon + nhdsize + 1),
        )

        gp_heights = relief.isel(
            latitude=slice(idx_lat - nhdsize + 1, idx_lat + nhdsize + 1),
            longitude=slice(idx_lon - nhdsize + 1, idx_lon + nhdsize + 1),
        ).values.flatten()

        fcst_tmp = np.empty((fcstbox.sizes['lead_time'], fcstbox.sizes['mem']))
        for lt in range(fcst_tmp.shape[0]):
            for m in range(fcst_tmp.shape[1]):
                flat_fcst = fcstbox[lt, m, :, :].values.flatten()
                sounding = np.poly1d(np.polyfit(gp_heights, flat_fcst, deg=deg_polyfit))
                fcst_tmp[lt, m] = sounding(loc_height)

        fcst_loc = xr.DataArray(
            fcst_tmp, dims=['lead_time', 'mem'],
            coords={'lead_time': fcstbox.coords['lead_time'].values},
        )
        fcst_loc.coords['site'] = loc
        fcst_loc.coords['latitude'] = loc_lat
        fcst_loc.coords['longitude'] = loc_lon
        pntfcsts_list.append(fcst_loc)

    pntfcsts = xr.concat(pntfcsts_list, dim='site')
    return _attach_point_metadata(pntfcsts, hc, mrun, model_name,
                                  model_type, interpolMethod)
