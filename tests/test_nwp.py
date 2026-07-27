import datetime as dt

import numpy as np
import xarray as xr

import src.swiss_weatherdata.nwp as nwp
import src.swiss_weatherdata.nwp_maps as nwp_maps


def test_td64tohours():

    assert nwp.td64tohours(np.timedelta64(3, 'h')) == 3
    assert nwp.td64tohours(np.timedelta64(90, 'm')) == 1


def test_np64todt():

    dt64 = np.datetime64('2025-02-26T12:00:00')
    ts = nwp.np64todt(dt64, tzaware=False)
    assert ts == dt.datetime(2025, 2, 26, 12, 0, 0)


def test_get_lt_from_vt():

    lt = nwp.get_lt_from_vt("2025022612", "2025022600")
    assert lt == 12


def test_weathervarInfo():

    info = nwp.weathervarInfo('ICON-CH2', 't2m')
    assert info.suffix == 't2m'
    assert info.shortname == 'T_2M'


def test_validate_model_and_type():

    modelName, modelType = nwp._validate_model_and_type('ICON-CH1', 'HRES')
    assert modelName == 'ICON-CH1'
    assert modelType == 'HRES'


def test_crop_domain_no_region():

    da = xr.DataArray(
        np.zeros((3, 3)),
        dims=['latitude', 'longitude'],
        coords={'latitude': [45, 46, 47], 'longitude': [6, 7, 8]},
    )
    cropped = nwp.crop_domain(da, region=None)
    assert cropped.equals(da)


def test_nwp_maps_imports_from_nwp():

    assert callable(nwp_maps.plot_map)

