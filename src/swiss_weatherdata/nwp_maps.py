import numpy as np
import pandas as pd
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap, BoundaryNorm
from mpl_toolkits.basemap import Basemap

from swiss_weatherdata.nwp import (
    np64todt,
    _DATA_DIR,
    _BORDERS_FILENAMES,
    _NWP_AVAILABLE_DOMAIN,
    _NWP_CH_DOMAIN,
    _NWP_GRID_STEP,
    _REGIONS,
)

# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

_PPN_COLORS = [
    '#FFFFFF',  # white
    '#4169E1',  # royal blue
    '#0000FF',  # blue
    '#00008B',  # dark blue
    '#32CD32',  # lime green
    '#ADFF2F',  # light green
    '#FFFF00',  # yellow
    '#FF8C00',  # dark orange
    '#DC143C',  # crimson
]
_PPN_BOUNDS = [0, 0.1, 0.5, 2, 5, 10, 20, 30, 40, 50]


@dataclass
class PlotStyle:
    """Visual style for a map plot (colormap, levels, label …)."""
    values: np.ndarray
    cmap: object = None
    vmin: float = 0
    vmax: float = 1
    norm: object = None
    levels: object = 10        # int or array-like
    cbar_label: str = ''


@dataclass
class PlotContext:
    """Bundles every piece of state shared between plot_map and its backends."""
    hc: object
    style: PlotStyle
    lats: np.ndarray
    lons: np.ndarray
    bbox: tuple                # (llcrnrlon, llcrnrlat, urcrnrlon, urcrnrlat)
    parameter: str
    units: str
    modelName: str
    modelType: str
    fcstType: str
    mrun: object
    vt: object = None
    standalone: bool = True
    fig: object = None
    show_swiss_borders: bool = False
    region: str = None
    hc_extra_list: object = None
    quiver_substep: object = None


def _get_plot_style(parameter, units, fcstType, data):
    """Return a :class:`PlotStyle` for *parameter*.

    Encapsulates the per-parameter colormap / levels / label logic that
    was previously inline in :func:`plot_map`.
    """
    values = data
    cmap = plt.cm.jet
    vmin, vmax = 0, 1
    norm = None
    levels = 10
    cbar_label = ' '

    if parameter == 't2m':
        values = data - 273.15 if units == 'K' else data
        cmap = plt.cm.jet
        vmin, vmax = -30, 40
        cbar_label = '°C'
        levels = np.linspace(vmin, vmax, 36)
    elif parameter == 'model_relief':
        cmap = plt.cm.terrain
        vmin, vmax = 0, 4000
        cbar_label = 'm'
    elif parameter == 'ppn':
        values = data.copy()
        values[values < 0] = 0
        cmap = ListedColormap(_PPN_COLORS)
        norm = BoundaryNorm(_PPN_BOUNDS, cmap.N)
        vmin, vmax = 0, 50
        levels = _PPN_BOUNDS
        cbar_label = 'mm'
    elif parameter in ('tcc', 'hcc', 'mcc', 'lcc'):
        cmap = plt.cm.Greens
        vmin, vmax = 0, 100
        cbar_label = '%'
        levels = np.linspace(vmin, vmax, 11)
    elif parameter == 'ws10m':
        if units == 'm s**-1':
            values = data * 3.6
            cbar_label = 'km h$^{-1}$'
            vmin, vmax = 0, 100
        else:
            cbar_label = units
            vmin, vmax = 0, 50
        cmap = plt.cm.viridis
        levels = np.linspace(vmin, vmax, 11)

    # probability override (applies regardless of parameter)
    if fcstType == 'probability':
        values = data
        cmap = plt.cm.RdPu
        vmin, vmax = 0, 1
        norm = None
        cbar_label = 'probability'
        levels = np.linspace(vmin, vmax, 11)

    return PlotStyle(
        values=values, cmap=cmap, vmin=vmin, vmax=vmax,
        norm=norm, levels=levels, cbar_label=cbar_label,
    )


_QUIVER_SUBSTEP = {
    ('whole-domain', 'ICON-EU'): 10,
    ('whole-domain', 'ICON-D2'): 5,
    ('ch-domain',    'ICON-EU'): 4,
    ('ch-domain',    'ICON-D2'): 5,
}


def _set_quiver_substep(modelName, region):
    """Return the arrow sub-sampling step for quiver plots."""
    return _QUIVER_SUBSTEP.get((region, modelName), 1)


def _resolve_domain_bounds(hc, region, modelName, modelType):
    """Compute the map bounding box from *hc* coordinates and *region*.

    Returns
    -------
    lats : numpy.ndarray
        2-D latitude mesh.
    lons : numpy.ndarray
        2-D longitude mesh.
    bbox : tuple of float
        ``(llcrnrlon, llcrnrlat, urcrnrlon, urcrnrlat)``.
    """
    lats, lons = np.meshgrid(hc.latitude.values, hc.longitude.values, indexing='ij')
    llcrnrlon = float(hc.longitude.min().values)
    urcrnrlon = float(hc.longitude.max().values)
    llcrnrlat = float(hc.latitude.min().values)
    urcrnrlat = float(hc.latitude.max().values)

    if region == 'whole-domain':
        d = _NWP_AVAILABLE_DOMAIN[modelName][modelType]
        llcrnrlon, llcrnrlat = d['lon_min'], d['lat_min']
        urcrnrlon, urcrnrlat = d['lon_max'], d['lat_max']
    elif region == 'ch-domain':
        d = _NWP_CH_DOMAIN[modelName][modelType]
        llcrnrlon, llcrnrlat = d['lon_min'], d['lat_min']
        urcrnrlon, urcrnrlat = d['lon_max'], d['lat_max']
    elif region and region in _REGIONS:
        gs = _NWP_GRID_STEP[modelName][modelType]
        d = _REGIONS[region]
        llcrnrlon = d['lon_min'] + gs
        llcrnrlat = d['lat_min']
        urcrnrlon = d['lon_max']
        urcrnrlat = d['lat_max'] - gs

    return lats, lons, (llcrnrlon, llcrnrlat, urcrnrlon, urcrnrlat)


def _build_plot_title(hc, modelName, modelType, vt):
    """Build the multi-line title string for a map plot.

    Returns
    -------
    title_text : str
        Full multi-line title.
    first_line : str
        First line only (used as subplot title in mosaic mode).
    """
    elements = []
    if hc.paramType != 'time-invariant':
        if hc.aggregDescription is not None:
            elements.append(f"{hc.paramDescription} - {hc.aggregDescription}")
        else:
            elements.append(f"{hc.paramDescription}")

        if hc.fcstType == 'probability':
            elements.append(hc.eventDescription)
        elif hc.fcstType == 'quantile':
            if hc.fcstQuantile == 0.5:
                elements.append('median of ENS')
            else:
                elements.append(f"{hc.fcstQuantile}th quantile of ENS")

        elements.append(f"{vt.strftime('%d-%m-%Y %H:00 UTC')} ({modelName} {modelType})")
    else:
        elements.append(f"{hc.paramDescription} ({modelName} {modelType})")

    return '\n'.join(elements), elements[0]


def plot_map(hc, mem=None, standalone=True, fig=None, show_swiss_borders=True, region=None,
             hc_extra_list=None, quiver_substep=None, engine='basemap', **kwargs):
    """Plot a forecast field on a map.

    Parameters
    ----------
    hc : xarray.DataArray
        2-D or 3-D forecast field.
    mem : int, optional
        Ensemble member index (required when *hc* has > 2 dims).
    standalone : bool
        If ``True`` (default), create a new figure.
    fig : matplotlib.figure.Figure, optional
        Existing figure (required when *standalone* is ``False``).
    show_swiss_borders : bool, optional
        If ``True``, load and plot Swiss/Alpine border lines (default ``False``).
    region : str, optional
        Named region for the map extent.
    hc_extra_list : list, optional
        Extra DataArrays (e.g. u/v wind components for quiver).
    quiver_substep : int, optional
        Arrow sub-sampling override.
    engine : {'basemap', 'earthkit'}
        Plotting backend.
    **kwargs
        Forwarded to the backend (e.g. quiver keyword arguments).
    """
    if engine not in ('basemap', 'earthkit'):
        raise ValueError("engine must be either 'basemap' or 'earthkit'")

    if engine == 'earthkit':
        try:
            import cartopy.crs as ccrs          # noqa: F401
            from earthkit.plots.geo import bounds, domains  # noqa: F401
            from earthkit.plots.styles import Style         # noqa: F401
            import earthkit                                 # noqa: F401
        except ImportError:
            raise ImportError(
                "earthkit dependencies not available. "
                "Install earthkit or use engine='basemap'"
            )

    if not standalone and fig is None:
        raise ValueError("A figure must be passed as argument when standalone is False")

    ## squeeze lead_time dimension if still present:
    if "lead_time" in hc.dims:
        if len(hc.coords["lead_time"]) > 1:
            raise ValueError("Dataarray cannot have more than one lead_time")
        else:
            hc = hc.squeeze('lead_time')

    # --- select ensemble member if needed ---
    if len(hc.dims) > 2:
        if mem is None:
            raise ValueError("You must provide a value for mem!")
        hc = hc[mem, :, :]
    elif mem is not None:
        print("'mem' ignored - the DataArray already has only two dimensions.")

    parameter = hc.name
    units = hc.units
    modelName = hc.attrs['modelName']
    modelType = hc.attrs['modelType']
    fcstType = hc.attrs['fcstType']

    if parameter == 'model_relief':
        mrun = hc.attrs['run_time']
        vt = None
    else:
        mrun = hc.attrs['modelrun']
        vt = np64todt(hc.coords['valid_time'].values)

    # --- visual style ---
    style = _get_plot_style(parameter, units, fcstType, hc.data)

    # --- geographic bounds ---
    lats, lons, bbox = _resolve_domain_bounds(hc, region, modelName, modelType)

    # --- build shared context ---
    ctx = PlotContext(
        hc=hc, style=style, lats=lats, lons=lons, bbox=bbox,
        parameter=parameter, units=units,
        modelName=modelName, modelType=modelType, fcstType=fcstType,
        mrun=mrun, vt=vt,
        standalone=standalone, fig=fig, show_swiss_borders=show_swiss_borders, region=region,
        hc_extra_list=hc_extra_list, quiver_substep=quiver_substep,
    )

    if engine == 'basemap':
        return _plot_map_basemap(ctx, **kwargs)
    else:
        return _plot_map_earthkit(ctx, **kwargs)


def _plot_map_basemap(ctx, **kwargs):
    """Basemap plotting implementation."""
    s = ctx.style
    llcrnrlon, llcrnrlat, urcrnrlon, urcrnrlat = ctx.bbox

    if ctx.standalone:
        ctx.fig = plt.figure(figsize=(10, 7))

    m = Basemap(projection='merc',
                llcrnrlon=llcrnrlon, llcrnrlat=llcrnrlat,
                urcrnrlon=urcrnrlon, urcrnrlat=urcrnrlat, lat_ts=45)
    x, y = m(ctx.lons, ctx.lats)

    if ctx.show_swiss_borders:
        borders = {b: pd.read_csv(os.path.join(_DATA_DIR, "borders", b + '.csv')) for b in _BORDERS_FILENAMES}
        m.plot(borders['swiss_border']['lon'], borders['swiss_border']['lat'],
               latlon=True, linestyle='-', color='black')
        m.plot(borders['swiss_lakes']['lon'], borders['swiss_lakes']['lat'],
               latlon=True, linestyle='-', color='black')
        m.plot(borders['swiss_rivers']['lon'], borders['swiss_rivers']['lat'],
               latlon=True, linestyle='-', color='black', linewidth=0.5)
        if ctx.modelName in ('ICON-EU', 'ECMWF'):
            if ctx.region == 'ch-domain':
                m.plot(borders['alps_borders']['lon'], borders['alps_borders']['lat'],
                       latlon=True, linestyle='-', color='black')
            elif ctx.region == 'whole-domain':
                m.drawcoastlines()
        elif ctx.modelName == 'ICON-D2':
            if ctx.region == 'whole-domain':
                m.plot(borders['alps_borders']['lon'], borders['alps_borders']['lat'],
                       latlon=True, linestyle='-', color='black')
    else:
        m.drawcoastlines()
        m.drawcountries()

    cs = m.contourf(x, y, s.values,
                    cmap=s.cmap, vmin=s.vmin, vmax=s.vmax,
                    norm=s.norm, levels=s.levels, extend='max')

    if ctx.hc_extra_list is not None and ctx.parameter == 'ws10m':
        u = ctx.hc_extra_list[0].data
        v = ctx.hc_extra_list[1].data
        sub = (ctx.quiver_substep if ctx.quiver_substep is not None
               else _set_quiver_substep(ctx.modelName, ctx.region))
        plt.quiver(x[::sub, ::sub], y[::sub, ::sub],
                   u[::sub, ::sub], v[::sub, ::sub], **kwargs)
        ctx.hc.attrs['paramDescription'] = 'wind speed and direction'

    title_text, first_line = _build_plot_title(ctx.hc, ctx.modelName, ctx.modelType, ctx.vt)
    cbar = m.colorbar(cs)
    cbar.set_label(s.cbar_label)

    if ctx.standalone:
        plt.title(title_text)
        plt.gcf().text(0.15, 0.02, f"Forecast issued at {ctx.mrun}", fontsize=10)
        plt.subplots_adjust(bottom=0.05)
        return ctx.fig
    else:
        if ctx.hc.fcstType == 'quantile':
            plt.title(f"{ctx.hc.fcstQuantile}th quantile")
        else:
            plt.title(first_line)
        return ctx.fig, title_text


def _plot_map_earthkit(ctx, **kwargs):
    """Earthkit plotting implementation."""
    import cartopy.crs as ccrs
    from earthkit.plots.geo import bounds, domains
    from earthkit.plots.styles import Style
    import earthkit

    s = ctx.style
    llcrnrlon, llcrnrlat, urcrnrlon, urcrnrlat = ctx.bbox

    bbox = bounds.BoundingBox(llcrnrlon, urcrnrlon, llcrnrlat, urcrnrlat, ccrs.Geodetic())
    domain = domains.Domain.from_bbox(bbox=bbox, name=f"{ctx.modelName}_{ctx.region or 'data'}")
    chart = earthkit.plots.Map(domain=domain)

    # Build earthkit Style from PlotStyle
    if isinstance(s.cmap, ListedColormap) and hasattr(s.levels, '__len__'):
        style = Style(colors=s.cmap.colors, levels=s.levels, norm=s.norm)
    elif hasattr(s.levels, '__len__') and not isinstance(s.cmap, ListedColormap):
        style = Style(colors=s.cmap.name, levels=s.levels, norm=s.norm)
    else:
        style = Style(colors=s.cmap.name, vmin=s.vmin, vmax=s.vmax, norm=s.norm)

    chart.grid_cells(ctx.hc, x="longitude", y="latitude", style=style)

    chart.land()
    chart.coastlines()
    chart.borders()
    chart.gridlines()

    # Wind arrows (TODO: full earthkit quiver support)
    if ctx.hc_extra_list is not None and ctx.parameter == 'ws10m':
        pass

    title_text, first_line = _build_plot_title(ctx.hc, ctx.modelName, ctx.modelType, ctx.vt)
    if ctx.parameter != 'model_relief':
        title_text += f"\nForecast issued at {ctx.mrun}"

    chart.title(title_text)
    chart.legend(label=s.cbar_label)

    if ctx.standalone:
        chart.show()
        return chart
    else:
        return chart, title_text


def plot_map_mosaic(field_list, ncols, nrows, suptitle_prefix=None, **kwargs):
    fig = plt.figure(figsize=(12, 9))
    spec = gridspec.GridSpec(nrows, ncols, hspace=0.1, wspace=0.1,
                             height_ratios=[1] * nrows)
    for idx, field in enumerate(field_list):
        fig.add_subplot(spec[idx])
        fig, suptitle_text = plot_map(field, standalone=False, fig=fig, **kwargs)

    if suptitle_prefix is not None:
        suptitle_elements = [suptitle_prefix]
    else:
        if field_list[0].aggregDescription is not None:
            suptitle_elements = [f"{field_list[0].paramDescription} - {field_list[0].aggregDescription}"]
        else:
            suptitle_elements = [f"{field_list[0].paramDescription}"]

    vt = np64todt(field_list[0].coords['valid_time'].values[0])

    suptitle_elements.append(
        f"{vt.strftime('%d-%m-%Y %H:00 UTC')} "
        f"({field_list[0].modelName} {field_list[0].modelType})"
    )
    suptitle_text = '\n'.join(suptitle_elements)
    fig.suptitle(suptitle_text)

    mrun = field_list[0].attrs['modelrun']
    plt.gcf().text(0.14, 0.09, f"Forecast issued at {mrun}", fontsize=10)

    return fig
