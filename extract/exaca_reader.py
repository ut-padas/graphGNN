"""Readers for ExaCA output: the GrainID field (legacy VTK), the orientation table, and the parameters of a run.

exaca_run gives the VTK file and the parameters of one run, in one of two ways:
  table   a VTK file and a directory table; the parameters are the row named like the VTK file (without .vtk)
  json    a run directory or its input json; the parameters are those of the json, the VTK file is Printing's
The orientation table is always given by the caller.

Parameters (directory columns not listed keep their name):
  name                  unit          input json                               directory column
  G                     K/um          TemperatureData.G / 1e6                  G / 1e6 (the table is in K/m)
  V                     m/s           TemperatureData.R / TemperatureData.G    V
  epsilon               cells/degree  Substrate.Epsilon                        epsilon
  seed                                RandomSeed                               random_seed
  material              file name     MaterialFileName                         material
  surface_site_frac     per cell      Substrate.SurfaceSiteFraction            surface_site_frac
  surface_site_density  per um^2      Substrate.SurfaceSiteDensity             surface_site_density
"""
import json, os
import numpy as np
from .grain_field import Field

def read_vtk(path, array='GrainID'):
    """Legacy VTK STRUCTURED_POINTS written by ExaCA (ASCII or BINARY). Returns a Field with ids[z, y, x] in cells
    of `cell` um. Spacing is converted from metres when the file uses them."""
    from vtk import vtkDataSetReader
    from vtk.util.numpy_support import vtk_to_numpy
    reader = vtkDataSetReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.Update()
    data = reader.GetOutput()
    nx, ny, nz = data.GetDimensions()
    if nx * ny * nz == 0:
        raise IOError(f'{path}: not a structured-points VTK file or empty')
    arr = data.GetPointData().GetArray(array)
    if arr is None:
        names = [data.GetPointData().GetArrayName(i) for i in range(data.GetPointData().GetNumberOfArrays())]
        raise KeyError(f'{path}: no point array {array!r}; found {names}')
    ids = vtk_to_numpy(arr).reshape(nz, ny, nx).astype(np.int32)          # VTK lists x fastest
    sx, sy, sz = data.GetSpacing()
    to_um = 1e6 if sx < 1e-3 else 1.0                                      # ExaCA writes metres, cuPF conversions um
    return Field(ids=ids, cell=float(sx * to_um), dz=float(sz * to_um), source=str(path))


def exaca_theta(ids, orientation_csv, n_orient=None, theta_x='tilted'):
    """theta_x, theta_z per grain id from ExaCA's orientation table (rows = the three <100> unit vectors), in radians
    as in graph_datastruct.  theta_z = angle between the <100> axis nearest to the build direction and z (0..54.7 deg).
    theta_x = azimuth modulo pi/2 of that tilted axis ('tilted', default; in cuPF this coincides with the azimuth of
    the lateral <100> axes) or of the <100> axis nearest to the plane ('lateral', the in-plane rotation that sets the
    octahedron's lateral reach; trained no better on the 0.1 um pilot, 2026-11-03)."""
    ori = np.loadtxt(orientation_csv, delimiter=',', skiprows=1).reshape(-1, 3, 3)
    n_orient = n_orient or len(ori)
    theta = {}
    for g in np.unique(ids):
        if g == 0:
            continue
        axes = ori[(abs(int(g)) - 1) % n_orient]            # 3 unit vectors
        a = axes[np.argmax(np.abs(axes[:, 2]))]
        if a[2] < 0:
            a = -a
        b = a if theta_x == 'tilted' else axes[np.argmin(np.abs(axes[:, 2]))]
        theta[int(g)] = (float(np.arctan2(b[1], b[0]) % (np.pi / 2)), float(np.arccos(min(1.0, a[2]))))
    return theta


def _number(text):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_directory(path):
    """Directory table -> {run name: {column: value}}. Comma, tab or space separated; header in the first line; the
    first column names the run (the VTK file name without .vtk); values are numbers where they parse."""
    with open(path) as f:
        lines = [(n, line.strip()) for n, line in enumerate(f, 1) if line.strip() and not line.lstrip().startswith('#')]
    if not lines:
        raise ValueError(f'{path}: empty directory table')
    sep = ',' if ',' in lines[0][1] else None
    split = (lambda s: [c.strip() for c in s.split(',')]) if sep else str.split
    header = split(lines[0][1])
    rows = {}
    for n, line in lines[1:]:
        cells = split(line)
        if len(cells) != len(header):
            raise ValueError(f'{path}:{n}: {len(cells)} columns, the header has {len(header)}')
        if cells[0] in rows:
            raise ValueError(f'{path}:{n}: run {cells[0]!r} listed twice')
        rows[cells[0]] = {h: _number(c) for h, c in zip(header[1:], cells[1:])}
    return rows


def directory_params(row):
    """One directory row -> parameters: G from K/m to K/um, random_seed -> seed, other columns as given."""
    p = {'seed' if col == 'random_seed' else col: v for col, v in row.items()}
    if 'G' in p:
        p['G'] = float(p['G']) / 1e6
    if 'seed' in p:
        p['seed'] = int(p['seed'])
    return p


def input_params(cfg):
    """An ExaCA input json (dict) -> parameters in the units above, only those it sets."""
    p, temp, sub = {}, cfg.get('TemperatureData', {}), cfg.get('Substrate', {})
    if 'G' in temp:
        p['G'] = float(temp['G']) / 1e6
        if 'R' in temp:
            p['V'] = float(temp['R']) / float(temp['G'])                 # ExaCA's R is the cooling rate G*V in K/s
    if 'RandomSeed' in cfg:
        p['seed'] = int(cfg['RandomSeed'])
    for key, name in (('Epsilon', 'epsilon'), ('SurfaceSiteFraction', 'surface_site_frac'),
                      ('SurfaceSiteDensity', 'surface_site_density')):
        if key in sub:
            p[name] = float(sub[key])
    if 'MaterialFileName' in cfg:
        p['material'] = os.path.basename(cfg['MaterialFileName'])
    return p


def exaca_run(source, directory=None):
    """One ExaCA run -> dict(name, vtk, params), params in the units above.
    table   source = the VTK file, directory = table path or read_directory result
    json    source = a run directory (its input.json) or an input json, directory = None
    """
    if directory is not None:
        if not source.endswith('.vtk'):
            raise ValueError(f'{source}: with a directory table, give VTK files only (run directories and json in a separate call)')
        rows = read_directory(directory) if isinstance(directory, str) else directory
        name = os.path.splitext(os.path.basename(source))[0]
        if name not in rows:
            raise KeyError(f'{source}: no row {name!r} in the directory table')
        return dict(name=name, vtk=os.path.abspath(source), params=directory_params(rows[name]))
    cfg_path = os.path.join(source, 'input.json') if os.path.isdir(source) else source
    if not cfg_path.endswith('.json'):
        raise ValueError(f'{source}: give a run directory or its input json, or the VTK file with a directory table')
    with open(cfg_path) as f:
        cfg = json.load(f)
    run_dir = os.path.dirname(os.path.abspath(cfg_path))
    printing = cfg.get('Printing', {})
    vtk = os.path.normpath(os.path.join(run_dir, printing.get('PathToOutput', './'), printing.get('OutputFile', 'test') + '.vtk'))
    return dict(name=os.path.basename(run_dir), vtk=vtk, params=input_params(cfg))
