"""Tests for extract.exaca_reader: the directory table, run parameters (table and json ways) and VTK reading.
Run with pytest or `python tests/test_exaca_reader.py`."""
import sys, os, json, tempfile, importlib.util, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from test_stack_tracking import moving_seeds_stack
from test_cli import write_exaca_run
from extract.exaca_reader import read_directory, exaca_run, read_vtk
from extract.dataset import load_samples
from extract.__main__ import main as cli

TABLE = ['sim_num    epsilon    V    G    surface_site_frac    material    random_seed',
         'Data1    0.015    0.005    50000    0.005    SS316L.json    0',
         'Data2    0.002    0.558    1900000    0.005    IN718.json    1']


def skip_without_vtk(name):
    if importlib.util.find_spec('vtk') is not None:
        return False
    reason = 'the ExaCA VTK reader needs the optional vtk package'
    if 'pytest' in sys.modules:
        import pytest
        pytest.skip(reason)
    print(f'skip {name}:', reason)
    return True


def expect(error, fn, *args, text=''):
    try:
        fn(*args)
    except error as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError(f'no {error.__name__} from {fn.__name__}{args}')


def table_layout(d, sep=None):
    """Data1.vtk, Data2.vtk, directory.csv (columns joined by sep, default spaces) and orient.csv; no input json."""
    run = write_exaca_run(os.path.join(d, 'src'), moving_seeds_stack(speed=0.5), seed=0)
    for name in ('Data1', 'Data2'):
        os.symlink(os.path.join(run, 'test.vtk'), os.path.join(d, name + '.vtk'))
    with open(os.path.join(d, 'directory.csv'), 'w') as f:
        f.write('\n'.join(TABLE if sep is None else [sep.join(l.split()) for l in TABLE]) + '\n')
    return os.path.join(d, 'directory.csv'), os.path.join(run, 'orient.csv')


def test_directory_table_any_separator(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    for sep in (None, '\t', ','):
        path = os.path.join(d, f'table{len(sep or "")}{sep == ","}.csv')
        with open(path, 'w') as f:
            f.write('\n'.join(TABLE if sep is None else [sep.join(l.split()) for l in TABLE]) + '\n')
        rows = read_directory(path)
        assert list(rows) == ['Data1', 'Data2'], repr(sep)
        assert rows['Data1'] == {'epsilon': 0.015, 'V': 0.005, 'G': 50000, 'surface_site_frac': 0.005,
                                 'material': 'SS316L.json', 'random_seed': 0}, repr(sep)


def test_directory_table_rejects_bad_rows(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    for lines, text in ((TABLE + [TABLE[1]], 'twice'), (TABLE + ['Data3 0.01'], 'columns')):
        path = os.path.join(d, 'bad.csv')
        with open(path, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        expect(ValueError, read_directory, path, text=text)


def test_table_way(tmp_path=None):
    d = str(tmp_path or tempfile.mkdtemp())
    table, _ = table_layout(d)
    run = exaca_run(os.path.join(d, 'Data1.vtk'), table)
    assert run['name'] == 'Data1' and run['vtk'] == os.path.join(d, 'Data1.vtk')
    assert run['params'] == {'epsilon': 0.015, 'V': 0.005, 'G': 0.05, 'surface_site_frac': 0.005,
                             'material': 'SS316L.json', 'seed': 0}
    assert exaca_run(os.path.join(d, 'Data2.vtk'), read_directory(table))['params']['seed'] == 1
    expect(KeyError, exaca_run, os.path.join(d, 'Data9.vtk'), table, text='Data9')
    expect(ValueError, exaca_run, os.path.join(d, 'src'), table, text='VTK')


def test_json_way(tmp_path=None):
    d = write_exaca_run(os.path.join(str(tmp_path or tempfile.mkdtemp()), 'run7'), moving_seeds_stack(speed=0.5), seed=7)
    cfg = json.load(open(os.path.join(d, 'input.json')))
    cfg.update(MaterialFileName='/x/Inconel625.json', Substrate={'SurfaceSiteDensity': 0.074, 'Epsilon': 0.002})
    json.dump(cfg, open(os.path.join(d, 'input.json'), 'w'))
    run = exaca_run(d)
    p = run['params']
    assert abs(p['G'] - 1.9) < 1e-9 and abs(p['V'] - 0.558) < 1e-9 and p['seed'] == 7 and p['epsilon'] == 0.002
    assert p['surface_site_density'] == 0.074 and p['material'] == 'Inconel625.json' and run['name'] == 'run7'
    assert run['vtk'] == os.path.join(d, 'test.vtk') and os.path.isfile(run['vtk'])
    assert exaca_run(os.path.join(d, 'input.json')) == run
    expect(ValueError, exaca_run, os.path.join(d, 'test.vtk'), text='directory table')       # a VTK needs the table


def test_read_vtk(tmp_path=None):
    if skip_without_vtk('test_read_vtk'):
        return
    ids = moving_seeds_stack(speed=0.5)
    d = write_exaca_run(os.path.join(str(tmp_path or tempfile.mkdtemp()), 'run1'), ids, seed=1)
    field = read_vtk(os.path.join(d, 'test.vtk'))
    assert np.array_equal(field.ids, ids) and field.cell == 0.25 and field.dz == 0.25


def test_cli_table_way(tmp_path=None):
    if skip_without_vtk('test_cli_table_way'):
        return
    d = str(tmp_path or tempfile.mkdtemp())
    table, csv = table_layout(d, sep='\t')
    out = os.path.join(d, 'out.pkl')
    cli(['--data', os.path.join(d, 'Data1.vtk'), os.path.join(d, 'Data2.vtk'), out,           # output last
         '--directory', table, '--orientations', csv, '--span', '3'])
    S = load_samples(out)
    assert {s.physical_params['seed'] for s in S} == {0, 1}
    s0 = next(s for s in S if s.physical_params['seed'] == 0)
    assert abs(s0.physical_params['G'] - 0.05) < 1e-12 and s0.physical_params['R'] == 0.005
    assert s0.physical_params['run']['epsilon'] == 0.015 and s0.physical_params['run']['material'] == 'SS316L.json'
    eps = os.path.join(d, 'eps.pkl')
    cli(['--data', os.path.join(d, 'Data1.vtk'), eps, '--directory', table, '--orientations', csv, '--span', '3',
         '--features=["G","V","epsilon"]'])
    e = load_samples(eps)[0]
    assert e.features['joint'] == ['x', 'y', 'z', 'G', 'V', 'epsilon', 'span', 'dx', 'dy']
    assert np.allclose(e.feature_dicts['joint'][:, 5], 0.015 / 0.004)
    again = os.path.join(d, 'again.pkl')
    cli([again, '--data=' + os.path.join(d, 'Data1.vtk'), '--directory', table, '--orientations', csv, '--span', '3'])
    assert {s.physical_params['seed'] for s in load_samples(again)} == {0}
    for args in (['--data', os.path.join(d, 'Data1.vtk'), out, '--orientations', csv],      # no table
                 ['--data', os.path.join(d, 'Data1.vtk'), out, '--directory', table],        # no orientations
                 [os.path.join(d, 'src'), out, '--data', os.path.join(d, 'Data1.vtk'),       # json way mixed in
                  '--directory', table, '--orientations', csv],
                 [os.path.join(d, 'src'), out, '--orientations', csv, '--features', 'G,V,epsilon'],   # json without epsilon
                 [eps, out, '--data', os.path.join(d, 'Data2.vtk'), '--directory', table,           # layouts differ
                  '--orientations', csv],
                 ['--data', os.path.join(d, 'Data1.vtk'), out, '--directory', table, '--orientations', csv,
                  '--features', 'G,material']):
        expect(SystemExit, cli, args)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
