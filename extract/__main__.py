"""python -m extract <source> [<source> ...] <out.pkl> [options]      (graingnn-extract ... after pip install)

GrainGNN training samples from solidified grain-id stacks. A source is
  an ExaCA run directory, or its input json    the VTK file and the parameters from the json
  an ExaCA GrainID VTK file, with --directory  the parameters from the table row named like the file (without .vtk)
  a cuPF h5 file (alpha or cross_sec)          G, R, seed from the file name
  a pickle written by this command             included as it is
ExaCA sources need --orientations. VTK files can also be given with --data; the output pickle may then come last.
--features chooses the run parameters on the junctions (default G,V; also epsilon), scaled as in samples.PARAM_SCALE.
Each stack is tracked (stack_tracking), reduced to what GrainGNN represents
(graingnn_view) and cut into samples (samples); several sources become one dataset in a shuffled stack order (dataset).
"""
import argparse, os, sys
import multiprocessing
import numpy as np
from .exaca_reader import read_vtk, exaca_theta, exaca_run, read_directory
from .cupf_reader import read_cupf, cupf_params
from .stack_tracking import track_stack
from .trajectory import smooth_tracks
from .graingnn_view import track_view, schedule_kinds
from .samples import parse_features, build_samples, calibrate_span, span_choices, summary, Z_RANGE_UM
from .dataset import save_samples, load_samples, combine_samples


def load_source(src, a):
    """One source -> (Field with theta, G, R, seed, name, run parameters), or the sample list of a pickle."""
    if src.endswith('.pkl'):
        return load_samples(src)
    if src.endswith('.h5'):
        field = read_cupf(src)
        G, R, seed = (v if v is not None else d for v, d in zip(cupf_params(src), (a.G, a.R, a.seed)))
        if G is None or R is None:
            sys.exit(f'{src}: --G and --R are required')
        return field, float(G), float(R), int(seed), os.path.splitext(os.path.basename(src))[0], {}
    if a.orientations is None:
        sys.exit(f'{src}: --orientations is required for ExaCA sources')
    if src.endswith('.vtk') and a.directory_rows is None:
        sys.exit(f'{src}: a VTK file needs --directory (or give the run directory)')
    if not src.endswith('.vtk') and a.directory_rows is not None:
        sys.exit(f'{src}: with --directory, give VTK files only (run directories and json in a separate call)')
    run = exaca_run(src, directory=a.directory_rows)
    p = run['params']
    if 'G' not in p or 'V' not in p:
        sys.exit(f'{src}: G and V are required in the input json or the directory table')
    field = read_vtk(run['vtk'])
    field.theta = exaca_theta(field.ids, a.orientations, theta_x=a.theta_x)
    return field, float(p['G']), float(p['V']), int(p.get('seed', 0)), run['name'], p


def extract_stack(task):
    """Samples of one source (a (source, args) pair, for Pool.map)."""
    src, a = task
    loaded = load_source(src, a)
    if isinstance(loaded, list):
        return loaded
    field, G, R, seed, name, params = loaded
    missing = [f for f in a.features if f not in ('G', 'V') and f not in params]
    if missing:
        sys.exit(f'{name}: {", ".join(missing)} not in the run parameters (--features)')
    raw = track_stack(field, verbose=a.verbose)
    view, _, schedule, painted = track_view(field, raw=raw)
    K, kinds = raw.n_layers, schedule_kinds(raw, schedule)
    ev = {str(k): int(v) for k, v in zip(*np.unique(view.events['kind'], return_counts=True))}
    print(f'{name}: {K} layers, {len(raw.gids)} grains; dead by lens/enclosed onset {kinds["onset"]}, by first gap {kinds["gap"]}, '
          f'absent from layer 0 {kinds["absent"]}, alive throughout {kinds["never"]}; painted cells {int(painted.sum())} '
          f'(max {int(painted.max())} in one layer)\n{name}: view {len(view.gids)} grains, {view.n_slots} slots, '
          f'valid {int(view.valid.sum())}/{K}, events {ev}')
    if a.smooth > 1:
        smooth_tracks(view, a.smooth)
    span = a.span or calibrate_span(view, span_choices(view.dz, K))
    samples = build_samples(view, G, R, span=span, seed=seed, z_range_um=a.z_range, params=params,
                            features=a.features)
    extra = ''.join(f' {k} {params[k]}' for k in ('epsilon', 'material') if k in params)
    print(f'{name}: span {span} layers = {span * view.dz:.2f} um; G {G} R {R} seed {seed}{extra}\n{name}: ' + summary(samples, view).replace('\n', f'\n{name}: '))
    if a.save_traj:
        os.makedirs(a.save_traj, exist_ok=True)
        raw.save(os.path.join(a.save_traj, name + '_raw.npz'))
        view.save(os.path.join(a.save_traj, name + '_view.npz'))
    return samples


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m extract', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('paths', nargs='*', metavar='source ... out',
                   help='sources (ExaCA run directory or input json, ExaCA VTK, cuPF h5, sample pickle), then the output '
                        'sample pickle (train.py --dataset NAME reads dataset_NAME.pkl)')
    p.add_argument('--data', nargs='+', default=[], metavar='VTK', help='ExaCA VTK files, as sources')
    p.add_argument('--directory', help='table of run parameters, one row per VTK file name (extract.exaca_reader.read_directory)')
    p.add_argument('--orientations', help='ExaCA orientation csv, share/ExaCA/GrainOrientationVectors.csv (required for ExaCA sources)')
    p.add_argument('--features', default='G,V', help='run parameters on the junctions, comma separated (default G,V; '
                   'names in extract.samples.PARAM_SCALE: G, V, epsilon)')
    p.add_argument('--theta-x', choices=('tilted', 'lateral'), default='tilted', help='ExaCA theta_x definition (exaca_theta)')
    p.add_argument('--G', type=float, help='K/um, for a cuPF file without them in its name')
    p.add_argument('--R', type=float, help='m/s, for a cuPF file without them in its name')
    p.add_argument('--seed', type=int, default=0, help='for a cuPF file without it in its name')
    p.add_argument('--span', type=int, help='layers (default: calibrated from the event rates of each stack)')
    p.add_argument('--smooth', type=int, default=5, help='smooth_tracks window in layers; 0 keeps the raw positions')
    p.add_argument('--z-range', type=float, default=Z_RANGE_UM, help='um, the height z and span are scaled by')
    p.add_argument('--save-traj', metavar='DIR', help='also write <DIR>/<name>_raw.npz and _view.npz per stack')
    p.add_argument('--shuffle-seed', type=int, default=35, help='stack order in the dataset (-1: the given order)')
    p.add_argument('--jobs', type=int, default=1, help='stacks extracted in parallel')
    p.add_argument('-v', '--verbose', action='store_true')
    a = p.parse_args(argv)
    paths, data = list(a.paths), list(a.data)
    if not paths and data and data[-1].endswith('.pkl'):
        paths = [data.pop()]                                         # --data a.vtk b.vtk out.pkl
    if not paths:
        p.error('the output pickle is required')
    a.out, sources = paths[-1], paths[:-1] + data
    if not sources:
        p.error('no source given')
    try:
        a.features = parse_features(a.features)
    except ValueError as e:
        p.error(str(e))
    a.directory_rows = read_directory(a.directory) if a.directory else None
    tasks = [(src, a) for src in sources]
    if a.jobs > 1:
        from extract.__main__ import extract_stack as worker        # importable name: spawn workers cannot see -m's __main__
        with multiprocessing.get_context('spawn').Pool(a.jobs) as pool:   # fork from a threaded process can deadlock
            stacks = pool.map(worker, tasks)
    else:
        stacks = [extract_stack(t) for t in tasks]
    try:
        samples = combine_samples(stacks, seed=None if len(stacks) == 1 or a.shuffle_seed < 0 else a.shuffle_seed)
    except ValueError as e:
        sys.exit(str(e))
    save_samples(samples, a.out)
    print(f'{len(samples)} samples from {len(stacks)} sources -> {a.out}')


if __name__ == '__main__':
    main()
