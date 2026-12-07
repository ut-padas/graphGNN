"""ExaCA runs for GrainGNN data: one directory per run with its input json, the directory table and the task list.

python exaca/make_runs.py base.json out/ --runs 168 --G 0.5 10 --V 0.2 2 --epsilon 0.001 0.004 --seed 1001
python exaca/make_runs.py base.json out/ --grid --G 0.5 1 2 5 10 --V 0.2 0.6 2 --epsilon 0.002 --repeats 3

G (K/um), V (m/s), epsilon (cells per degree):
  random (default)  one value = fixed, two values = range drawn log-uniform per run; --runs runs
  --grid            the values are lists; every combination --repeats times
Each run gets the next RandomSeed from --seed. Everything else comes from base.json; the time step is set to
CellSize / (steps-per-cell * V) unless --steps-per-cell 0.

out/<name>/input.json   writes <name>.vtk in its own directory (name = --prefix + number: Data1, Data2, ...)
out/directory.csv       sim_num, epsilon, V, G (K/m), surface site fraction or density, material, random_seed
                        (the run list of python -m extract --directory)
out/tasks.txt           the run directories, longest first, for a parallel job
out/make_runs.json      the arguments, to regenerate the campaign
"""
import argparse, copy, itertools, json, os, sys
import numpy as np

NAMES = ('G', 'V', 'epsilon')
UNDERCOOLING = 85.0     # K at 1 m/s, ~ sqrt(V)


def sig(x):
    """6 significant digits, so the table and the json hold the same number."""
    return float(f'{x:.6g}')


def conditions(a):
    """[(G, V, epsilon), ...] for every run."""
    values = {n: getattr(a, n) for n in NAMES}
    if a.grid:
        return [c for c in itertools.product(*(values[n] for n in NAMES)) for _ in range(a.repeats)]
    for n, v in values.items():
        if len(v) not in (1, 2) or min(v) <= 0:
            raise ValueError(f'--{n}: one value or a range of two positive values without --grid')
    rng = np.random.default_rng(a.sample_seed)
    cols = [np.full(a.runs, v[0]) if len(v) == 1 else np.exp(rng.uniform(np.log(min(v)), np.log(max(v)), a.runs))
            for v in (values[n] for n in NAMES)]
    return list(zip(*cols))


def est_steps(cfg, G, V):
    """Estimated time steps of a run (G K/um, V m/s): domain height plus undercooled zone, at V."""
    d = cfg['Domain']
    return (d['Nz'] * d['CellSize'] + UNDERCOOLING * V ** 0.5 / G) / (V * d['TimeStep'])


def make_runs(a):
    base = json.load(open(a.base))
    if 'TemperatureData' not in base or 'Substrate' not in base:
        raise ValueError(f'{a.base}: a directional input json with TemperatureData and Substrate')
    if os.path.isdir(a.out) and os.listdir(a.out):
        raise FileExistsError(f'{a.out}: not empty')
    site = next((k for k in ('SurfaceSiteFraction', 'SurfaceSiteDensity') if k in base['Substrate']), None)
    site_col = {'SurfaceSiteFraction': 'surface_site_frac', 'SurfaceSiteDensity': 'surface_site_density'}.get(site)
    material = os.path.basename(base.get('MaterialFileName', ''))
    header = ['sim_num', 'epsilon', 'V', 'G'] + ([site_col] if site else []) + ['material', 'random_seed']
    rows, names, steps = [], [], []
    for i, (G, V, eps) in enumerate(conditions(a)):
        G, V, eps, seed, name = sig(G), sig(V), sig(eps), a.seed + i, f'{a.prefix}{i + 1}'
        cfg = copy.deepcopy(base)
        G_m = sig(G * 1e6)                                                  # ExaCA: K/m and the cooling rate G*V in K/s
        cfg['TemperatureData'].update(G=G_m, R=G_m * V)                    # R unrounded: R / G is V
        cfg['Substrate']['Epsilon'] = eps
        cfg['RandomSeed'] = seed
        cfg.setdefault('Printing', {}).update(PathToOutput='./', OutputFile=name)
        if a.steps_per_cell:
            cfg['Domain']['TimeStep'] = cfg['Domain']['CellSize'] / (a.steps_per_cell * V)
        os.makedirs(os.path.join(a.out, name))
        with open(os.path.join(a.out, name, 'input.json'), 'w') as f:
            json.dump(cfg, f, indent=1)
        rows.append([name, eps, V, G_m] + ([base['Substrate'][site]] if site else []) + [material, seed])
        names.append(name)
        steps.append(est_steps(cfg, G, V))
    with open(os.path.join(a.out, 'directory.csv'), 'w') as f:
        f.write('\n'.join(','.join(str(c) for c in r) for r in [header] + rows) + '\n')
    with open(os.path.join(a.out, 'tasks.txt'), 'w') as f:
        f.write('\n'.join(n for _, n in sorted(zip(steps, names), key=lambda t: -t[0])) + '\n')
    with open(os.path.join(a.out, 'make_runs.json'), 'w') as f:
        json.dump(vars(a), f, indent=1)
    return names


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('base', help='ExaCA input json with the fixed settings (domain, material, substrate, output)')
    p.add_argument('out', help='output directory (new or empty)')
    for n, unit in zip(NAMES, ('K/um', 'm/s', 'cells per degree')):
        p.add_argument(f'--{n}', type=float, nargs='+', required=True, metavar='VALUE', help=unit)
    p.add_argument('--grid', action='store_true', help='every combination of the values, --repeats times')
    p.add_argument('--repeats', type=int, default=1, help='runs per combination with --grid (default 1)')
    p.add_argument('--runs', type=int, help='number of runs without --grid')
    p.add_argument('--seed', type=int, default=1, help='RandomSeed of the first run; the next runs count up (default 1)')
    p.add_argument('--sample-seed', type=int, default=0, help='seed of the parameter draws (default 0)')
    p.add_argument('--steps-per-cell', type=float, default=144,
                   help='time step = CellSize / (this * V) (default 144, converged; 0 keeps the base TimeStep)')
    p.add_argument('--prefix', default='Data', help='run names: prefix + number (default Data)')
    a = p.parse_args(argv)
    if not a.grid and not a.runs:
        p.error('--runs is required without --grid')
    try:
        names = make_runs(a)
    except (ValueError, FileExistsError) as e:
        p.error(str(e))
    print(f'{len(names)} runs ({names[0]} .. {names[-1]}) -> {a.out}: directory.csv, tasks.txt')


if __name__ == '__main__':
    sys.exit(main())
