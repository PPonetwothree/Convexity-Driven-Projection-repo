"""Generate manuscript tables, numerical macros, and figures from retained runs.

This script does not fit a method or choose a seed. Both the figure mapping and
the representative seed are explicit; summaries are computed from raw records.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTING = json.loads((ROOT / 'config/mechanism_reporting.json').read_text())
EXPERIMENT = ROOT / REPORTING['experiment_directory']
CFG = json.loads((EXPERIMENT / 'demonstration_config.json').read_text())
ROWS = json.loads((ROOT / 'outputs/mechanisms/records.json').read_text())
expected = {(d['name'], s) for d in CFG['datasets'] for s in CFG['fitting_seeds']}
if len(ROWS) != len(expected) or {(r['dataset'], r['seed']) for r in ROWS} != expected or any(r['status'] != 'ok' for r in ROWS):
    raise ValueError('Constructed study incomplete or contains failures; inspect before reporting.')
NAMES = {
    'elliptical_cylinder_3d': 'Elliptical cylinder',
    'loop_one_branch_3d': 'One branch',
    'loop_two_branches_4d': 'Two branches',
    'planar_loop_control_3d': 'Agreement control',
}

def records(name):
    return [r for r in ROWS if r['dataset'] == name and r['status'] == 'ok']

def values(name, metric):
    return np.array([r[metric] for r in records(name)], dtype=float)

def summary(name, metric, percent=False, decimals=2):
    data = values(name, metric) * (100 if percent else 1)
    return f'{np.mean(data):.{decimals}f} [{np.min(data):.{decimals}f}, {np.max(data):.{decimals}f}]'

def integer_range(name, metric):
    data = values(name, metric)
    return f'{int(min(data))}--{int(max(data))}'

def write_tables(destination):
    gen = destination / 'generated_mechanisms'
    gen.mkdir(parents=True, exist_ok=True)
    cylinder = CFG['datasets'][0]['name']
    macros = {
        'MechanismSeeds': str(len(CFG['fitting_seeds'])),
        'MechanismFitN': str(CFG['n_fit']),
        'MechanismCalN': str(CFG['n_calibration']),
        'MechanismRepresentativeSeed': str(REPORTING['representative_seed']),
        'MechanismFits': str(len(ROWS)),
        'MechanismGraphs': str(2 * len(ROWS)),
        'MechanismCylinderAngle': f"{values(cylinder, 'maximum_principal_angle_deg').mean():.2f}",
        'MechanismCylinderOracleDistance': f"{values(cylinder, 'graph_to_oracle_subspace_distance').mean():.4f}",
        'MechanismCylinderMaxMetricError': f"{values(cylinder, 'candidate_metric_error_max').max():.3f}",
        'MechanismControlAngle': f"{values(CFG['datasets'][-1]['name'], 'maximum_principal_angle_deg').mean():.2f}",
    }
    for method, title in [('pca', 'PCA'), ('cdp', 'CDP')]:
        for metric, label in [('loop_plane_energy', 'Loop'), ('heldout_detour_energy', 'Detour'), ('heldout_variance', 'Variance')]:
            macros['MechanismCylinder' + title + label] = f'{100 * values(cylinder, method + "_" + metric).mean():.2f}'
    for key, filename in REPORTING['figures'].items():
        macros[key] = 'figures/' + filename
    (gen / 'claims.tex').write_text('% Generated from outputs/mechanisms/records.json\n' +
        '\n'.join('\\newcommand{\\' + key + '}{' + value + '}' for key, value in macros.items()) + '\n')

    lines = [r'\begin{tabular}{lrr}', r'\toprule', r'Quantity & PCA & CDP \\', r'\midrule']
    for metric, label in [('loop_plane_energy', 'Loop-plane energy retained'), ('heldout_detour_energy', 'Calibration detour energy retained'), ('heldout_variance', 'Calibration variance retained')]:
        lines.append(label + ' & ' + summary(cylinder, 'pca_' + metric, True) + ' & ' + summary(cylinder, 'cdp_' + metric, True) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (gen / 'cylinder.tex').write_text('\n'.join(lines) + '\n')

    lines = [r'\begin{tabular}{llrrr}', r'\toprule', r'Design & Method & Loop-plane energy retained & Calibration detour energy retained & Calibration variance retained \\', r'\midrule']
    for index, spec in enumerate(CFG['datasets']):
        name = spec['name']
        for method in ['pca', 'cdp']:
            lines.append((NAMES[name] if method == 'pca' else '') + ' & ' + method.upper() + ' & ' +
                         ' & '.join(summary(name, method + '_' + metric, True) for metric in
                                    ['loop_plane_energy', 'heldout_detour_energy', 'heldout_variance']) + r' \\')
        if index < len(CFG['datasets']) - 1:
            lines.append(r'\addlinespace')
    lines += [r'\bottomrule', r'\end{tabular}']
    (gen / 'all_designs.tex').write_text('\n'.join(lines) + '\n')

    lines = [r'\begin{tabular}{lrrrrr}', r'\toprule',
             r'Design & Evaluable & Fitting detours & Calibration detours & $\|P_{\rm graph}-P_{\rm oracle}\|_{\rm op}$ & $e_{.95}$ \\', r'\midrule']
    for spec in CFG['datasets']:
        name = spec['name']
        oracle = spec['kind'] != 'control'
        lines.append(NAMES[name] + f' & {len(records(name))}/{len(CFG["fitting_seeds"])} & ' +
                     integer_range(name, 'fit_admissible_pairs') + ' & ' +
                     integer_range(name, 'calibration_admissible_pairs') + ' & ' +
                     (f"{values(name, 'graph_to_oracle_subspace_distance').mean():.4f}" if oracle else r'\NA') + ' & ' +
                     (f"{values(name, 'candidate_metric_error_p95').mean():.4f}" if oracle else r'\NA') + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (gen / 'diagnostics.tex').write_text('\n'.join(lines) + '\n')
    (gen / 'traceability.json').write_text(json.dumps({
        'raw_records': str(Path('outputs/mechanisms/records.json')),
        'configuration': str(EXPERIMENT.relative_to(ROOT) / 'demonstration_config.json'),
        'summary': REPORTING['summary'], 'macros': macros,
        'figure_mapping': REPORTING['figures'],
        'representative_seed': REPORTING['representative_seed'],
        'record_keys': [[r['dataset'], r['seed'], r['status']] for r in ROWS],
    }, indent=2) + '\n')

def write_figures(destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
        'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    figdir = destination / 'figures'
    figdir.mkdir(parents=True, exist_ok=True)
    seed = REPORTING['representative_seed']
    assert seed == CFG['representative_seed']
    def data(spec):
        return np.load(ROOT / 'outputs/mechanisms/arrays' / f"{spec['name']}_seed{seed}.npz")
    def colors(a):
        c = plt.get_cmap('twilight_shifted')(np.nan_to_num(a['theta']) / (2 * np.pi))
        c[a['group'] == 1] = matplotlib.colors.to_rgba('#49545f', .75)
        c[a['group'] == 2] = matplotlib.colors.to_rgba('#9a7338', .75)
        return c
    def source(ax, a):
        x = a['X_raw']
        if x.shape[1] == 3:
            view = x.copy(); view[:, 2] /= 6
            labels = ['x', 'y', 'z / 6']
        else:
            view = np.column_stack([x[:, 0] + x[:, 3] / 8, x[:, 1], x[:, 2] / 6 + x[:, 3] / 10])
            labels = ['x + w / 8', 'y', 'z / 6 + w / 10']
        ax.scatter(*view.T, c=colors(a), s=1.8, alpha=.75, depthshade=False, rasterized=True)
        ax.view_init(elev=22, azim=-55); ax.set_box_aspect((1, 1, 1.15))
        for axis, label in zip([ax.xaxis, ax.yaxis, ax.zaxis], labels[:2] + ['']):
            axis.set_label_text(label, fontsize=7)
            axis.labelpad = 0
            axis.pane.fill = False
            axis.set_major_locator(MaxNLocator(3))
        ax.tick_params(pad=0, labelsize=6)
        ax.text2D(1.10, .50, labels[2], transform=ax.transAxes,
                  rotation=90, va='center', fontsize=7)
    def embedding(ax, a, method):
        y = a['Y_' + method]
        c = colors(a)
        for mask, alpha in [(a['group'] > 0, .4), (a['group'] == 0, .8)]:
            ax.scatter(y[mask, 0], y[mask, 1], c=c[mask], s=2.4, alpha=alpha, linewidths=0, rasterized=True)
        center = (y.max(0) + y.min(0)) / 2
        radius = max(np.ptp(y, axis=0)) * .56
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.15)
        ax.set_xlabel('Coordinate 1'); ax.set_ylabel('Coordinate 2')
        ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
    def save(fig, key):
        name = REPORTING['figures'][key]
        fig.savefig(figdir / name, metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    spec = CFG['datasets'][0]; a = data(spec)
    fig = plt.figure(figsize=(8.2, 2.9))
    gs = fig.add_gridspec(1, 3, left=.025, right=.99, bottom=.18,
                          top=.83, wspace=.36, width_ratios=[1.1, 1, 1])
    ax = fig.add_subplot(gs[0, 0], projection='3d'); source(ax, a)
    ax.set_title('(a) Elliptical cylinder\nSource display')
    for index, method in enumerate(['pca', 'cdp'], 1):
        ax = fig.add_subplot(gs[0, index]); embedding(ax, a, method)
        ax.set_title(f'({chr(97 + index)}) {method.upper()} projection')
    save(fig, 'FigureMechanismCylinder')

    fig = plt.figure(figsize=(8.2, 5.7))
    gs = fig.add_gridspec(2, 3, left=.025, right=.99, bottom=.10,
                          top=.91, wspace=.36, hspace=.40,
                          width_ratios=[1.1, 1, 1])
    for row, spec in enumerate(CFG['datasets'][1:3]):
        a = data(spec); ax = fig.add_subplot(gs[row, 0], projection='3d'); source(ax, a)
        ax.set_title(f"{spec['dimension']}D, {NAMES[spec['name']].lower()}\nSource display")
        for col, method in enumerate(['pca', 'cdp'], 1):
            ax = fig.add_subplot(gs[row, col]); embedding(ax, a, method); ax.set_title(method.upper())
    save(fig, 'FigureMechanismBranches')

    fig, axes = plt.subplots(2, 4, figsize=(7.8, 4.4), layout='constrained')
    for col, spec in enumerate(CFG['datasets']):
        a = data(spec); theta = np.linspace(0, 2 * np.pi, 500)
        ring = np.zeros((500, spec['dimension']))
        ring[:, 0] = spec.get('a', 1) * np.cos(theta)
        ring[:, 1] = spec.get('b', 1) * np.sin(theta)
        for row, method in enumerate(['pca', 'cdp']):
            ax = axes[row, col]; y = ring @ a['V_' + method]
            ax.scatter(y[:, 0], y[:, 1], c=theta, cmap='twilight_shifted', s=2, linewidths=0, rasterized=True)
            ax.set_aspect('equal'); ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35)
            ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1]); ax.grid(alpha=.15)
            if row == 0: ax.set_title(NAMES[spec['name']], fontsize=8)
            if col == 0: ax.set_ylabel(method.upper())
            if row == 1: ax.set_xlabel('Coordinate 1')
    save(fig, 'FigureMechanismProbes')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', type=Path, default=ROOT / 'outputs/report')
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    write_tables(args.destination)
    if not args.no_figures: write_figures(args.destination)
    print('Generated mechanism tables, macros, traceability, and requested figures.')

if __name__ == '__main__':
    main()
