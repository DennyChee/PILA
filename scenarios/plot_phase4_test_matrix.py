#!/usr/bin/env python
# Usage:       python -m scenarios.plot_phase4_test_matrix [--scenarios runs/scenarios/phase4_v3]
#                  [--out figures/phase4_v3_scenario_figures/overview/scenario_test_matrix.png]
# Description: ONE reference figure for the Phase 4 catalogue: a single table with every scenario group as a row
#              (family, model, number of sources, time profile, motion, layouts, noise/SNR, scenario count) and the
#              five inversion methods as columns (green tick = run, red cross = not run, with the reason).
#              Counts and the vbICA plan are read from catalogue_index.json, so the figure always matches the data.
# Date:        2026-11-24
import argparse
import collections
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

PROFILE = {'linear': 'linear growth', 'sigmoid': 'sigmoid (gradual switch-on)', 'step': 'step (abrupt switch-on)',
           'pulse': 'pulse (up, then down)', 'deflate': 'linear deflation'}
MOTION = {'static': 'static', 'horizontal': 'horizontal 4 km', 'vertical': 'vertical (shallows 2 km)',
          'horizvert': 'horizontal 4 km + vertical 2 km', 'radius': 'radius grows 1 -> 2.5 km',
          'propagate': 'propagating (length 3 -> 7 km, rises 1 km)', 'lowdipsill': 'static, low-dip sheet (dip 30 deg)'}
MODEL = {'mogi': 'Mogi', 'sun69': 'Sun69 sill', 'okada': 'Okada dike'}
MULTI = {  # behaviour: (K, time profiles, motion)
    'b2_static': (2, 'both linear growth', 'both static'),
    'b2_staggered': (2, 'src1 linear; src2 sigmoid switch-on', 'both static'),
    'b2_opposite': (2, 'src1 linear; src2 linear deflation', 'both static'),
    'b2_pulse': (2, 'src1 linear; src2 pulse', 'both static'),
    'b2_moving': (2, 'both linear growth', 'src1 horiz. 4 km + vert. 2 km; src2 static'),
    'b3_static': (3, 'all linear growth', 'all static'),
    'b3_staggered': (3, 'src1 linear; src2/3 sigmoid at 1/3, 2/3', 'all static'),
    'b3_mixed': (3, 'src1 linear; src2 deflation; src3 linear', 'src3 horiz. 4 km; others static'),
}
METHODS = ['PILA\nstandard', 'PILA\nK=2 recipe', 'MCMC\n(per date)', 'vbICA\nS-mode', 'vbICA\nT-mode']
COLUMNS = ['Family', 'Model', 'K', 'Time profile', 'Motion', 'Layouts', 'Noise / SNR', 'Scen.'] + METHODS
FAMILY_LABEL = {'A': 'A single source', 'B': 'B multi-source', 'C': 'C SNR ladder', 'D': 'D COMSOL',
                'E': 'E separation sweep'}
FAMILY_SHADE = {'A': '#f3f6fb', 'B': '#f6f3fb', 'C': '#f3fbf5', 'D': '#fbf6f0', 'E': '#fbf3f5'}
YES, NO = '✓', '✗'


def build_rows(index_rows):
    """Table rows (list of dicts) grouped by family / behaviour (C split into noisy and noise-free)."""
    groups = collections.OrderedDict()
    for row in index_rows:
        family, behaviour = row['family'], row['behaviour']
        noisy = row['snr'] is not None
        key = (family, behaviour, noisy) if family == 'C' else (family, behaviour)
        groups.setdefault(key, []).append(row)
    table = []
    order = {'A': 0, 'B': 1, 'E': 2, 'C': 3, 'D': 4}
    model_order = {'mogi': 0, 'sun69': 1, 'okada': 2}
    motion_order = list(MOTION)
    profile_order = list(PROFILE)

    def sort_key(key):
        family, behaviour = key[0], key[1]
        if family in ('A', 'C') and behaviour.split('_')[0] in MODEL:
            model, prof, motion = behaviour.split('_')
            return (order[family], model_order[model], motion_order.index(motion), profile_order.index(prof),
                    0 if len(key) < 3 or key[2] else 1)
        if behaviour in MULTI:
            return (order[family], 9, list(MULTI).index(behaviour), 0, 0 if len(key) < 3 or key[2] else 1)
        return (order[family], 10, behaviour, 0, 0)

    for key in sorted(groups, key=sort_key):
        rows = groups[key]
        family, behaviour = key[0], key[1]
        n = len(rows)
        plans = {r['vbica_plan'] for r in rows}
        n_free = sum(r['snr'] is None for r in rows)
        if family == 'D':
            cell = dict(model='COMSOL chamber (fit: 1 Mogi)', k='1', profile='linear growth',
                        motion=f"static ({behaviour.split('_')[1]} surface)", layouts='40 chambers', noise='noise-free')
        elif behaviour in MULTI:
            k, prof, motion = MULTI[behaviour]
            cell = dict(model='Mogi', k=str(k), profile=prof, motion=motion)
        else:
            model, prof, motion = behaviour.split('_')
            cell = dict(model=MODEL[model], k='1', profile=PROFILE[prof], motion=MOTION[motion])
        if family == 'E':
            seps = sorted({r['separation_km'] for r in rows})
            cell['motion'] = (cell['motion'].replace('src1 horiz. 4 km + vert. 2 km; src2 static', 'src1 moves 4 km, up 2 km')
                              + '; start sep. ' + ', '.join(f'{v:g}' for v in seps) + ' km')
            cell['layouts'] = 'per sep.: fixed + 3 random + noise-free'
            cell['noise'] = 'SNR 4 + noise-free'
        elif family in ('A', 'B'):
            cell['layouts'] = 'fixed + 6 random' + (' + fixed noise-free' if n_free else '')
            cell['noise'] = 'SNR 4' + (' + noise-free' if n_free else '')
        elif family == 'C':
            cell['layouts'] = 'fixed'
            cell['noise'] = 'SNR 8, 2, 1, 0.5' if key[2] else 'noise-free'
        multi = behaviour in MULTI
        pila_k2 = (YES if multi else NO + ' (K = 1)')
        if plans == {'skip_rank1'}:
            vb_s = vb_t = NO + ' (1 pattern)'
        elif plans == {'smode_only_N1'}:
            vb_s, vb_t = YES + ' (N = 1)', NO + ' (1 time course)'
        elif 'smode_only_N1' in plans:
            vb_s, vb_t = YES, YES + ' (' + NO + ' noise-free)'
        else:
            vb_s = vb_t = YES
        cell.update(family=family, n=str(n), methods=[YES, pila_k2, YES, vb_s, vb_t])
        table.append(cell)
    return table


def draw(table, out_path, n_total, method_totals):
    """Render the single table figure."""
    n_rows = len(table)
    col_widths = [1.6, 1.9, 0.35, 2.35, 3.9, 2.45, 1.5, 0.5] + [0.95] * 5
    fig_width = sum(col_widths) + 0.4
    row_h = 0.26
    fig_height = row_h * (n_rows + 4) + 1.2
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.set_xlim(0, sum(col_widths)); ax.set_ylim(n_rows + 3, -1.6); ax.axis('off')
    x_edges = [0]
    for width in col_widths:
        x_edges.append(x_edges[-1] + width)
    # header
    for j, name in enumerate(COLUMNS):
        ax.add_patch(plt.Rectangle((x_edges[j], -1.2), col_widths[j], 1.2, color='#2f3e55'))
        ax.text(x_edges[j] + col_widths[j] / 2, -0.6, name, ha='center', va='center', color='white', fontsize=8.5,
                fontweight='bold')
    previous_family = None
    for i, cell in enumerate(table):
        family = cell['family']
        ax.add_patch(plt.Rectangle((0, i), x_edges[-1], 1, color=FAMILY_SHADE[family], lw=0))
        if family != previous_family:
            ax.plot([0, x_edges[-1]], [i, i], color='#2f3e55', lw=1.2)
        values = [FAMILY_LABEL[family] if family != previous_family else '', cell['model'], cell['k'],
                  cell['profile'], cell['motion'], cell['layouts'], cell['noise'], cell['n']]
        for j, text in enumerate(values):
            centred = j in (2, 7)
            ax.text(x_edges[j] + (col_widths[j] / 2 if centred else 0.06), i + 0.5, text,
                    ha='center' if centred else 'left', va='center', fontsize=7.5,
                    fontweight='bold' if j == 0 else 'normal')
        for m, mark in enumerate(cell['methods']):
            j = 8 + m
            good = mark.startswith(YES)
            ax.text(x_edges[j] + col_widths[j] / 2, i + 0.5, mark, ha='center', va='center',
                    fontsize=10 if len(mark) == 1 else 7, color='#1a7f37' if good else '#c62828', fontweight='bold')
        ax.plot([0, x_edges[-1]], [i + 1, i + 1], color='#d0d0d0', lw=0.4)
        previous_family = family
    # totals row
    y = n_rows
    ax.add_patch(plt.Rectangle((0, y), x_edges[-1], 1, color='#e3e7ee', lw=0))
    ax.plot([0, x_edges[-1]], [y, y], color='#2f3e55', lw=1.2)
    ax.text(0.06, y + 0.5, 'Total scenarios run', va='center', fontsize=8, fontweight='bold')
    ax.text(x_edges[7] + col_widths[7] / 2, y + 0.5, str(n_total), ha='center', va='center', fontsize=8,
            fontweight='bold')
    for m, total in enumerate(method_totals):
        j = 8 + m
        ax.text(x_edges[j] + col_widths[j] / 2, y + 0.5, str(total), ha='center', va='center', fontsize=8,
                fontweight='bold')
    for x in x_edges:
        ax.plot([x, x], [-1.2, n_rows + 1], color='#b8b8b8', lw=0.4)
    notes = ('All methods: oracle K, same prior box, 8 restarts (lowest own misfit), no truth start, no per-date offset. '
             'Per behaviour in A/B: fixed layout x noise 1/2/3 + 6 independent random layouts (noise cycling 1/2/3); '
             'SNR = own peak 56.9 mm / noise RMS.\n'
             'vbICA: N = 5 (capped at data rank), 8 seeds, ICs grouped by hand + overlap_cluster, each group inverted per '
             'date with the same MCMC; S-mode when sources differ in space, T-mode when they differ in time. '
             'PILA K=2 recipe: multi-source Mogi only (untested on K = 3).')
    ax.text(0, n_rows + 1.4, notes, va='top', fontsize=7.2, wrap=True)
    ax.set_title(f'Phase 4 synthetic scenarios and inversion tests ({n_total} scenarios; '
                 f'{YES} = run, {NO} = not run)', fontsize=12, fontweight='bold', loc='left')
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Phase 4 scenario x method test-matrix figure (PNG)')
    parser.add_argument('--scenarios', default='runs/scenarios/phase4_v3')
    parser.add_argument('--out', default='figures/phase4_v3_scenario_figures/overview/scenario_test_matrix.png')
    args = parser.parse_args()
    scenario_dir = args.scenarios if os.path.isabs(args.scenarios) else os.path.join(REPO_ROOT, args.scenarios)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(REPO_ROOT, args.out)
    index_path = os.path.join(scenario_dir, 'catalogue_index.json')
    if not os.path.exists(index_path):
        raise FileNotFoundError(index_path)
    print(f'[1/2] Reading {index_path}...')
    with open(index_path) as handle:
        index_rows = json.load(handle)['scenarios']
    table = build_rows(index_rows)
    totals = [0] * 5
    for cell in table:
        for m, mark in enumerate(cell['methods']):
            totals[m] += int(cell['n']) if mark.startswith(YES) else 0
    assert sum(int(c['n']) for c in table) == len(index_rows), 'row counts do not add up to the catalogue'
    print(f'  {len(table)} table rows, {len(index_rows)} scenarios, runs per method {totals}')
    print(f'[2/2] Drawing {out_path}...')
    draw(table, out_path, len(index_rows), totals)
    print(f'Done. Output saved to {out_path}')


if __name__ == '__main__':
    main()
