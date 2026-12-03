#!/usr/bin/env python
# Usage:       python -m scenarios.plot_phase4_scenarios [--scenarios runs/scenarios/phase4_v1]
#                  [--out figures/phase4_scenarios] [--only A,B,C,D] [--ids id1,id2]
# Description: Sanity-check figures for the Phase 4 catalogue (scenarios/generate_phase4.py), for the user's review
#              BEFORE any inversion. One sheet per scenario, filed by family:
#                top row   truth per source over time: East, North, depth, amplitude (dV or opening), shape (Sun69
#                          radius / Okada length), own peak |LOS| vs the noise RMS per date;
#                montages  every epoch of the data as a map (what the methods see), and for noisy scenes the noise-free
#                          signal too. ONE colour scale per sheet = +-(largest |clean| LOS), so the noise level is
#                          visible against the signal (noisy maps are clipped at that scale). x = source position
#                          (amplitude non-zero), o = amplitude 0, black square = reference pixel.
#              Overviews: G vs R source positions per behaviour (+ the 3 reference pixels), and one SNR-ladder sheet
#              per ladder base (rows = noise-free and each SNR on E1, columns = 6 epochs).
#              Reads only the scenario npz + truth json (no generator code), so it is also a first visual check.
# Date:        2026-11-24
import argparse
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SOURCE_COLORS = ['tab:green', 'tab:purple', 'tab:orange']
N_COLS = 6
POSITION = {'mogi': ('xcen', 'ycen', 'd'), 'sun69': ('xcen', 'ycen', 'depth'), 'okada': ('xoff', 'yoff', 'depth')}
AMPLITUDE = {'mogi': ('dV', 'dV (m$^3$)'), 'sun69': ('dV', 'dV (m$^3$)'), 'okada': ('opening', 'Opening (m)')}
SHAPE = {'sun69': ('radius', 'Radius (km)', 1e-3), 'okada': ('length', 'Length (km)', 1e-3)}

# --- Readable names (figures only; the scenario data ids stay as generated) ------------------------------------------
FAMILY_FOLDER = {'A': 'A_single_source', 'B': 'B_multi_source_mogi', 'C': 'C_snr_ladder', 'D': 'D_comsol_noise_free',
                 'E': 'E_separation_sweep'}
FAMILY_TEXT = {'E': 'E: 2-source separation sweep', 'A': 'A: single source', 'B': 'B: multi-source Mogi', 'C': 'C: SNR ladder',
               'D': 'D: COMSOL chamber (non-analytic), noise-free'}
BEHAVIOUR_NAME = {'b2_static': '2sources_static', 'b2_staggered': '2sources_staggered',
                  'b2_opposite': '2sources_opposite', 'b2_pulse': '2sources_pulse', 'b2_moving': '2sources_moving',
                  'b3_static': '3sources_static', 'b3_staggered': '3sources_staggered', 'b3_mixed': '3sources_mixed'}
PROFILE_TEXT = {'linear': 'grows linearly', 'sigmoid': 'switches on gradually mid-stack (sigmoid)',
                'step': 'switches on abruptly mid-stack (step)', 'pulse': 'pulse mid-stack (up, then back down)',
                'deflate': 'deflates linearly'}
MOTION_TEXT = {'static': 'fixed position', 'horizontal': 'moves 4 km horizontally',
               'vertical': 'moves vertically (shallows 2 km)', 'horizvert': 'moves 4 km horizontally and shallows 2 km',
               'radius': 'radius grows 1 -> 2.5 km', 'propagate': 'propagates (length 3 -> 7 km, centroid 1 km up)',
               'lowdipsill': 'low-dip sheet (dip 30), fixed'}
MODEL_TEXT = {'mogi': 'Mogi', 'sun69': 'Sun69 sill', 'okada': 'Okada dike'}
MULTI_TEXT = {
    'b2_static': '2 Mogi, fixed, both inflating',
    'b2_staggered': '2 Mogi: source 1 inflates; source 2 switches on mid-stack',
    'b2_opposite': '2 Mogi: source 1 inflates; source 2 deflates',
    'b2_pulse': '2 Mogi: source 1 inflates; source 2 pulse (up and back down) mid-stack',
    'b2_moving': '2 Mogi: source 1 moves 4 km and shallows while inflating; source 2 inflates',
    'b3_static': '3 Mogi, fixed, all inflating',
    'b3_staggered': '3 Mogi, switching on at 0, 1/3 and 2/3 of the stack',
    'b3_mixed': '3 Mogi: one inflates, one deflates, one moves 4 km while inflating',
}


def behaviour_text(behaviour):
    """Plain-language description of a behaviour name (model_profile_motion for single sources)."""
    if behaviour in MULTI_TEXT:
        return MULTI_TEXT[behaviour]
    parts = behaviour.split('_')
    if len(parts) == 3 and parts[0] in MODEL_TEXT:
        return f"{MODEL_TEXT[parts[0]]}, {MOTION_TEXT.get(parts[2], parts[2])}, {PROFILE_TEXT.get(parts[1], parts[1])}"
    return behaviour


LAYOUT_TEXT = {'G': 'fixed-layout', 'native': 'native', **{f'R{k}': f'random-layout-{k}' for k in range(1, 10)}}
NOISE_NUMBER = {'E1': '1', 'E2': '2', 'E3': '3'}


def readable_behaviour(behaviour):
    return BEHAVIOUR_NAME.get(behaviour, behaviour)


def figure_path(out_root, row):
    """Readable path: <family folder>/<behaviour>/<behaviour>__<layout or SNR>__<noise>.png (see README.txt)."""
    family, behaviour = row['family'], row['behaviour']
    noise_tag = 'noise-free' if row['noise_set'] == 'none' else f"noise-{NOISE_NUMBER[row['noise_set']]}"
    if family == 'D':
        topo = behaviour.split('_')[-1]                                   # comsol_flat / comsol_cone
        cid = row['scenario_id'].split('_cid')[1].split('_')[0]
        return os.path.join(out_root, FAMILY_FOLDER['D'], f'{topo}_surface', f'chamber-{cid}__{topo}.png')
    name = readable_behaviour(behaviour)
    if family == 'E':
        separation = f"sep-{row['separation_km']:g}km"
        middle = LAYOUT_TEXT[row['layout']]
        return os.path.join(out_root, FAMILY_FOLDER['E'], name, separation,
                            f'{name}__{separation}__{middle}__{noise_tag}.png')
    if family == 'C':
        middle = 'SNR-inf' if row['snr'] is None else f"SNR-{row['snr']:g}"
    else:
        middle = LAYOUT_TEXT[row['layout']]
    return os.path.join(out_root, FAMILY_FOLDER[family], name, f'{name}__{middle}__{noise_tag}.png')


README_TEXT = """Phase 4 synthetic scenarios -- sanity-check figures (one sheet per scenario)
==========================================================================

Folders
  A_single_source/<behaviour>/       one source, SNR 4. behaviour = <model>_<time profile>_<motion>:
                                       profile: linear | sigmoid (gradual switch-on) | step (abrupt switch-on)
                                                | pulse (up then down) | deflate
                                       motion:  static | horizontal (4 km) | vertical (shallows 2 km)
                                                | horizvert (both) | radius (Sun69 radius grows)
                                                | propagate (Okada dike lengthens and rises) | lowdipsill
  B_multi_source_mogi/<behaviour>/   2 or 3 Mogi sources, SNR 4
  C_snr_ladder/<behaviour>/          the fixed layout of 4 base scenes at SNR 8, 2, 1, 0.5 and noise-free
                                     (SNR 4 of the same scenes = the fixed-layout sheets in A and B)
  E_separation_sweep/<behaviour>/sep-<d>km/   2 Mogi, starting separation 4, 6, 9, 12, 15, 18, 21 km; fixed pair
                                     (own orientation and depths per separation) x noise 1/2/3 + 3 random (centre,
                                     orientation, depths 2-8 km, move direction) + noise-free
  D_comsol_noise_free/{flat,cone}_surface/   COMSOL chamber fields, noise-free, chamber id in the name
  overview/                          source positions of every behaviour (fixed vs random layout) and
                                     one SNR-ladder sheet per base scene

File names   <behaviour>__<layout or SNR>__<noise>.png
  fixed-layout    source positions chosen by hand (reproducible, easy to read)
  random-layout-1..6  six INDEPENDENT random draws (position, depth, move direction, Okada strike), each with
                  its own noise realisation (1, 2, 3, 1, 2, 3)
  noise-1/2/3     noise realisation 1/2/3 = three different windows of real Marapi S1 TA69 noise
                  (ERA5 + turbulence; data ids E1/E2/E3), each with its own 30 dates and reference pixel
  noise-free      no noise added
  SNR-x           each source's own peak |LOS| / RMS of the noise (all dates and pixels)

Each sheet
  top row    true parameters per source over time (position, depth, amplitude, shape, own peak vs noise RMS)
  maps       every epoch of the data (what the methods see); for noisy scenes the noise-free signal below it.
             One colour scale per sheet = +-largest noise-free |LOS| (noisy maps clipped), so the noise is seen
             against the signal. x = source position, o = amplitude 0, black square = reference pixel.
  The title gives the scenario id used by the pipeline (data file runs/scenarios/phase4_v3/<id>.npz).
"""


def load(scenario_dir, scenario_id):
    """Scenario npz arrays (LOS in mm) + truth dict."""
    npz_path = os.path.join(scenario_dir, f'{scenario_id}.npz')
    truth_path = os.path.join(scenario_dir, f'{scenario_id}_truth.json')
    for path in (npz_path, truth_path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    with np.load(npz_path) as handle:
        data = dict(x_km=handle['x_m'] / 1e3, y_km=handle['y_m'] / 1e3, dates=[str(d) for d in handle['dates']],
                    obs_mm=handle['los_asc_m'].astype(np.float64) * 1e3,
                    clean_mm=handle['clean_los_asc_m'].astype(np.float64) * 1e3,
                    ref_pixel=tuple(int(v) for v in handle['ref_pixel']))
    with open(truth_path) as handle:
        truth = json.load(handle)
    return data, truth


def image_kwargs(data, vmax):
    """imshow arguments that put North up whatever the row order of the grid (TA69 north-first, COMSOL south-first)."""
    x_km, y_km = data['x_km'], data['y_km']
    extent = [x_km.min(), x_km.max(), y_km.min(), y_km.max()]
    origin = 'upper' if y_km[0] > y_km[-1] else 'lower'
    return dict(cmap='RdBu_r', vmin=-vmax, vmax=vmax, extent=extent, origin=origin, interpolation='nearest')


def mark_sources(ax, data, truth, t):
    """Source positions on date t (x active, o amplitude 0) and the reference pixel."""
    for index, source in enumerate(truth['sources']):
        names = source['param_names']
        params = source['params'][t]
        x_name, y_name, _ = POSITION[source['model']]
        amplitude = params[names.index(AMPLITUDE[source['model']][0])]
        ax.plot(params[names.index(x_name)] / 1e3, params[names.index(y_name)] / 1e3,
                marker='x' if amplitude != 0 else 'o', mfc='none', ms=7, mew=1.6,
                color=SOURCE_COLORS[index % len(SOURCE_COLORS)])
    row, col = data['ref_pixel']
    if row >= 0:
        ax.plot(data['x_km'][col], data['y_km'][row], 's', color='k', ms=4)
    ax.set_xticks([]); ax.set_yticks([])


def montage(fig, grid_spec, row0, data, truth, cube_mm, label, vmax):
    """All epochs of one cube as a N_COLS-wide grid of maps starting at grid row row0; returns the last image."""
    tau = truth.get('catalogue', {}).get('tau', [np.nan] * len(data['dates']))
    image = None
    for t, date in enumerate(data['dates']):
        ax = fig.add_subplot(grid_spec[row0 + t // N_COLS, t % N_COLS])
        image = ax.imshow(cube_mm[t], **image_kwargs(data, vmax))
        mark_sources(ax, data, truth, t)
        ax.set_title(f'{label} {date} (tau {tau[t]:.2f})', fontsize=7)
    return image


def truth_panels(fig, grid_spec, data, truth):
    """Top row: truth time series per source, or the COMSOL reference for family D."""
    dates = np.array([np.datetime64(f'{d[:4]}-{d[4:6]}-{d[6:]}') for d in data['dates']])
    noise = truth.get('noise', {})
    if not truth['sources']:                                      # COMSOL: no analytic truth
        ref = truth['comsol_reference']
        ax = fig.add_subplot(grid_spec[0, 0:2])
        ax.plot(dates, np.array(ref['dV_cavity_m3_per_date']), 'o-', ms=3, color='k')
        ax.set_xlabel('Date'); ax.set_ylabel('Cavity dV (m$^3$)'); ax.tick_params(axis='x', rotation=45)
        ax = fig.add_subplot(grid_spec[0, 2:4])
        ax.plot(dates, np.abs(data['clean_mm']).reshape(len(dates), -1).max(axis=1), 'o-', ms=3, color='k')
        ax.set_xlabel('Date'); ax.set_ylabel('Peak |LOS| (mm)'); ax.tick_params(axis='x', rotation=45)
        ax = fig.add_subplot(grid_spec[0, 4:6]); ax.axis('off')
        centroid_km = -ref['z_centroid_m'] / 1e3
        top_km, bottom_km = -ref['z_top_m'] / 1e3, -ref['z_bot_m'] / 1e3
        info_lines = ['COMSOL chamber cid %d (%s, %s)' % (ref['cid'], ref['topo'], ref['kind']),
                      'axis at (0, 0) km',
                      'centroid depth %.2f km' % centroid_km,
                      'top %.2f km, bottom %.2f km' % (top_km, bottom_km),
                      'max width %.2f km' % (ref['width_max_m'] / 1e3),
                      'final cavity dV %.3g m^3' % ref['dV_cavity_m3_final'],
                      'final peak |LOS| %.1f mm' % ref['peak_los_mm_final'],
                      'noise-free; methods fit K = 1 Mogi']
        ax.text(0, 0.95, '\n'.join(info_lines), fontsize=9, va='top', family='monospace')
        return
    panels = [('East (km)', lambda s, n: np.array(s['params'])[:, n.index(POSITION[s['model']][0])] / 1e3),
              ('North (km)', lambda s, n: np.array(s['params'])[:, n.index(POSITION[s['model']][1])] / 1e3),
              ('Depth (km)', lambda s, n: np.array(s['params'])[:, n.index(POSITION[s['model']][2])] / 1e3),
              ('Amplitude', None), ('Shape', None), ('Own peak |LOS| (mm)', None)]
    for col, (ylabel, getter) in enumerate(panels):
        ax = fig.add_subplot(grid_spec[0, col])
        for index, source in enumerate(truth['sources']):
            names, model = source['param_names'], source['model']
            color = SOURCE_COLORS[index % len(SOURCE_COLORS)]
            label = f"src {index + 1} {model} ({truth['catalogue']['profiles'][index]})"
            if getter is not None:
                values = getter(source, names)
            elif ylabel == 'Amplitude':
                values = np.array(source['params'])[:, names.index(AMPLITUDE[model][0])]
                ylabel_here = ' / '.join(sorted({AMPLITUDE[s['model']][1] for s in truth['sources']}))
                ax.set_ylabel(ylabel_here)
            elif ylabel == 'Shape':
                if model not in SHAPE:
                    continue
                name, shape_label, scale = SHAPE[model]
                values = np.array(source['params'])[:, names.index(name)] * scale
                ax.set_ylabel(shape_label)
            else:
                values = np.array(source['peak_los_mm'])
            ax.plot(dates, values, 'o-', ms=3, color=color, label=label)
        if ylabel == 'Own peak |LOS| (mm)':
            if noise.get('rms_mm', 0) > 0:
                ax.plot(dates, noise['per_date_rms_mm'], 's:', ms=2, color='gray', label='noise RMS per date')
                ax.axhline(noise['rms_mm'], color='gray', lw=0.8, ls='--', label='noise RMS (all dates)')
            ax.legend(fontsize=6)
        if col == 0:
            ax.legend(fontsize=6)
        if ylabel not in ('Amplitude', 'Shape'):
            ax.set_ylabel(ylabel)
        if ylabel == 'Shape' and not any(s['model'] in SHAPE for s in truth['sources']):
            ax.text(0.5, 0.5, 'no shape change\n(Mogi)', ha='center', va='center', transform=ax.transAxes, fontsize=8)
            ax.set_yticks([])
        ax.set_xlabel('Date'); ax.tick_params(axis='x', rotation=45, labelsize=7)


def scenario_sheet(path, data, truth):
    """One sheet per scenario (see header)."""
    noisy = truth['noise'].get('rms_mm', 0) > 0
    n_dates = len(data['dates'])
    rows_per_montage = int(np.ceil(n_dates / N_COLS))
    n_rows = 1 + rows_per_montage * (2 if noisy else 1)
    fig = plt.figure(figsize=(2.6 * N_COLS + 1.2, 2.5 * n_rows + 1.0))
    grid_spec = fig.add_gridspec(n_rows, N_COLS + 1, width_ratios=[1] * N_COLS + [0.08],
                                 height_ratios=[1.3] + [1] * (n_rows - 1))
    truth_panels(fig, grid_spec, data, truth)
    vmax = max(float(np.abs(data['clean_mm']).max()), 1e-6)
    image = montage(fig, grid_spec, 1, data, truth, data['obs_mm'], 'data' if noisy else 'data (noise-free)', vmax)
    if noisy:
        montage(fig, grid_spec, 1 + rows_per_montage, data, truth, data['clean_mm'], 'noise-free', vmax)
    colorbar_ax = fig.add_subplot(grid_spec[1:, N_COLS])
    fig.colorbar(image, cax=colorbar_ax, label='LOS displacement (mm, + toward satellite)')
    catalogue, noise = truth['catalogue'], truth['noise']
    snr = noise.get('snr_target')
    family = catalogue['family']
    if family == 'D':
        description = 'COMSOL chamber, linear growth'
        layout_text = 'native 201 x 201 grid'
    else:
        description = behaviour_text(catalogue['behaviour'])
        if family == 'E':
            depths_km = [source['params'][0][2] / 1e3 for source in truth['sources']]
            description += (f", starting separation {catalogue['separation_km']:g} km, depths "
                            f"{depths_km[0]:.1f} and {depths_km[1]:.1f} km")
        layout_text = LAYOUT_TEXT[catalogue['layout']].replace('-', ' ')
    noise_set = noise.get('set', 'none')
    noise_text = 'noise-free' if noise_set == 'none' else (
        f"noise realisation {NOISE_NUMBER[noise_set]} ({noise_set}, x{noise.get('scale', 0):.2f}), "
        f"RMS {noise.get('rms_mm', 0):.1f} mm, SNR {'inf' if snr is None else f'{snr:g}'}")
    fig.suptitle(f"{FAMILY_TEXT[family]}  |  {description}  |  {layout_text}  |  {noise_text}  |  vbICA: "
                 f"{catalogue['vbica_plan']}\n"
                 f"maps: {'data (upper block), noise-free signal (lower block)' if noisy else 'data'}; colour scale "
                 f"+-{vmax:.1f} mm (largest noise-free |LOS|; data clipped); x = source, o = amplitude 0, black "
                 f"square = reference pixel  |  scenario id {truth['scenario_id']}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=80)
    plt.close(fig)


def layout_overview(path, index_rows, scenario_dir):
    """G (open) vs R (filled) source positions for every A/B behaviour, with the three reference pixels."""
    behaviours = sorted({(r['family'], r['behaviour']) for r in index_rows if r['family'] in ('A', 'B')})
    n_cols = 7
    n_rows = int(np.ceil(len(behaviours) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.4 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for ax, (family, behaviour) in zip(axes.ravel(), behaviours):
        ax.axis('on')
        rows_here = [r for r in index_rows if r['family'] == family and r['behaviour'] == behaviour]
        for set_id in ('E1', 'E2', 'E3'):
            data, _ = load(scenario_dir, f'{family}_{behaviour}_G_{set_id}')
            row, col = data['ref_pixel']
            ax.plot(data['x_km'][col], data['y_km'][row], 's', color='k', ms=4)
        layouts_here = ['G'] + sorted({r['layout'] for r in rows_here if r['layout'] != 'G'})
        for layout in layouts_here:
            fill = 'none' if layout == 'G' else None
            scenario_id = next(r['scenario_id'] for r in rows_here if r['layout'] == layout)
            data, truth = load(scenario_dir, scenario_id)
            for index, source in enumerate(truth['sources']):
                names = source['param_names']
                x_name, y_name, _ = POSITION[source['model']]
                params = np.array(source['params'])
                color = SOURCE_COLORS[index % len(SOURCE_COLORS)]
                ax.plot(params[:, names.index(x_name)] / 1e3, params[:, names.index(y_name)] / 1e3, '-', color=color)
                ax.plot(params[-1, names.index(x_name)] / 1e3, params[-1, names.index(y_name)] / 1e3, 'o',
                        ms=7 if layout == 'G' else 5, color=color, mfc=fill if fill else color,
                        label=(f'fixed src {index + 1}' if layout == 'G' else
                               (f'random src {index + 1}' if layout == 'R1' else None)))
        ax.add_patch(plt.Rectangle((-15, -15), 30, 30, fill=False, ls='--', color='gray'))
        ax.set_xlim(data['x_km'].min(), data['x_km'].max()); ax.set_ylim(data['y_km'].min(), data['y_km'].max())
        ax.set_aspect('equal')
        ax.set_title(f'{FAMILY_FOLDER[family]}\n{readable_behaviour(behaviour)}', fontsize=9)
        ax.set_xlabel('East (km)'); ax.set_ylabel('North (km)')
        if family == 'B':
            ax.legend(fontsize=6)
    fig.suptitle('Source positions (line = path over time, marker = last date): fixed layout = open, 6 random '
                 'layouts = filled; black squares = reference pixels of noise 1/2/3; dashed = prior box +-15 km')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def ladder_sheet(path, base, scenario_dir):
    """Rows = noise-free, SNR 8, 4, 2, 1, 0.5 (E1); columns = 6 epochs; colour scale = +-largest |clean|."""
    family = 'B' if base.startswith('b') else 'A'
    rows = [('noise-free', f'C_{base}_G_nonoise'), ('SNR 8', f'C_{base}_G_snr8p0_E1'), ('SNR 4', f'{family}_{base}_G_E1'),
            ('SNR 2', f'C_{base}_G_snr2p0_E1'), ('SNR 1', f'C_{base}_G_snr1p0_E1'), ('SNR 0.5', f'C_{base}_G_snr0p5_E1')]
    data0, _ = load(scenario_dir, rows[0][1])
    picks = np.linspace(0, len(data0['dates']) - 1, 6).round().astype(int)
    vmax = float(np.abs(data0['clean_mm']).max())
    fig, axes = plt.subplots(len(rows), len(picks) + 1, figsize=(2.6 * len(picks) + 1, 2.5 * len(rows)),
                             gridspec_kw=dict(width_ratios=[1] * len(picks) + [0.08]))
    for row_index, (label, scenario_id) in enumerate(rows):
        data, truth = load(scenario_dir, scenario_id)
        for col, t in enumerate(picks):
            ax = axes[row_index, col]
            image = ax.imshow(data['obs_mm'][t], **image_kwargs(data, vmax))
            mark_sources(ax, data, truth, t)
            ax.set_title(f'{label}  {data["dates"][t]}', fontsize=8)
        axes[row_index, -1].axis('off')
    fig.colorbar(image, ax=axes[:, -1], fraction=1.0, label='LOS displacement (mm, + toward satellite)')
    fig.suptitle(f'SNR ladder: {readable_behaviour(base)} -- {behaviour_text(base)}\n(fixed layout, '
                 f'noise realisation 1; colour scale +-{vmax:.1f} mm, data clipped)')
    fig.savefig(path, dpi=90, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Phase 4 scenario sanity-check figures (PNG)')
    parser.add_argument('--scenarios', default='runs/scenarios/phase4_v3')
    parser.add_argument('--out', default='figures/phase4_v3_scenario_figures')
    parser.add_argument('--only', default='A,B,C,D')
    parser.add_argument('--ids', default='', help='comma list of scenario ids (default: all of --only)')
    args = parser.parse_args()
    scenario_dir = args.scenarios if os.path.isabs(args.scenarios) else os.path.join(REPO_ROOT, args.scenarios)
    out_root = args.out if os.path.isabs(args.out) else os.path.join(REPO_ROOT, args.out)
    index_path = os.path.join(scenario_dir, 'catalogue_index.json')
    if not os.path.exists(index_path):
        raise FileNotFoundError(index_path)
    with open(index_path) as handle:
        index_rows = json.load(handle)['scenarios']
    families = set(args.only.split(','))
    wanted = [r for r in index_rows if r['family'] in families]
    if args.ids:
        ids = set(args.ids.split(','))
        wanted = [r for r in wanted if r['scenario_id'] in ids]
    t_start = time.time()

    print(f'[1/3] Scenario sheets: {len(wanted)} -> {out_root}/<family folder>/<behaviour>/')
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, 'README.txt'), 'w') as handle:
        handle.write(README_TEXT)
    for count, row in enumerate(wanted, start=1):
        sheet_path = figure_path(out_root, row)
        os.makedirs(os.path.dirname(sheet_path), exist_ok=True)
        data, truth = load(scenario_dir, row['scenario_id'])
        if count == 1:
            print(f"  first scenario: obs shape={data['obs_mm'].shape}, dtype={data['obs_mm'].dtype}")
        scenario_sheet(sheet_path, data, truth)
        if count % 20 == 0 or count == len(wanted):
            print(f'  {count}/{len(wanted)}  ({time.time() - t_start:.0f}s)')

    overview_dir = os.path.join(out_root, 'overview')
    os.makedirs(overview_dir, exist_ok=True)
    # Shared overview sheets only in the job that renders family A (or C): parallel per-family jobs must not race
    if not args.ids and 'A' in families and {'A', 'B'} <= {r['family'] for r in index_rows}:
        print('[2/3] Layout overview...')
        layout_overview(os.path.join(overview_dir, 'source_positions__fixed_vs_random_layout.png'), index_rows,
                        scenario_dir)
    if not args.ids and 'C' in families and 'C' in {r['family'] for r in index_rows}:
        print('[3/3] SNR-ladder sheets...')
        for base in sorted({r['behaviour'] for r in index_rows if r['family'] == 'C'}):
            ladder_sheet(os.path.join(overview_dir, f'snr_ladder__{readable_behaviour(base)}.png'), base, scenario_dir)
    print(f'Done. Output saved to {out_root}  ({time.time() - t_start:.0f}s)')


if __name__ == '__main__':
    main()
