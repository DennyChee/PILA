#!/usr/bin/env python
# Usage:       from synthetic.trajectories import build_trajectory, profile_linear
#                  names, params = build_trajectory('sun69', n_epochs=25,
#                                                   start={...}, end={...},
#                                                   profile='sigmoid')
# Description: Build per-epoch PHYSICAL source-parameter trajectories for the
#              synthetic generator. Two scenario styles:
#                * static_buildup : source geometry fixed, amplitude (dV / opening)
#                                   ramps from ~0 to a peak  -> a cumulative
#                                   inflation time-series (epoch 0 ~ quiescent).
#                * moving_source  : any/all parameters vary epoch-to-epoch (lateral
#                                   migration, deepening, growing volume).
#              All parameters are returned in SI units (m, m^3, degrees), in the
#              order PILA's rescale() expects, so the generator and evaluator agree.
# Scientific note: the real MintPy time-series is CUMULATIVE LOS referenced to
#              epoch 0, so a trajectory whose amplitude starts near zero at epoch 0
#              mimics deformation accumulating from a quiescent baseline.
# Date:        2026-06-22

import numpy as np

from synthetic.forward_numpy import FORWARD_MODELS


# --- Interpolation profiles (fraction 0->1 across n epochs) -----------------
def profile_linear(n_epochs):
    """Linear ramp from 0 (epoch 0) to 1 (last epoch)."""
    if n_epochs == 1:
        return np.array([1.0])
    return np.linspace(0.0, 1.0, n_epochs)


def profile_sigmoid(n_epochs, steepness=8.0):
    """
    Smooth S-shaped ramp from ~0 to ~1, normalized to hit exactly [0, 1].

    Mimics an eruption that accelerates then saturates. `steepness` controls how
    sharp the onset is (larger = more step-like).
    """
    if n_epochs == 1:
        return np.array([1.0])
    t = np.linspace(-1.0, 1.0, n_epochs)
    s = 1.0 / (1.0 + np.exp(-steepness * t))
    s = (s - s[0]) / (s[-1] - s[0])               # renormalize to [0, 1]
    return s


PROFILES = {'linear': profile_linear, 'sigmoid': profile_sigmoid}


def _resolve_profile_name(profile, param_name):
    """
    Pick the profile name for one parameter from the `profile` argument.

    `profile` may be a single string (applied to every parameter) or a dict
    {param_name: profile_name} with an optional 'default' key as the fallback.
    """
    if isinstance(profile, str):
        name = profile                                   # global profile for all params
    elif isinstance(profile, dict):
        name = profile.get(param_name, profile.get('default'))  # per-param, then default
    else:
        raise TypeError(f"profile must be str or dict, got {type(profile).__name__}")
    if name is None:
        raise ValueError(f"No profile for parameter '{param_name}' and no 'default' key")
    if name not in PROFILES:
        raise ValueError(f"Unknown profile '{name}'; choose from {list(PROFILES)}")
    return name


# --- Trajectory builder -----------------------------------------------------
def build_trajectory(model_name, n_epochs, start, end, profile='sigmoid'):
    """
    Interpolate each parameter from `start` to `end` over n_epochs.

    Parameters
    ----------
    model_name : str          'mogi' | 'sun69' | 'okada'.
    n_epochs   : int          number of epochs in the synthetic stack.
    start, end : dict          physical SI params at epoch 0 and the last epoch.
                               Keys must be the model's parameter names
                               (FORWARD_MODELS[model_name][1]). For a static-buildup
                               scenario set geometry keys equal in start and end and
                               only ramp the amplitude (dV / opening).
    profile    : str | dict    'linear' or 'sigmoid'. A single string applies to every
                               parameter (backward-compatible). A dict maps individual
                               parameter names to profile names, with an optional
                               'default' key as the fallback for unlisted params. This
                               lets geometry migrate (e.g. linearly) while amplitude
                               ramps on a different curve (e.g. sigmoid).

                               SCIENTIFIC CONSTRAINT (Okada fixed-tip dike): if you want a
                               propagating dike whose trailing tip stays fixed while the
                               length grows, `xoff`, `yoff`, and `length` MUST share the
                               same profile. The fixed-tip relation
                               centroid = tip + (length/2) * strike_dir is affine, so it
                               only holds at every epoch when those three interpolate
                               together (any profile is fine as long as it is the SAME
                               one). The amplitude (`opening`) may use a different profile.

    Returns
    -------
    param_names : list[str]                 physical parameter names, in order.
    params_per_epoch : np.ndarray [n_epoch, n_param]  physical SI values per epoch.
    """
    if model_name not in FORWARD_MODELS:
        raise ValueError(f"Unknown model '{model_name}'")
    param_names = FORWARD_MODELS[model_name][1]

    missing = [k for k in param_names if k not in start or k not in end]
    if missing:
        raise ValueError(f"start/end missing parameter(s) {missing} for {model_name}; "
                         f"need all of {param_names}")

    # Build the 0->1 ramp PER PARAMETER so geometry and amplitude can ramp differently.
    params = np.zeros((n_epochs, len(param_names)), dtype=np.float64)
    for j, name in enumerate(param_names):
        prof_name = _resolve_profile_name(profile, name)
        frac = PROFILES[prof_name](n_epochs)           # [n_epoch], 0->1
        v0, v1 = float(start[name]), float(end[name])
        params[:, j] = v0 + frac * (v1 - v0)           # per-epoch interpolation
    return param_names, params


def static_buildup(model_name, n_epochs, geometry, amplitude_key,
                   amp_start, amp_end, profile='sigmoid'):
    """
    Convenience wrapper: fixed geometry, single amplitude parameter ramped.

    Parameters
    ----------
    model_name    : str         'mogi' | 'sun69' | 'okada'.
    n_epochs      : int
    geometry      : dict         fixed physical params (everything except the
                                 amplitude key).
    amplitude_key : str          parameter to ramp ('dV' for mogi/sun69,
                                 'opening' for okada).
    amp_start, amp_end : float   amplitude at epoch 0 and last epoch (SI).
    profile       : str

    Returns
    -------
    param_names, params_per_epoch  (see build_trajectory).
    """
    start = dict(geometry); start[amplitude_key] = amp_start
    end = dict(geometry);   end[amplitude_key] = amp_end
    return build_trajectory(model_name, n_epochs, start, end, profile)


# --- Irregular acquisition dates + real-time magma-flux history -------------
DAYS_PER_YEAR = 365.25   # Julian year; must match datasets.displacementGPS._dates_to_decimal_years


def build_irregular_dates(start_yyyymmdd, segments):
    """
    Build an irregular acquisition calendar from (n_steps, step_days) segments.

    Parameters
    ----------
    start_yyyymmdd : str                    first acquisition, 'YYYYMMDD' (epoch 0).
    segments       : list of [int, int]     consecutive blocks of n_steps intervals of
                                            step_days each, e.g. [[24, 12], [20, 6], [1, 90]]
                                            (12-day, then 6-day, then one 90-day gap).

    Returns
    -------
    dates_yyyymmdd : list[str]   1 + sum(n_steps) dates, strictly increasing.
    t_days         : np.ndarray  float64 elapsed days since epoch 0, same length.
    """
    import datetime
    start_date = datetime.datetime.strptime(start_yyyymmdd, '%Y%m%d')
    elapsed_days = [0]
    for n_steps, step_days in segments:
        if int(n_steps) < 1 or int(step_days) < 1:
            raise ValueError(f"Bad date segment {[n_steps, step_days]}: need n_steps>=1, step_days>=1")
        for _ in range(int(n_steps)):
            elapsed_days.append(elapsed_days[-1] + int(step_days))
    dates_yyyymmdd = [(start_date + datetime.timedelta(days=day)).strftime('%Y%m%d')
                      for day in elapsed_days]
    return dates_yyyymmdd, np.array(elapsed_days, dtype=np.float64)


def cumulative_volume_from_flux(t_days, flux_segments, volume_start_m3=0.0):
    """
    Exact cumulative volume change for a piecewise-constant volume-rate history.

    dV(t) = volume_start + sum_seg integral_{seg_start}^{min(t, seg_end)} q_seg(tau) dtau

    Each segment's rate shape (all integrated EXACTLY, no time-stepping):
      * constant (default)          q(tau) = q0
      * linear ramp ('q_end_m3_per_yr')
                                    q(tau) = q0 + (q_end - q0) * (tau - start) / (end - start)
      * exponential ('decay_tau_days')
                                    q(tau) = q0 * exp(-(tau - start) / tau_decay)
    A segment may not set both shape keys.

    Parameters
    ----------
    t_days          : array [n_epoch]   elapsed days since epoch 0.
    flux_segments   : list of dict       {'start_day', 'end_day', 'q_m3_per_yr'
                                         [, 'q_end_m3_per_yr' | 'decay_tau_days']}; the rate is
                                         the CHAMBER volume rate (what Mogi dV represents),
                                         m^3/yr; negative = withdrawal (deflation).
                                         Time not covered by any segment has zero flux;
                                         OVERLAPPING segments ADD (used for a pulse on top
                                         of a background rate).
    volume_start_m3 : float              dV at t=0 (0 for a cumulative series referenced to
                                         epoch 0).

    Returns
    -------
    dv_m3 : np.ndarray [n_epoch]   cumulative chamber volume change, m^3.
    """
    t_days = np.asarray(t_days, dtype=np.float64)
    dv_m3 = np.full_like(t_days, float(volume_start_m3))
    for segment in flux_segments:
        seg_start_day, seg_end_day = float(segment['start_day']), float(segment['end_day'])
        if seg_end_day <= seg_start_day:
            raise ValueError(f"Flux segment end_day <= start_day: {segment}")
        if 'q_end_m3_per_yr' in segment and 'decay_tau_days' in segment:
            raise ValueError(f"Flux segment sets both q_end_m3_per_yr and decay_tau_days: {segment}")
        q_start_m3_per_yr = float(segment['q_m3_per_yr'])
        # Days of this segment elapsed by time t (0 before it starts, full length after it ends).
        overlap_days = np.clip(t_days, seg_start_day, seg_end_day) - seg_start_day
        if 'q_end_m3_per_yr' in segment:
            # Linear ramp: integral of q0 + slope*s ds from 0 to overlap = q0*o + slope*o^2/2.
            q_end_m3_per_yr = float(segment['q_end_m3_per_yr'])
            slope_m3_per_yr_per_day = (q_end_m3_per_yr - q_start_m3_per_yr) / (seg_end_day - seg_start_day)
            volume_m3 = (q_start_m3_per_yr * overlap_days
                         + 0.5 * slope_m3_per_yr_per_day * overlap_days ** 2) / DAYS_PER_YEAR
        elif 'decay_tau_days' in segment:
            # Exponential decay: integral of q0*exp(-s/tau) ds from 0 to o = q0*tau*(1 - exp(-o/tau)).
            decay_tau_days = float(segment['decay_tau_days'])
            if decay_tau_days <= 0:
                raise ValueError(f"decay_tau_days must be > 0: {segment}")
            volume_m3 = (q_start_m3_per_yr * decay_tau_days
                         * (1.0 - np.exp(-overlap_days / decay_tau_days))) / DAYS_PER_YEAR
        else:
            volume_m3 = q_start_m3_per_yr * overlap_days / DAYS_PER_YEAR
        dv_m3 += volume_m3
    return dv_m3


def flux_history_trajectory(model_name, t_days, geometry, amplitude_key, flux_segments,
                            volume_start_m3=0.0, geometry_end=None):
    """
    Static-geometry trajectory whose amplitude follows a real-time flux history.

    Unlike build_trajectory (which interpolates over the epoch INDEX), the amplitude here
    is a function of real elapsed time, so irregular sampling produces the physically
    correct interval volume changes (a 90-day gap carries 7.5x the change of a 12-day step).

    Parameters
    ----------
    model_name    : 'mogi' | 'sun69' (volume amplitude 'dV').
    t_days        : array [n_epoch] elapsed days since epoch 0.
    geometry      : dict of fixed physical SI params (everything except amplitude_key).
    amplitude_key : 'dV'.
    flux_segments, volume_start_m3 : see cumulative_volume_from_flux.
    geometry_end  : optional dict, same keys as `geometry` (any subset). When given, each
                    listed geometry param moves LINEARLY IN REAL TIME from geometry[key] at
                    t_days[0] to geometry_end[key] at t_days[-1] (constant migration speed,
                    so irregular sampling gives uneven per-interval steps). None = static.

    Returns
    -------
    param_names, params_per_epoch [n_epoch, n_param] (physical SI).
    """
    if model_name not in FORWARD_MODELS:
        raise ValueError(f"Unknown model '{model_name}'")
    if amplitude_key != 'dV':
        raise ValueError("flux_history_trajectory needs a volume amplitude ('dV'); "
                         f"got '{amplitude_key}'")
    param_names = FORWARD_MODELS[model_name][1]
    missing = [name for name in param_names if name != amplitude_key and name not in geometry]
    if missing:
        raise ValueError(f"geometry missing {missing} for {model_name}")
    geometry_end = geometry_end or {}
    unknown_end_keys = [name for name in geometry_end if name not in geometry or name == amplitude_key]
    if unknown_end_keys:
        raise ValueError(f"geometry_end has keys not in geometry (or the amplitude): {unknown_end_keys}")
    t_days = np.asarray(t_days, dtype=np.float64)
    n_epochs = len(t_days)
    # Fraction of the real-time span elapsed at each epoch (0 at first date, 1 at last).
    time_span_days = t_days[-1] - t_days[0]
    time_fraction = (t_days - t_days[0]) / time_span_days if time_span_days > 0 else np.zeros(n_epochs)
    params = np.zeros((n_epochs, len(param_names)), dtype=np.float64)
    for j, name in enumerate(param_names):
        if name == amplitude_key:
            params[:, j] = cumulative_volume_from_flux(t_days, flux_segments, volume_start_m3)
        elif name in geometry_end:
            start_value, end_value = float(geometry[name]), float(geometry_end[name])
            params[:, j] = start_value + (end_value - start_value) * time_fraction
        else:
            params[:, j] = float(geometry[name])
    return param_names, params


# --- Bounds check against a PILA *_paras.json -------------------------------
def to_paras_value(model_name, param_name, value_si, dv_scale=1e5, dv_shift=-1e7):
    """
    Convert a physical SI parameter value to its PILA *_paras.json (z) value.

    Inverse of model_phys_smpl rescale(): km-distance params are divided by 1000;
    dV uses dV_paras = (dV_si - dv_shift) / dv_scale; angles/opening are unchanged.

    dv_scale / dv_shift default to the legacy Mogi/Sun69 map (1e5, -1e7). Pass the
    'scale'/'shift' from the paras-JSON dV entry to match a custom mapping (e.g. the
    symmetric-about-0 range in configs/mogi_paras_symdV.json, scale=1, shift=0).
    """
    km_params = {
        'mogi':  ['xcen', 'ycen', 'd'],
        'sun69': ['xcen', 'ycen', 'depth', 'radius'],
        'okada': ['xoff', 'yoff', 'depth', 'length', 'width'],
    }[model_name]
    if param_name == 'dV':
        return (value_si - dv_shift) / dv_scale   # rescale(): dV_si = z*dv_scale + dv_shift
    if param_name in km_params:
        return value_si / 1000.0                  # m -> km
    return value_si                               # strike/dip (deg), opening (m)


def check_within_bounds(model_name, param_names, params_per_epoch, paras_ranges,
                        margin=1e-6):
    """
    Verify every per-epoch parameter lies inside the PILA paras bounds.

    PILA can only represent sources whose paras-value is in [min, max]; a ground
    truth outside the box is structurally unrecoverable (NOT a PILA failure).

    Parameters
    ----------
    model_name       : str
    param_names      : list[str]
    params_per_epoch : np.ndarray [n_epoch, n_param]  physical SI.
    paras_ranges     : dict   loaded *_paras.json: {name: {'min':.., 'max':..}}.
    margin           : float  tolerance on the bound (paras-value units).

    Returns
    -------
    ok          : bool
    violations  : list[str]   human-readable descriptions of any out-of-bounds.
    """
    violations = []
    for j, name in enumerate(param_names):
        if name not in paras_ranges:
            violations.append(f"'{name}' not in paras_ranges")
            continue
        lo = paras_ranges[name]['min']
        hi = paras_ranges[name]['max']
        # dV entry may carry a custom affine ('scale'/'shift'); default to legacy map.
        dv_scale = float(paras_ranges[name].get('scale', 1e5))
        dv_shift = float(paras_ranges[name].get('shift', -1e7))
        z = np.array([to_paras_value(model_name, name, v, dv_scale, dv_shift)
                      for v in params_per_epoch[:, j]])
        if np.any(z < lo - margin) or np.any(z > hi + margin):
            violations.append(
                f"'{name}': paras-value range [{z.min():.4g}, {z.max():.4g}] "
                f"outside bounds [{lo}, {hi}]")
    return (len(violations) == 0), violations
