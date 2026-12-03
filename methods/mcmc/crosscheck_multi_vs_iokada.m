% =========================================================================
% Usage:       matlab -batch "addpath('methods/mcmc'); crosscheck_multi_vs_iokada"   (run from the PILA repo root)
% Description: Cross-check of the NEW multi-source per-epoch MCMC (iclassic_multi.m, 2026-11-23) against the
%              EXISTING multi-source composite in iokada_agung_residuals.m ('NumSources', used for the Agung
%              vbICA IC5 3-source runs). Both run on ONE synthetic K = 2 Mogi epoch with the same points,
%              LOS vectors, box, seed, NBay, SA start (box centre) and no offset.
%              Checks:
%                (1) frame: iokada's flat-earth x/y from lon/lat == the x/y given to iclassic_multi;
%                (2) forward/composite: each script's saved model LOS == an INDEPENDENT sum of two mogiMod
%                    fields at that script's own best-fit vector (catches parameter-ordering / summing bugs);
%                (3) fit: both recover the two sources (sorted by x) and reach a similar misfit.
%              The two SA engines are not identical (iokada has profiles/binning), so (3) is a tolerance
%              check, not a bit-identity check. The truth is used ONLY to make the data and to score.
% Inputs:      geometry from a test-matrix MCMC export (t2_mogi_k1_moving_noisy, first date: 128 x 128 TA69 grid).
% Outputs:     runs/_crosscheck_mcmc_multi/<timestamp>/{inputs, iclassic_multi, iokada}/ + crosscheck_summary.txt
% Date:        2026-11-24
% =========================================================================
clear; clc; close all;

% --- Paths (all up front) ------------------------------------------------
repo_root     = pwd;
volcano_dir   = '/eos-rs/INSAR_processing/denny/matlab/synthetic_deformation/Volcano_Deformation';
models_dir    = fullfile(volcano_dir, 'modified models');
geometry_file = fullfile(repo_root, ['runs/_test_matrix/20261123_135820/runs/mcmc/t2_mogi_k1_moving_noisy/' ...
                                     'test/inputs/t2_mogi_k1_moving_noisy_20230106.mat']);
out_root      = fullfile(repo_root, 'runs/_crosscheck_mcmc_multi', datestr(now, 'yyyymmdd_HHMMSS'));
addpath(volcano_dir); addpath(models_dir);
if ~exist(geometry_file, 'file'); error('crosscheck:noGeometry', 'Missing %s', geometry_file); end
mkdir(fullfile(out_root, 'inputs')); mkdir(fullfile(out_root, 'iclassic_multi')); mkdir(fullfile(out_root, 'iokada'));

% --- Settings shared by both scripts -------------------------------------
n_bay        = 2000;            % MCMC samples (same as the pipeline test matrix)
seed         = 1;
noise_mm     = 2.0;             % white LOS noise (mm) so sigma = std(data) is not degenerate
epoch_str    = '20230106';
% Truth (x m, y m, depth m, dV m^3), two separated Mogi sources inside the PILA box
truth_params = [-6000, 0, 4000, 1.5e7, ...
                 6000, 0, 5000, 2.0e7];

% --- [1/5] Geometry + synthetic K = 2 epoch ------------------------------
fprintf('[1/5] Loading geometry %s\n', geometry_file);
G = load(geometry_file);
lat0_deg = double(G.lat0); lon0_deg = double(G.lon0);
% Synthetic exports carry lon = lat = 0 (plotting-only fields), so lon/lat are rebuilt from the export x/y
% with the INVERSE of iokada's flat-earth formula; check (1) below confirms the round trip.
lon_deg = lon0_deg + double(G.x_east_m(:)) / (111320 * cosd(lat0_deg));
lat_deg = lat0_deg + double(G.y_north_m(:)) / 110540;
% iokada's flat-earth frame, used for BOTH scripts so the coordinates are identical by construction
x_east_m  = (lon_deg - lon0_deg) * 111320 * cosd(lat0_deg);
y_north_m = (lat_deg - lat0_deg) * 110540;
frame_diff_m = max(abs([x_east_m - double(G.x_east_m(:)); y_north_m - double(G.y_north_m(:))]));
fprintf('  %d points; max |x,y (flat-earth) - x,y (export)| = %.3f m\n', numel(x_east_m), frame_diff_m);
los_enu = double([G.losE(:), G.losN(:), G.losU(:)]);     % ground -> satellite unit vectors

los_clean_m = k2_mogi_los(truth_params, x_east_m, y_north_m, los_enu);
rng(12345);
los_obs_m = los_clean_m + 1e-3 * noise_mm * randn(size(los_clean_m));
fprintf('  clean peak |LOS| = %.1f mm, noise %.1f mm\n', 1e3 * max(abs(los_clean_m)), noise_mm);

% iclassic_multi input (.mat in the exporter's format)
S = G; S.x_east_m = x_east_m; S.y_north_m = y_north_m; S.los_obs_m = los_obs_m;
S.n_sources = 2; S.epoch_yyyymmdd = epoch_str; S.config_name = 'crosscheck_k2_mogi';
mat_in = fullfile(out_root, 'inputs', ['crosscheck_k2_' epoch_str '.mat']);
save(mat_in, '-struct', 'S');

% iokada input (LOS shim h5: Residual_m, llh, los_enu, dates_proj_yyyymmdd)
h5_in = fullfile(out_root, 'inputs', 'crosscheck_k2_los.h5');
n_pts = numel(los_obs_m);
h5create(h5_in, '/Residual_m', [n_pts 1]);           h5write(h5_in, '/Residual_m', los_obs_m);
h5create(h5_in, '/llh', [n_pts 3]);                  h5write(h5_in, '/llh', [lon_deg, lat_deg, zeros(n_pts, 1)]);
h5create(h5_in, '/los_enu', [n_pts 3]);              h5write(h5_in, '/los_enu', los_enu);
h5create(h5_in, '/dates_proj_yyyymmdd', 1);          h5write(h5_in, '/dates_proj_yyyymmdd', str2double(epoch_str));
box_one = double(G.bounds);                          % 2 x 4 PILA box for ONE source (broadcast by both)

% --- [2/5] iclassic_multi -------------------------------------------------
fprintf('[2/5] iclassic_multi (K=2, no offset, centre start, NBay %d)...\n', n_bay);
t0 = tic;
R_new = iclassic_multi(mat_in, 'Model', 'mogi', 'NSources', 2, 'FitOffset', false, 'StartMode', 'centre', ...
                       'Seed', seed, 'NBay', n_bay, 'Bounds', box_one, 'Plots', false, 'SaveMat', true, ...
                       'OutDir', fullfile(out_root, 'iclassic_multi'));
time_new_s = toc(t0);

% --- [3/5] iokada_agung_residuals ----------------------------------------
fprintf('[3/5] iokada_agung_residuals (NumSources=2, mogi, no offset, centre start, NBay %d)...\n', n_bay);
t0 = tic;
iokada_agung_residuals(h5_in, epoch_str, 'los', 'Model', 'mogi', 'NumSources', 2, 'Bounds', box_one, ...
    'Origin', [lat0_deg lon0_deg], 'BinSize_m', 1, 'LookVector', 'per_pixel', 'NBay', n_bay, 'Seed', seed, ...
    'SAProfile', 'june', 'FirstOffset', false, 'OutDir', fullfile(out_root, 'iokada'));
time_old_s = toc(t0);
close all;
old_file = dir(fullfile(out_root, 'iokada', '*_result.mat'));
if numel(old_file) ~= 1; error('crosscheck:iokadaOut', 'Expected one iokada result file, found %d', numel(old_file)); end
R_old = load(fullfile(old_file.folder, old_file.name));

% --- [4/5] Checks ---------------------------------------------------------
fprintf('[4/5] Checks...\n');
fid = fopen(fullfile(out_root, 'crosscheck_summary.txt'), 'w');
report = @(varargin) cellfun(@(f) fprintf(f, varargin{:}), {1, fid}, 'UniformOutput', false);
report('Cross-check iclassic_multi vs iokada_agung_residuals, K=2 Mogi, %d points, noise %.1f mm, NBay %d, seed %d\n', ...
       n_pts, noise_mm, n_bay, seed);
report('(1) frame: max |x,y difference| flat-earth vs export = %.3f m\n', frame_diff_m);

% (2) forward/composite: script's own model LOS vs independent recompute at its own best fit
m_new = R_new.m_best(:).';  m_old = R_old.m_best(:).';
indep_new = k2_mogi_los(m_new, x_east_m, y_north_m, los_enu);
indep_old = k2_mogi_los(m_old, x_east_m, y_north_m, los_enu);
fwd_new_err_mm = 1e3 * max(abs(R_new.los_mod_m(:) - indep_new));
fwd_old_err_mm = 1e3 * max(abs(R_old.los_mod_valid(:) - indep_old));
report('(2) forward: max |own model LOS - independent 2 x mogiMod| = %.2e mm (iclassic_multi), %.2e mm (iokada)\n', ...
       fwd_new_err_mm, fwd_old_err_mm);

% (3) fit: RMS vs data and vs clean, params sorted by x
rms = @(v) 1e3 * sqrt(mean(v.^2));
report('(3) fit RMS vs data / vs clean (mm): truth %.3f / 0 | iclassic_multi %.3f / %.3f | iokada %.3f / %.3f\n', ...
       rms(los_obs_m - los_clean_m), rms(los_obs_m - indep_new), rms(indep_new - los_clean_m), ...
       rms(los_obs_m - indep_old), rms(indep_old - los_clean_m));
names = {'x_km', 'y_km', 'depth_km', 'dV_1e6m3'};
scale = [1e-3 1e-3 1e-3 1e-6];
P = {sort_by_x(truth_params), sort_by_x(m_new), sort_by_x(m_old)};
labels = {'truth', 'iclassic_multi', 'iokada'};
for src = 1:2
    for row = 1:3
        report('  source %d %-15s', src, labels{row});
        for k = 1:4; report(' %s=%9.3f', names{k}, P{row}(src, k) * scale(k)); end
        report('\n');
    end
end
report('  runtime: iclassic_multi %.1f s, iokada %.1f s\n', time_new_s, time_old_s);
fclose(fid);

% --- [5/5] Done -----------------------------------------------------------
fprintf('Done. Output saved to %s\n', out_root);

% =========================================================================
function los_m = k2_mogi_los(m, x_m, y_m, los_enu)
% Independent K-source Mogi LOS (metres, + toward satellite): sum of mogiMod fields projected on
% the per-point ground->satellite unit vector. m = [x y depth dV] per source, concatenated.
    los_m = zeros(numel(x_m), 1);
    for k = 1:numel(m) / 4
        block = m(4*k-3 : 4*k);
        [ue, un, uz] = mogiMod(x_m, y_m, block(1), block(2), block(3), block(4));
        los_m = los_m + los_enu(:,1) .* ue(:) + los_enu(:,2) .* un(:) + los_enu(:,3) .* uz(:);
    end
end

function P = sort_by_x(m)
% [K x 4] parameter table sorted by x (east) so the two scripts' slots are comparable.
    P = reshape(m(:), 4, []).';
    P = sortrows(P, 1);
end
