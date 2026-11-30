function rerun_with_chain(run_dir, mcmc_repo, date_indices)
% =========================================================================
% Usage:
%   matlab -batch "addpath('methods/mcmc'); rerun_with_chain('<run_dir>', '<MCMC_REPO>', [1 6 12])"
%
% Description:
%   run_iclassic_perdate.m keeps only the posterior SUMMARY (median, 2.5/97.5 %) of the winning start,
%   not the MCMC chain. For figures that show the posterior distributions, this re-runs ONLY the winning
%   seed of the requested dates with SaveMat = true, so iclassic_multi writes its full result
%   (mBayClean = MCMC samples) to <run_dir>/chains/. SA + MCMC are seeded (rng(seed)), so the re-run must
%   reproduce the stored best fit: m_best is compared to the stored one and the script ERRORS if they differ
%   (relative gap > 1e-9), so a chain can never be paired with a different stored result.
%
% Inputs:   run_dir       - directory with export.json, inputs/*.mat and results/*.mat (run_iclassic_perdate)
%           mcmc_repo     - MCMC code path (iclassic_multi.m)
%           date_indices  - 1-based indices into export.json files
% Outputs:  <run_dir>/chains/<config>_<date>_result.mat (iclassic_multi's own result file, -v7.3)
% Date:     2026-11-26
% =========================================================================
addpath(mcmc_repo);
addpath(fullfile(mcmc_repo, 'modified models'));
info = jsondecode(fileread(fullfile(run_dir, 'export.json')));
[sa_profile, strike_wrap] = iclassic_sa_options(info);   % same SA as run_iclassic_perdate.m used
chain_dir = fullfile(run_dir, 'chains');
if ~exist(chain_dir, 'dir'); mkdir(chain_dir); end
fprintf('[1/2] %s: re-running the winning seed of %d date(s) with chains saved\n', run_dir, numel(date_indices));
for t = date_indices(:)'
    in_mat = fullfile(run_dir, info.files{t});
    [~, stem] = fileparts(in_mat);
    stored = load(fullfile(run_dir, 'results', [stem '.mat']), 'R');
    if ~isfield(stored.R, 'seed')
        fprintf('  %s: no winning seed stored (not invertible), skipped\n', stem);
        continue
    end
    t0 = tic;
    R = iclassic_multi(in_mat, 'NSources', info.n_sources, 'FitOffset', logical(info.fit_offset), ...
                       'StartMode', info.start_mode, 'Seed', stored.R.seed, 'NBay', info.n_bay, ...
                       'Plots', false, 'SaveMat', true, 'OutDir', chain_dir, ...
                       'SAProfile', sa_profile, 'StrikeWrap', strike_wrap);
    % --- Identity check: the chain must belong to the stored result ---
    gap = max(abs(R.m_best(:) - stored.R.m_best(:)) ./ max(abs(stored.R.m_best(:)), eps));
    if gap > 1e-9
        error('rerun_with_chain:notReproduced', '%s seed %d: m_best differs from the stored result (rel gap %.3e)', ...
              stem, stored.R.seed, gap);
    end
    fprintf('  %s: seed %d reproduced (rel gap %.1e), chain saved (%.1f s)\n', stem, stored.R.seed, gap, toc(t0));
end
fprintf('[2/2] Done. Chains in %s\n', chain_dir);
end
