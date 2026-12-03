function [sa_profile, strike_wrap] = iclassic_sa_options(info)
% =========================================================================
% Usage:
%   [sa_profile, strike_wrap] = iclassic_sa_options(jsondecode(fileread('<run_dir>/export.json')))
%
% Description:
%   SA settings for iclassic_multi.m read from a run's export.json, shared by run_iclassic_perdate.m and
%   rerun_with_chain.m so both always run the SAME SA. Exports written before 2026-11-30 have no SA fields:
%   they fall back to the original 'june' schedule without strike wrap, so those runs (and their stored
%   results / chains) reproduce exactly. New exports (methods/mcmc/export.py, methods/vbica/perepoch.py)
%   write sa_profile = 'full' and strike_wrap = true for okada (DC 2026-09-28 / 2026-11-30).
%
% Inputs:   info - decoded export.json struct
% Outputs:  sa_profile ('june' | 'full'), strike_wrap (logical)
% Date:     2026-11-30
% =========================================================================
sa_profile  = 'june';
strike_wrap = false;
if isfield(info, 'sa_profile');  sa_profile  = char(info.sa_profile);    end
if isfield(info, 'strike_wrap'); strike_wrap = logical(info.strike_wrap); end
end
