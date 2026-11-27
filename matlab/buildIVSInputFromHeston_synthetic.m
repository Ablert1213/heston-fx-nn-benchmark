function out = buildIVSInputFromHeston_synthetic(p, S0, deltas, taus, rd_cc, rf_cc, N, varargin)
% BUILDIVSINPUTFROMHESTON_SYNTHETIC
%
% Synthetic-data-only Heston IV surface builder.
%
% This file is intentionally separated from the shared buildIVSInputFromHeston.m
% so that changes here do NOT affect calibration, benchmark evaluation, or
% AD_NN scripts.
%
% Modes:
%
%   HestonIV:
%       Synthetic generation mode.
%       - Starts from VolSeed
%       - Iterates delta -> strike -> Heston price -> IV
%       - Produces a model-implied quote-delta surface
%
%   MarketVol:
%       Fixed-strike benchmark-style mode.
%       - Uses MarketVol once to convert quote deltas into strikes
%       - Evaluates Heston on the fixed K* grid in log-forward world
%
% Legacy compatibility:
%   Mode='Model' -> Mode='HestonIV'
%   Mode='Paper' -> error
%
% Rate convention:
%   rd_cc and rf_cc are legacy positional names. In this EUR/USD
%   log-forward code path they represent base- and terms-currency yields,
%   respectively, for a spot quote S0 in terms currency per unit base
%   currency. Therefore F0(tau) = S0 * exp((terms - base) * tau).
%   Legacy field names rd_mat and rf_mat are retained for compatibility;
%   y_base_mat and y_terms_mat are also written to make the convention
%   explicit.

ip = inputParser;
ip.addParameter('VolSeed', [], @(x) isempty(x) || isnumeric(x));
ip.addParameter('MaxIters', 1, @(x) isnumeric(x) && isscalar(x) && x >= 1);
ip.addParameter('Mode', 'HestonIV', @(s) ischar(s) || isstring(s));
ip.addParameter('MarketVol', [], @(x) isempty(x) || isnumeric(x));
ip.addParameter('Verbose', false, @(x) islogical(x) || isnumeric(x));
ip.parse(varargin{:});

volSeed  = ip.Results.VolSeed;
maxIters = ip.Results.MaxIters;
modeName = string(ip.Results.Mode);
marketVol = ip.Results.MarketVol;
verbose = logical(ip.Results.Verbose);

if modeName == "Model"
    modeName = "HestonIV";
elseif modeName == "Paper"
    error("Mode='Paper' has been removed. Use 'MarketVol' or 'HestonIV'.");
end

%% ------------------ Parameter formatting -------------------------------
if istable(p)
    p = table2array(p);
elseif iscell(p)
    p = cell2mat(p);
elseif isstruct(p)
    p = cell2mat(struct2cell(p)).';
end

p = double(p(:));

if numel(p) == 5
    p = [p(:); 0; 1; 0; 0];
elseif numel(p) ~= 9
    error('Parameter vector p must have length 5 or 9.');
end

%% ------------------ Grid formatting ------------------------------------
taus   = double(taus(:));
rd_cc  = double(rd_cc(:));
rf_cc  = double(rf_cc(:));
deltas = double(deltas(:).');
y_base_cc = rd_cc;
y_terms_cc = rf_cc;

K = numel(taus);
M = numel(deltas);

if numel(rd_cc) ~= K || numel(rf_cc) ~= K
    error('rd_cc and rf_cc must have the same length as taus.');
end

mid_col_index = ceil(M / 2);
atm_tol = 1e-10;

[tau_mat, rd_mat, rf_mat, delta_mat, theta_mat] = make_grids(taus, y_base_cc, y_terms_cc, deltas);

F0 = S0 .* exp((y_terms_cc - y_base_cc) .* taus);
F0_mat = repmat(F0, 1, M);

%% ========================================================================
%  Mode 1: MarketVol fixed-strike evaluation
% ========================================================================
if modeName == "MarketVol"

    if isempty(marketVol)
        error("Mode='MarketVol' requires the 'MarketVol' input.");
    end

    marketVol = ensure_surface_matrix(marketVol, K, M, "MarketVol");

    if ~all(isfinite(marketVol(:)))
        error("MarketVol must be finite.");
    end

    K_real = strikes_from_delta_with_dns(S0, marketVol, taus, y_base_cc, y_terms_cc, deltas, atm_tol);
    K_star = K_real ./ F0_mat;

    zeros_eval = zeros(size(tau_mat));

    V = europeanPricing(p, tau_mat, K_star, theta_mat, 1, zeros_eval, zeros_eval, N);

    vol = blsimpv_matrix(1, K_star, zeros_eval, tau_mat, V, zeros_eval, theta_mat);

    bad = ~isfinite(vol) | (vol <= 0);
    vol(bad) = 10;

    Xi = vol .* sqrt(tau_mat);

    out = struct();
    out.K = K_real;
    out.K_real = K_real;
    out.K_star = K_star;
    out.V = V;
    out.vol = vol;
    out.marketVol = marketVol;
    out.Xi = Xi;
    out.tau_mat = tau_mat;
    out.rd_mat = rd_mat;
    out.rf_mat = rf_mat;
    out.y_base_mat = rd_mat;
    out.y_terms_mat = rf_mat;
    out.delta_mat = delta_mat;
    out.theta_mat = theta_mat;
    out.mid_col_index = mid_col_index;
    out.Mode = char(modeName);

    return;
end

%% ========================================================================
%  Mode 2: HestonIV synthetic regenerated quote-delta surface
% ========================================================================
if modeName ~= "HestonIV"
    error("Unknown Mode: %s. Use 'MarketVol' or 'HestonIV'.", char(modeName));
end

if isempty(volSeed)
    volSeed = 0.10 * ones(K, M);
else
    volSeed = ensure_surface_matrix(volSeed, K, M, "VolSeed");
end

vol = volSeed;

tol_rel = 1e-4;
damp = 0.5;
vol_min = 1e-6;
vol_max = 5.0;

vol_prev = vol;
K_real = nan(K, M);
V = nan(K, M);

for it = 1:maxIters

    K_real = strikes_from_delta_with_dns(S0, vol, taus, y_base_cc, y_terms_cc, deltas, atm_tol);

    V = europeanPricing(p, tau_mat, K_real, theta_mat, S0, rd_mat, rf_mat, N);

    vol_new = blsimpv_matrix(S0, K_real, rf_mat, tau_mat, V, rd_mat, theta_mat);

    bad = ~isfinite(vol_new) | (vol_new <= 0);

    if any(bad(:))
        vol_new(bad) = vol_prev(bad);
    end

    vol_new = min(max(vol_new, vol_min), vol_max);

    vol_upd = damp * vol_new + (1 - damp) * vol_prev;

    denom = max(1e-8, abs(vol_prev));
    rel_change = max(abs(vol_upd(:) - vol_prev(:)) ./ denom(:));

    if verbose
        lvlV = median(abs(V(:)));
        lvlIV = median(abs(vol_upd(:)));

        fprintf('[Synthetic delta->K loop] it=%d  rel_change=%.3e  med|V|=%.3e  med_sigma=%.4f\n', ...
            it, rel_change, lvlV, lvlIV);
    end

    vol = vol_upd;
    vol_prev = vol_upd;

    if rel_change < tol_rel
        if verbose
            fprintf('[Synthetic delta->K loop] converged at it=%d, rel_change=%.3e\n', ...
                it, rel_change);
        end
        break;
    end
end

Xi = vol .* sqrt(tau_mat);
K_star = K_real ./ F0_mat;

out = struct();
out.K = K_real;
out.K_real = K_real;
out.K_star = K_star;
out.V = V;
out.vol = vol;
out.marketVol = [];
out.Xi = Xi;
out.tau_mat = tau_mat;
out.rd_mat = rd_mat;
out.rf_mat = rf_mat;
out.y_base_mat = rd_mat;
out.y_terms_mat = rf_mat;
out.delta_mat = delta_mat;
out.theta_mat = theta_mat;
out.mid_col_index = mid_col_index;
out.Mode = char(modeName);

end

%% ========================= Helpers =====================================

function [tau_mat, rd_mat, rf_mat, delta_mat, theta_mat] = make_grids(taus, y_base_cc, y_terms_cc, deltas)

K = numel(taus);
M = numel(deltas);

tau_mat   = repmat(taus, 1, M);
rd_mat    = repmat(y_base_cc, 1, M);
rf_mat    = repmat(y_terms_cc, 1, M);
delta_mat = repmat(deltas, K, 1);
theta_mat = repmat(sign(deltas), K, 1);

end

function surf = ensure_surface_matrix(values, n_tau, n_delta, name)

surf = double(values);

if isequal(size(surf), [n_tau, n_delta])
    return;
end

if isequal(size(surf), [n_delta, n_tau])
    surf = surf.';
    return;
end

if isvector(surf) && numel(surf) == n_tau * n_delta
    surf = reshape(surf, n_tau, n_delta);
    return;
end

error('%s must have shape [%d x %d].', name, n_tau, n_delta);

end

function Kmix = strikes_from_delta_with_dns(S0, vol, taus, y_base_cc, y_terms_cc, deltas, atm_tol)

taus   = double(taus(:));
y_base_cc = double(y_base_cc(:));
y_terms_cc = double(y_terms_cc(:));
deltas = double(deltas(:).');

vol = ensure_surface_matrix(vol, numel(taus), numel(deltas), "vol");

[tau_mat, rd_mat, rf_mat, delta_mat, theta_mat] = make_grids(taus, y_base_cc, y_terms_cc, deltas);

Kmix = zeros(size(vol));

atm_mask = abs(abs(delta_mat) - 0.5) < atm_tol;

non_atm_spot = (~atm_mask) & (tau_mat < 1.0);
non_atm_fwd  = (~atm_mask) & (tau_mat >= 1.0);

if any(non_atm_spot(:))

    arg = exp(rd_mat(non_atm_spot) .* tau_mat(non_atm_spot)) .* ...
          theta_mat(non_atm_spot) .* delta_mat(non_atm_spot);

    Kmix(non_atm_spot) = S0 .* exp( ...
        -theta_mat(non_atm_spot) .* norminv(arg) .* ...
            vol(non_atm_spot) .* sqrt(tau_mat(non_atm_spot)) ...
        + (rf_mat(non_atm_spot) - rd_mat(non_atm_spot) + ...
            0.5 .* vol(non_atm_spot).^2) .* tau_mat(non_atm_spot));

end

if any(non_atm_fwd(:))

    arg = theta_mat(non_atm_fwd) .* delta_mat(non_atm_fwd);

    Kmix(non_atm_fwd) = S0 .* exp( ...
        -theta_mat(non_atm_fwd) .* norminv(arg) .* ...
            vol(non_atm_fwd) .* sqrt(tau_mat(non_atm_fwd)) ...
        + (rf_mat(non_atm_fwd) - rd_mat(non_atm_fwd) + ...
            0.5 .* vol(non_atm_fwd).^2) .* tau_mat(non_atm_fwd));

end

if any(atm_mask(:))

    K_dns = S0 .* exp( ...
        (rf_mat(atm_mask) - rd_mat(atm_mask) + ...
            0.5 .* vol(atm_mask).^2) .* tau_mat(atm_mask));

    Kmix(atm_mask) = K_dns;

end

end

function vol = blsimpv_matrix(S0, K, rf_mat, tau_mat, V, rd_mat, theta_mat)

[Krows, Kcols] = size(K);

vol = zeros(Krows, Kcols);

Class = repmat({''}, Krows, Kcols);
Class(theta_mat > 0) = {'Call'};
Class(theta_mat < 0) = {'Put'};

for j = 1:Kcols

    vol(:,j) = blsimpv( ...
        S0, ...
        K(:,j), ...
        rf_mat(:,j), ...
        tau_mat(:,j), ...
        abs(V(:,j)), ...
        'Yield', rd_mat(:,j), ...
        'Class', Class(:,j), ...
        'Method', 'jackel2016');

end

end
