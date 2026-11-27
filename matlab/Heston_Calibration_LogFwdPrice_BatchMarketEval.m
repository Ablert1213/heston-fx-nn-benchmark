function Heston_Calibration_LogFwdPrice_BatchMarketEval(market_file, output_file, mode, seed_file, details_file, rho_upper, cold_start_each_date, v0_lower_factor, parameter_guard_margin)

if nargin < 1 || isempty(market_file)
    error('market_file is required.');
end

if nargin < 2 || isempty(output_file)
    error('output_file is required.');
end

if nargin < 3 || isempty(mode)
    error('mode is required.');
end

if nargin < 4 || isempty(seed_file)
    seed_file = '';
end

if nargin < 5 || isempty(details_file)
    details_file = '';
end

if nargin < 6 || isempty(rho_upper)
    rho_upper = 0.99;
end
validateattributes(rho_upper, {'numeric'}, {'scalar','finite','>',-0.99,'<=',0.99});
if nargin < 8 || isempty(v0_lower_factor), v0_lower_factor = 0.5; end
if nargin < 9 || isempty(parameter_guard_margin), parameter_guard_margin = 0; end
validateattributes(v0_lower_factor, {'numeric'}, {'scalar','finite','>',0,'<',2});
validateattributes(parameter_guard_margin, {'numeric'}, {'scalar','finite','nonnegative'});

if nargin < 7 || isempty(cold_start_each_date)
    cold_start_each_date = false;
end
cold_start_each_date = logical(cold_start_each_date);

requested_mode = char(string(mode));
mode = requested_mode;
switch requested_mode
    case {'matlab_no', 'iv2_seed_no'}
        mode = requested_mode;
    otherwise
        error('Unsupported mode: %s', requested_mode);
end

out_dir = fileparts(output_file);
if ~isempty(out_dir) && ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
if ~isempty(details_file)
    details_dir = fileparts(details_file);
    if ~isempty(details_dir) && ~exist(details_dir, 'dir')
        mkdir(details_dir);
    end
end

fprintf('=== Forward-Normalised Heston Batch Market Calibration ===\n');
fprintf('Market file : %s\n', market_file);
fprintf('Output file : %s\n', output_file);
fprintf('Mode        : %s\n', mode);
if ~isempty(seed_file)
    fprintf('Seed file   : %s\n', seed_file);
end
if ~isempty(details_file)
    fprintf('Details file: %s\n', details_file);
end
fprintf('Rho upper   : %.4f\n', rho_upper);
fprintf('Cold start  : %d\n', cold_start_each_date);

warning('off', 'all');

data = readtable(market_file, 'VariableNamingRule', 'preserve');
required_market_cols = {
    'Date', 'SpotRate', 'Maturity', 'Delta', 'ImpliedVol', ...
    'DomesticInterestRate', 'ForeignInterestRate'
};
missing_market = setdiff(required_market_cols, data.Properties.VariableNames);
if ~isempty(missing_market)
    error('Market file is missing required columns: %s', strjoin(missing_market, ', '));
end
if ~isdatetime(data.Date)
    data.Date = datetime(string(data.Date), 'InputFormat', 'yyyy-MM-dd');
end

seed_data = table();
if strcmp(mode, 'iv2_seed_no')
    if isempty(seed_file)
        error('seed_file is required for iv2_seed_no mode.');
    end
    seed_data = readtable(seed_file, 'VariableNamingRule', 'preserve');
    required_seed_cols = {'Date', 'kappa', 'vbar', 'sigma', 'rho', 'v0'};
    missing_seed = setdiff(required_seed_cols, seed_data.Properties.VariableNames);
    if ~isempty(missing_seed)
        error('Seed file is missing required columns: %s', strjoin(missing_seed, ', '));
    end
    if ~isdatetime(seed_data.Date)
        seed_data.Date = datetime(string(seed_data.Date), 'InputFormat', 'yyyy-MM-dd');
    end
end

all_dates = unique(data.Date);
numDates = length(all_dates);

core_header = {'Date', 'Error', 'kappa', 'vbar', 'sigma', 'rho', 'v0', 'am', 'an', 'rm', 'rn'};
details_header = {
    'Date', 'success', 'exitflag', 'message', 'seed_source', 'seed_fallback_source', ...
    'seed_requested_missing', 'seed_requested_nonfinite', ...
    'seed_requested_clipped', 'seed_used_clipped', ...
    'funcCount', 'iterations', 'firstorderopt', ...
    'calibration_time_sec', 'objective_rmse_iv', 'algorithm'
};

core_results = cell(numDates, numel(core_header));
detail_results = cell(numDates, numel(details_header));

has_parallel_toolbox = (exist('gcp', 'file') == 2) && ...
    (exist('parpool', 'file') == 2) && ...
    license('test', 'Distrib_Computing_Toolbox');
use_parallel_optim = false; % Portable default; enable explicitly for MATLAB workers.

lambda2_reg = 1e-5;   

opts = optimoptions('fmincon', ...
    'Algorithm',           'sqp', ...
    'UseParallel',         use_parallel_optim, ...
    'Display',             'off', ...
    'ConstraintTolerance', 1e-7, ...
    'OptimalityTolerance', 1e-6, ...
    'StepTolerance',       1e-8, ...
    'MaxIterations',       1000, ...
    'MaxFunctionEvaluations', 20000);

rng('shuffle');
previous_p = [];

if use_parallel_optim
    pool = gcp('nocreate');
    if isempty(pool)
        fprintf('Starting parallel pool for batch numerical SQP calibration...\n');
        try
            pool = parpool;
        catch ME
            error('Failed to start parallel pool with use_parallel_optim=true: %s', ME.message);
        end
    else
        fprintf('Using existing parallel pool with %d workers.\n', pool.NumWorkers);
    end
else
    fprintf('Running batch numerical SQP calibration without MATLAB parallel workers (portable default).\n');
end

for d = 1:numDates
    date = all_dates(d);
    date_text = char(string(date, 'yyyy-MM-dd'));
    fprintf('Calibrating: %s (%d/%d)\n', date_text, d, numDates);

    calibration_time_sec = NaN;
    resnorm = NaN;
    objective_rmse_iv = NaN;
    exitflag = NaN;
    funcCount = NaN;
    iterations = NaN;
    firstorderopt = NaN;
    algorithm = '';
    message = '';
    success = false;
    p_opt = nan(5, 1);
    seed_source = '';
    seed_fallback_source = '';
    seed_requested_missing = false;
    seed_requested_nonfinite = false;
    seed_requested_clipped = false;
    seed_used_clipped = false;

    t_start = tic;
    try
        date_data = data(data.Date == date, :);
        [S0, tau, delta, vol, Yb, Yt] = build_market_grid(date_data);

        if any(isnan(vol(:)))
            message = 'Missing market IV data on the fixed delta grid.';
        else
            [tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec] = ...
                build_objective_inputs(S0, tau, delta, vol, Yb, Yt);
            [p_min, p_max] = build_daily_bounds_from_vol(vol_vec, rho_upper, v0_lower_factor);
            enforce_moment_constraint = (p_max(4) > 0);
            eps_moment = parameter_guard_margin; % Additional parameter guard, not a moment test.

            if strcmp(mode, 'matlab_no')
                if cold_start_each_date || isempty(previous_p)
                    p0 = build_feller_seed_from_surface(vol, tau, p_min, p_max);
                    if cold_start_each_date
                        seed_source = 'feller_daily';
                    else
                        seed_source = 'feller';
                    end
                else
                    [p0, seed_used_clipped] = clip_to_bounds(previous_p, p_min, p_max);
                    seed_source = 'previous_calibrated';
                end
            else
                [has_seed, raw_seed] = lookup_seed(seed_data, date);
                if ~has_seed
                    seed_requested_missing = true;
                elseif any(~isfinite(raw_seed))
                    seed_requested_nonfinite = true;
                else
                    seed_requested_clipped = any(raw_seed < p_min | raw_seed > p_max);
                    [p0, seed_used_clipped] = clip_to_bounds(raw_seed, p_min, p_max);
                    seed_source = 'iv2param';
                end

                if isempty(seed_source)
                    if ~cold_start_each_date && ~isempty(previous_p)
                        [p0, seed_used_clipped] = clip_to_bounds(previous_p, p_min, p_max);
                        seed_source = 'previous_calibrated';
                        seed_fallback_source = 'previous_calibrated';
                    else
                        p0 = build_feller_seed_from_surface(vol, tau, p_min, p_max);
                        if cold_start_each_date
                            seed_source = 'feller_daily';
                            seed_fallback_source = 'feller_daily';
                        else
                            seed_source = 'feller';
                            seed_fallback_source = 'feller';
                        end
                    end
                end
            end
    
            f_residuals = @(p) objfun_IV_logF_batch(p, tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec);
            f_scalar = @(p) sqrt(mean(f_residuals(p).^2)) + lambda2_reg * sum(p(:).^2);
            
            if enforce_moment_constraint
                nonlcon = @(p) nonlcon_first_moment_single_heston(p, eps_moment);
            else
                nonlcon = [];
            end
            
            [p_opt, objval, exitflag, output] = fmincon( ...
                f_scalar, p0, [], [], [], [], p_min, p_max, nonlcon, opts);    

            resnorm = objval;
            
            if isfield(output, 'funcCount'), funcCount = output.funcCount; end
            if isfield(output, 'iterations'), iterations = output.iterations; end
            if isfield(output, 'firstorderopt'), firstorderopt = output.firstorderopt; end
            if isfield(output, 'algorithm'), algorithm = char(string(output.algorithm)); end
            if isfield(output, 'message'), message = normalize_message(output.message); end
            
            if all(isfinite(p_opt))
                residual = f_residuals(p_opt);
                if ~isempty(residual) && all(isfinite(residual))
                    objective_rmse_iv = sqrt(mean(residual .^ 2));
                end
            else
                residual = [];
            end
            
            success = (exitflag > 0) && all(isfinite(p_opt)) && isfinite(resnorm);
            if success
                previous_p = p_opt;
            end

            if isfield(output, 'funcCount'), funcCount = output.funcCount; end
            if isfield(output, 'iterations'), iterations = output.iterations; end
            if isfield(output, 'firstorderopt'), firstorderopt = output.firstorderopt; end
            if isfield(output, 'algorithm'), algorithm = char(string(output.algorithm)); end
            if isfield(output, 'message'), message = normalize_message(output.message); end

            if ~isempty(residual) && all(isfinite(residual))
                objective_rmse_iv = sqrt(mean(residual .^ 2));
            end

            success = (exitflag > 0) && all(isfinite(p_opt)) && isfinite(resnorm);
            if success
                previous_p = p_opt;
            end
        end
    catch ME
        message = normalize_message(ME.message);
    end
    calibration_time_sec = toc(t_start);

    if isempty(message)
        if success
            message = 'Optimization converged.';
        else
            message = 'Calibration failed.';
        end
    end

    am = 0;
    an = 1;
    rm = 0;
    rn = 0;

    core_results(d, :) = {
        date_text, resnorm, ...
        p_opt(1), p_opt(2), p_opt(3), p_opt(4), p_opt(5), ...
        am, an, rm, rn
    };

    detail_results(d, :) = {
        date_text, success, exitflag, message, seed_source, seed_fallback_source, ...
        seed_requested_missing, seed_requested_nonfinite, ...
        seed_requested_clipped, seed_used_clipped, ...
        funcCount, iterations, firstorderopt, ...
        calibration_time_sec, objective_rmse_iv, algorithm
    };
end

core_table = cell2table(core_results, 'VariableNames', core_header);
detail_table = cell2table(detail_results, 'VariableNames', details_header);

writetable(core_table, output_file);
if ~isempty(details_file)
    writetable(detail_table, details_file);
end

fprintf('Batch calibration completed.\n');
fprintf('Core results saved to %s\n', output_file);
if ~isempty(details_file)
    fprintf('Diagnostics saved to %s\n', details_file);
end

end


function [S0, tau, delta, vol, Yb, Yt] = build_market_grid(date_data)
delta = [-0.05 -0.1 -0.15 -0.25 -0.35 0.5 0.35 0.25 0.15 0.1 0.05];
tau = sort(unique(date_data.Maturity));
M = length(tau);

S0 = date_data.SpotRate(1);
Yb = zeros(M, 1);
Yt = zeros(M, 1);
vol = nan(M, length(delta));

% Legacy market-rate columns. In this EUR/USD log-forward code path,
% Yb is used as the base-currency yield and Yt as the terms-currency
% yield; column names are retained for input-file compatibility.
for j = 1:M
    idx = find(date_data.Maturity == tau(j));
    Yb(j) = date_data.DomesticInterestRate(idx(1));
    Yt(j) = date_data.ForeignInterestRate(idx(1));
end

for j = 1:height(date_data)
    maturity = date_data.Maturity(j);
    dlt = date_data.Delta(j);
    iv = date_data.ImpliedVol(j);

    m_idx = find(tau == maturity, 1);
    d_idx = find(abs(delta - dlt) < 1e-12, 1);
    if ~isempty(m_idx) && ~isempty(d_idx)
        vol(m_idx, d_idx) = iv;
    end
end
end

function [tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec] = ...
    build_objective_inputs(S0, tau, delta, vol, Yb, Yt)

M = length(tau);
theta = sign(delta);

[tau_mat, ~] = ndgrid(tau, delta);
theta_mat = repmat(theta, M, 1);

% strikes from FX delta convention used in the reference script:
%   tau < 1y  -> spot delta inversion
%   tau >= 1y -> forward delta inversion
%   ATM       -> delta-neutral straddle (DNS)

K = nan(M, length(delta));
mid = floor(length(delta) / 2) + 1;

for j = 1:M
    tau_j = tau(j);
    y_base_j  = Yb(j);
    y_terms_j = Yt(j);

    for i = 1:length(delta)
        dlt_i   = delta(i);
        theta_i = sign(dlt_i);
        vol_ji  = vol(j, i);

        % ATM: DNS convention
        if i == mid
            K(j, i) = S0 * exp((y_terms_j - y_base_j + 0.5 * vol_ji^2) * tau_j);

        % Non-ATM, short maturities: spot delta
        elseif tau_j < 1.0
            arg = exp(y_base_j * tau_j) * theta_i * dlt_i;
            K(j, i) = S0 * exp( ...
                -theta_i * norminv(arg) * vol_ji * sqrt(tau_j) ...
                + (y_terms_j - y_base_j + 0.5 * vol_ji^2) * tau_j );

        % Non-ATM, long maturities: forward delta
        else
            arg = theta_i * dlt_i;
            K(j, i) = S0 * exp( ...
                -theta_i * norminv(arg) * vol_ji * sqrt(tau_j) ...
                + (y_terms_j - y_base_j + 0.5 * vol_ji^2) * tau_j );
        end
    end
end

% forward curve F0(tau) = S0 * exp((terms - base) * tau)
F0 = S0 .* exp((Yt - Yb) .* tau);
F0_mat = repmat(F0, 1, length(delta));

% normalized strikes
K_star = K ./ F0_mat;

tau_vec = tau_mat(:);
K_star_vec = K_star(:);
theta_vec = theta_mat(:);
vol_vec = vol(:);

opflag_vec = cell(size(theta_vec));
for i = 1:length(theta_vec)
    if theta_vec(i) > 0
        opflag_vec{i} = 'Call';
    else
        opflag_vec{i} = 'Put';
    end
end
end

function [p_min, p_max] = build_daily_bounds_from_vol(vol_vec, rho_upper, v0_lower_factor)
p_min = zeros(5, 1);
p_max = zeros(5, 1);

p_min(1) = 0.0001;
p_max(1) = 10;

p_min(2) = 0.5 * min(vol_vec .^ 2);
p_max(2) = 2.0 * max(vol_vec .^ 2);

p_min(3) = 0.005;
p_max(3) = 1.5;

p_min(4) = -0.99;
p_max(4) = rho_upper;

p_min(5) = v0_lower_factor * min(vol_vec .^ 2);
p_max(5) = 2.0 * max(vol_vec .^ 2);
end


function p0 = build_feller_seed_from_surface(vol, tau, p_min, p_max)
evd = mean(vol .^ 2, 2);

a0 = max(real(evd(end)), 1e-4);
b0 = max(real(evd(end) - evd(1)), 1e-4);

mid_idx = floor(length(tau) / 2) + 1;
num = evd(end) - evd(1);
den = evd(end) - evd(mid_idx);

if num <= 0 || den <= 0 || ~isfinite(num) || ~isfinite(den)
    c0 = 1;
else
    c0 = log(num / den) / (tau(mid_idx) - tau(1));
    if ~isfinite(c0)
        c0 = 1;
    end
end

try
    startPoint = [a0, b0, c0];
    evf = @(a, b, c, t) a - b * exp(-c * t);
    evfty = fittype(evf, 'independent', 't', 'coefficients', {'a', 'b', 'c'});
    evm = fit(tau, evd, evfty, 'StartPoint', startPoint);

    vvd = mean((vol .^ 2 - evm(tau)) .^ 2, 2);
    vvf = @(d, t) (evm.a - evm.b) * d / evm.c .* exp(-evm.c * t) .* (1 - exp(-evm.c * t)) ...
                + evm.a * d / (2 * evm.c) .* (1 - exp(-evm.c * t)) .^ 2;
    vvfty = fittype(vvf, 'independent', 't', 'coefficients', 'd');
    vvm = fit(tau, vvd, vvfty, 'StartPoint', 0.01);

    kappa0 = evm.c;
    vbar0 = evm.a;
    sigma0 = sqrt(vvm.d);
    rho0 = -0.3;
    v00 = evm.a - evm.b;
catch
    kappa0 = max(c0, 1e-6);
    vbar0 = a0;
    sigma0 = sqrt(0.01);
    rho0 = -0.3;
    v00 = max(a0 - b0, 1e-6);
end

p0 = [kappa0; vbar0; sigma0; rho0; v00];
[p0, ~] = clip_to_bounds(p0, p_min, p_max);
end


function [clipped, did_clip] = clip_to_bounds(raw, p_min, p_max)
clipped = min(max(raw(:), p_min(:)), p_max(:));
did_clip = any(abs(clipped - raw(:)) > 0);
end


function [has_seed, raw_seed] = lookup_seed(seed_data, date)
has_seed = false;
raw_seed = nan(5, 1);
if isempty(seed_data)
    return;
end

idx = find(seed_data.Date == date, 1, 'last');
if isempty(idx)
    return;
end

raw_seed = [
    seed_data.kappa(idx);
    seed_data.vbar(idx);
    seed_data.sigma(idx);
    seed_data.rho(idx);
    seed_data.v0(idx)
];
has_seed = true;
end


function message = normalize_message(input_message)
message = regexprep(strtrim(char(string(input_message))), '\s+', ' ');
end


function r = objfun_IV_logF_batch(p, tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec)
n = length(tau_vec);

S0_tilde = 1;
Ym = zeros(size(tau_vec));
Yn = zeros(size(tau_vec));
N = 1;

p_core = [p(:); 0; 1; 0; 0];
V_model = europeanPricing(p_core, tau_vec, K_star_vec, theta_vec, S0_tilde, Ym, Yn, N);

vol_model = black_iv_normalised(K_star_vec, tau_vec, V_model, opflag_vec);

bad = isnan(vol_model) | isinf(vol_model);
vol_model(bad) = 10;
r = vol_model - vol_vec;
end

function [c, ceq] = nonlcon_first_moment_single_heston(p, eps_moment)
    kappa = p(1);
    sigma = p(3);
    rho   = p(4);

    c = rho * sigma - kappa + eps_moment;
    ceq = [];
end
