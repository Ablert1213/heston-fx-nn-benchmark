function Heston_Calibration_LogFwdPrice(input_file, output_file)
% ================================================================
%   Full-year Heston calibration on implied vols (log-forward world)
%   OUTPUT format:
%   Date | Error | kappa | vbar | sigma | rho | v0 | am | an | rm | rn
%        | RMSE | MAE | R2 | CalibrationTimeSec
%
%   Usage:
%       Heston_Calibration_LogFwdPrice                % uses bundled tiny fixture
%       Heston_Calibration_LogFwdPrice('in.csv')      % default output
%       Heston_Calibration_LogFwdPrice('in.csv','out.csv')
%
% ================================================================

%% --------- DEFAULT ARGUMENTS -----------------------------------
this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(this_dir);
fixtures_dir = fullfile(root_dir, 'examples', 'fixtures', 'market_eval_public');

if nargin < 1 || isempty(input_file)
    input_file = fullfile(fixtures_dir, 'market_quotes_tiny.csv');
end

if nargin < 2 || isempty(output_file)
    output_folder = fullfile(root_dir, 'runs_matlab');
    if ~exist(output_folder, 'dir')
        mkdir(output_folder);
    end

    timestamp = datestr(now,'yyyy_MM_dd_HH_mm_ss');
    output_file = fullfile(output_folder, ...
        ['Heston_LogForward_Calibration_tiny_' timestamp '.csv']);
end


fprintf("=== Forward-Normalised Heston IV Calibration ===\n");
fprintf("Input  : %s\n", input_file);
fprintf("Output : %s\n", output_file);

% addpath('UCL_PhD_work/Guido_MatlabCode');
warning('off','all');


%% ------------ 2. Load data --------------------------------------

data = readtable(input_file);

% ensure datetime
if ~isdatetime(data.Date)
    data.Date = datetime(data.Date, 'InputFormat','yyyy-MM-dd');
end

all_dates = unique(data.Date);
numDates  = length(all_dates);

%% ------------ 3. Prepare output container -----------------------

results = cell(numDates, 18);
header  = {'Date','Error','kappa','vbar','sigma','rho','v0','am','an','rm','rn', ...
           'RMSE_iv','MAE_iv','R2_iv', ...
           'QD_RMSE_iv','QD_MAE_iv','QD_R2_iv', ...
           'CalibrationTimeSec'};

calibrationTimesSec = nan(numDates,1);

%% ------------ 4. Optimisation options ----------------------------

use_parallel_optim = false; % Portable default; enable explicitly for MATLAB workers.

lambda2_reg = 1e-5;   % Tikhonov coefficient
rho_grid_n  = 100;    % Rho-grid size for separating rho and sigma

quote_delta_max_iters = 80;   % match AD_NN_M MATLAB surface regeneration

opts = optimoptions('fmincon', ...
    'Algorithm',           'sqp', ...
    'UseParallel',         use_parallel_optim, ...
    'Display',             'iter', ...
    'ConstraintTolerance', 1e-7, ...
    'OptimalityTolerance', 1e-6, ...
    'StepTolerance',       1e-8, ...
    'MaxIterations',       1000, ...
    'MaxFunctionEvaluations', 20000);

rng('shuffle');

previous_p = [];   % will hold previous date's calibrated params

if use_parallel_optim
    pool = gcp('nocreate');
    if isempty(pool)
        fprintf("Starting parallel pool for lsqnonlin...\n");
        try
            pool = parpool;
        catch ME
            error("Failed to start parallel pool with use_parallel_optim=true: %s", ME.message);
        end
    else
        fprintf("Using existing parallel pool with %d workers.\n", pool.NumWorkers);
    end
end

%% ------------ 5. Loop over all dates -----------------------------

for d = 1:numDates

    date = all_dates(d);
    date_data = data(data.Date == date, :);
    fprintf("Calibrating: %s (%d/%d)\n", datestr(date), d, numDates);

    %% ========== 5.1 Build market grid ============================

    S0  = date_data.SpotRate(1);
    tau = sort(unique(date_data.Maturity));
    M   = length(tau);

    % Legacy market-rate columns. In this EUR/USD log-forward code path,
    % Yb is used as the base-currency yield and Yt as the terms-currency
    % yield; column names are retained for input-file compatibility.
    Yb = zeros(M,1);
    Yt = zeros(M,1);
    for j = 1:M
        idx   = find(date_data.Maturity == tau(j));
        Yb(j) = unique(date_data.DomesticInterestRate(idx));
        Yt(j) = unique(date_data.ForeignInterestRate(idx));
    end

    % delta grid and theta
    delta = [-0.05 -0.1 -0.15 -0.25 -0.35 0.5 0.35 0.25 0.15 0.1 0.05];
    theta = sign(delta);

    % implied vol matrix
    vol = nan(M, length(delta));
    for j = 1:height(date_data)
        maturity = date_data.Maturity(j);
        dlt      = date_data.Delta(j);
        iv       = date_data.ImpliedVol(j);

        m_idx = find(tau == maturity);
        d_idx = find(delta == dlt);
        if ~isempty(m_idx) && ~isempty(d_idx)
            vol(m_idx, d_idx) = iv;
        end
    end

    if any(isnan(vol(:)))
        fprintf("  -> Skipping %s due to missing IV data.\n", datestr(date));
        % write a row with NaNs so dates line up
        % results(d,:) = {date, NaN, NaN, NaN, NaN, NaN, NaN, 0, 1, 0, 0, NaN, NaN, NaN, NaN};
        results(d,:) = {date, NaN, NaN, NaN, NaN, NaN, NaN, ...
                0, 1, 0, 0, ...
                NaN, NaN, NaN, ...
                NaN, NaN, NaN, ...
                NaN};
        continue;
    end

    % grid matrices
    [tau_mat, delta_mat] = ndgrid(tau, delta);
    theta_mat = repmat(theta, M, 1);


    % strikes from FX delta convention used in the paper:
    %   tau < 1y  -> spot delta inversion
    %   tau >= 1y -> forward delta inversion
    %   ATM       -> delta-neutral straddle (DNS)
    
    K = nan(M, length(delta));
    mid = floor(length(delta)/2) + 1;
    
    for j = 1:M
        tau_j = tau(j);
        y_base_j  = Yb(j);
        y_terms_j = Yt(j);
    
        for i = 1:length(delta)
            dlt_i   = delta(i);
            theta_i = sign(dlt_i);
            vol_ji  = vol(j,i);
    
            % ATM: DNS convention
            if i == mid
                K(j,i) = S0 * exp((y_terms_j - y_base_j + 0.5 * vol_ji^2) * tau_j);
    
            % Non-ATM, short maturities: spot delta
            elseif tau_j < 1.0
                arg = exp(y_base_j * tau_j) * theta_i * dlt_i;
                K(j,i) = S0 * exp( ...
                    -theta_i * norminv(arg) * vol_ji * sqrt(tau_j) ...
                    + (y_terms_j - y_base_j + 0.5 * vol_ji^2) * tau_j );
    
            % Non-ATM, long maturities: forward delta
            else
                arg = theta_i * dlt_i;
                K(j,i) = S0 * exp( ...
                    -theta_i * norminv(arg) * vol_ji * sqrt(tau_j) ...
                    + (y_terms_j - y_base_j + 0.5 * vol_ji^2) * tau_j );
            end
        end
    end

    % forward curve F0(tau) = S0 * exp((terms - base) * tau)
    F0     = S0 .* exp((Yt - Yb).*tau);  
    F0_mat = repmat(F0, 1, length(delta));

    % normalized strikes K* = K/F0 (log-forward world)
    K_star = K ./ F0_mat;

    % flatten for objective
    tau_vec    = tau_mat(:);
    K_star_vec = K_star(:);
    theta_vec  = theta_mat(:);
    vol_vec    = vol(:);

    % opflag cell for each quote
    opflag_vec = cell(size(theta_vec));

    for i = 1:length(theta_vec)
        if theta_vec(i) > 0
            opflag_vec{i} = 'Call';
        else
            opflag_vec{i} = 'Put';
        end
    end

    % market prices and vegas in the normalized world
    % [V_mkt_vec, vega_vec] = market_price_and_vega_logF(K_star_vec, tau_vec, vol_vec, opflag_vec);
    
    %% ========== 5.2 Parameter bounds ====

    % We calibrate [kappa, vbar, sigma, rho, v0]
    p_min = zeros(5,1);
    p_max = zeros(5,1);

    % kappa
    p_min(1) = 0.0001;
    p_max(1) = 10;

    % vbar
    p_min(2) = 0.5 * min(vol_vec.^2);
    p_max(2) = 2.0 * max(vol_vec.^2);

    % sigma
    p_min(3) = 0.005;
    p_max(3) = 1.5;

    % rho
    p_min(4) = -0.99;

    % Common search interval across years, independent of network training bounds.
    p_max(4) = 0.99;


    % v0
    p_min(5) = 0.5 * min(vol_vec.^2);
    p_max(5) = 2.0 * max(vol_vec.^2);

    enforce_moment_constraint = (p_max(4) > 0);
    eps_moment = 0;   % weak restriction rho*sigma - kappa <= 0

    % %% ========== 5.2 Parameter bounds  ============
    % 
    % % Paper's Heston search region:
    %% ========== 5.3 Initial guess ================================

    if d == 1
        % ---------- Feller-based deterministic initial guess ----------
        evd = mean(vol.^2, 2);     % expectation of variance by maturity

        a0 = max(real(evd(end)),  1e-4);
        b0 = max(real(evd(end) - evd(1)), 1e-4);

        num = evd(end) - evd(1);
        den = evd(end) - evd(floor(end/2)+1);

        if num <= 0 || den <= 0 || ~isfinite(num) || ~isfinite(den)
            c0 = 1;      % fallback slope
        else
            c0 = log(num/den) / (tau(floor(end/2)+1) - tau(1));
            if ~isfinite(c0)
                c0 = 1;
            end
        end

        startPoint = [a0, b0, c0];
        evf = @(a,b,c,t) a - b*exp(-c*t);  % mean of Feller process
        evfty = fittype(evf, 'independent','t', ...
                             'coefficients',{'a','b','c'});

        evm = fit(tau, evd, evfty, 'StartPoint', startPoint);

        % variance around the mean of variance
        vvd  = mean((vol.^2 - evm(tau)).^2, 2);
        vvf  = @(d,t) (evm.a-evm.b)*d/evm.c .* exp(-evm.c*t).*(1-exp(-evm.c*t)) ...
                    + evm.a*d/(2*evm.c) .* (1-exp(-evm.c*t)).^2;
        vvfty = fittype(vvf,'independent','t','coefficients','d');

        vvm = fit(tau, vvd, vvfty, 'StartPoint', 0.01);

        kappa0 = evm.c;
        vbar0  = evm.a;
        sigma0 = sqrt(vvm.d);
        rho0   = -0.3;
        v00    = evm.a - evm.b;

        p0 = [kappa0; vbar0; sigma0; rho0; v00];

        % clip inside bounds
        p0 = max(p0, p_min);
        p0 = min(p0, p_max);

    else
        % ---------- Sequential start from previous date ----------
        p0 = previous_p;
        p0 = max(p0, p_min);
        p0 = min(p0, p_max);
    end

    %% ========== 5.4 Objective and calibration =====================

    % Calibrates on Iv
    f_residuals = @(p) objfun_IV_logF(p, tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec);

    % Add a small Tikhonov penalty to stabilize the daily optimization.
    f_scalar = @(p) sqrt(mean(f_residuals(p).^2)) + lambda2_reg * sum(p(:).^2);

    calibrationTimer = tic;

    if enforce_moment_constraint
        nonlcon = @(p) nonlcon_first_moment_single_heston(p, eps_moment);
    else
        nonlcon = [];
    end
    
    [p_opt, objval] = fmincon(f_scalar, p0, [], [], [], [], p_min, p_max, nonlcon, opts);

    % Use the paper-style scalar objective as the stored Error
    resnorm = objval;

    calibrationTimeSec = toc(calibrationTimer);
    calibrationTimesSec(d) = calibrationTimeSec;
    
    % store for next date
    previous_p = p_opt;
    
    [rmse_iv, mae_iv, r2_iv] = compute_iv_fit_metrics_logF( ...
        p_opt, tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec);

    [qd_rmse_iv, qd_mae_iv, qd_r2_iv] = compute_quote_delta_surface_metrics_ADNNM( ...
        p_opt, tau, delta, vol, quote_delta_max_iters);

    %% ========== 5.5 Store results ================================

    am = 0; an = 1; rm = 0; rn = 0;   % fixed as in original model

    results(d,:) = {date, resnorm, ...
        p_opt(1), p_opt(2), p_opt(3), p_opt(4), p_opt(5), ...
        am, an, rm, rn, ...
        rmse_iv, mae_iv, r2_iv, ...
        qd_rmse_iv, qd_mae_iv, qd_r2_iv, ...
        calibrationTimeSec};

    fprintf("  Calibration time: %.3f sec\n", calibrationTimeSec);

end

%% ------------ 6. Save results ------------------------------------

output_table = cell2table(results, 'VariableNames', header);
writetable(output_table, output_file);

validTimingMask = isfinite(calibrationTimesSec);
if any(validTimingMask)
    validTimes = calibrationTimesSec(validTimingMask);
    validDates = all_dates(validTimingMask);

    totalCalibrationTimeSec = sum(validTimes);
    avgCalibrationTimeSec   = mean(validTimes);

    [minCalibrationTimeSec, minIdx] = min(validTimes);
    [maxCalibrationTimeSec, maxIdx] = max(validTimes);
    minCalibrationDate = validDates(minIdx);
    maxCalibrationDate = validDates(maxIdx);

    fprintf("Calibration timing summary:\n");
    fprintf("  Total time   : %.3f sec\n", totalCalibrationTimeSec);
    fprintf("  Average time : %.3f sec\n", avgCalibrationTimeSec);
    fprintf("  Shortest time: %.3f sec on %s\n", minCalibrationTimeSec, datestr(minCalibrationDate));
    fprintf("  Longest time : %.3f sec on %s\n", maxCalibrationTimeSec, datestr(maxCalibrationDate));
else
    fprintf("Calibration timing summary:\n");
    fprintf("  No calibrated dates with valid timing were recorded.\n");
end

fprintf("Calibration completed.\n");
fprintf("Results saved to %s\n", output_file);

end   % main function


%% ================= Objective Function ============================
function r = objfun_IV_logF(p, tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec)
% p = [kappa; vbar; sigma; rho; v0]
    n = length(tau_vec);

    % Normalized forward world: S0 = 1, rd = rf = 0
    S0_tilde = 1;
    Ym = zeros(size(tau_vec)); 
    Yn = zeros(size(tau_vec));
    N  = 1;

    % extend to 9-parameter vector for europeanPricing
    p_core = [p(:); 0; 1; 0; 0];   % [kappa; vbar; sigma; rho; v0; am; an; rm; rn]

    % model price in normalized world
    V_model = europeanPricing(p_core, tau_vec, K_star_vec, theta_vec, ...
                              S0_tilde, Ym, Yn, N);

    % compute model IV (forward-Black with F0=1, r=0)
    vol_model = black_iv_normalised(K_star_vec, tau_vec, V_model, opflag_vec);

    bad = isnan(vol_model) | isinf(vol_model);
    vol_model(bad) = 10;  % heavy penalty

    r = vol_model - vol_vec;
end

function r = objfun_PVega_logF(p, tau_vec, K_star_vec, theta_vec, V_mkt_vec, vega_vec)
% p = [kappa; vbar; sigma; rho; v0]

    S0_tilde = 1;
    Ym = zeros(size(tau_vec));
    Yn = zeros(size(tau_vec));
    N  = 1;

    p_core = [p(:); 0; 1; 0; 0];

    V_model = europeanPricing(p_core, tau_vec, K_star_vec, theta_vec, ...
                              S0_tilde, Ym, Yn, N);

    denom = max(abs(vega_vec), 1e-10);
    r = (V_model - V_mkt_vec) ./ denom;

    bad = isnan(r) | isinf(r);
    r(bad) = 10;
end

function [V_mkt_vec, vega_vec] = market_price_and_vega_logF(K_star_vec, tau_vec, vol_vec, opflag_vec)

    n = length(K_star_vec);
    V_mkt_vec = zeros(n,1);
    vega_vec  = zeros(n,1);

    for i = 1:n
        K = K_star_vec(i);
        T = tau_vec(i);
        sig = vol_vec(i);

        [callPrice, putPrice] = blsprice(1, K, 0, T, sig, 0);

        if strcmpi(opflag_vec{i}, 'Call')
            V_mkt_vec(i) = callPrice;
        else
            V_mkt_vec(i) = putPrice;
        end

        vega_vec(i) = blsvega(1, K, 0, T, sig, 0);
    end
end

function [rmse_iv, mae_iv, r2_iv] = compute_iv_fit_metrics_logF( ...
    p, tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec)
% Compute IV-space RMSE, MAE, and R2 in the normalized world.

    n = length(tau_vec);

    S0_tilde = 1;
    Ym = zeros(size(tau_vec));
    Yn = zeros(size(tau_vec));
    N  = 1;

    p_core = [p(:); 0; 1; 0; 0];

    % Model prices
    V_model = europeanPricing(p_core, tau_vec, K_star_vec, theta_vec, ...
                              S0_tilde, Ym, Yn, N);

    % Model IVs
    vol_model = black_iv_normalised(K_star_vec, tau_vec, V_model, opflag_vec);

    % Handle bad outputs
    bad_iv = isnan(vol_model) | isinf(vol_model);
    vol_model(bad_iv) = 10;

    % IV residuals and metrics
    iv_residuals = vol_model - vol_vec;
    rmse_iv = sqrt(mean(iv_residuals.^2));
    mae_iv  = mean(abs(iv_residuals));

    sse_iv = sum(iv_residuals.^2);
    sst_iv = sum((vol_vec - mean(vol_vec)).^2);
    if sst_iv == 0
        r2_iv = NaN;
    else
        r2_iv = 1 - sse_iv / sst_iv;
    end
end

function p0 = educated_guess_heston_paper( ...
    tau, vol, K_star, ...
    p_min, p_max, ...
    tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec, ...
    lambda2_reg, rho_grid_n)

    % Paper logic:
    % 1) fit ATM implied variance vATM(tau)
    % 2) fit ATM skew psiATM(tau)
    % 3) recover rho*sigma
    % 4) separate rho and sigma through a 100-point rho grid
    % 5) pick the candidate with lowest calibration objective

    M = numel(tau);
    mid = floor(size(vol,2)/2) + 1;

    % k = log(K/F) = log(K_star)
    k_mat = log(K_star);

    % ATM variance from ATM quote
    vATM_obs = vol(:, mid).^2;

    % ATM skew of implied variance, approximated numerically on k-grid
    psiATM_obs = nan(M,1);
    for j = 1:M
        kL = k_mat(j, mid-1);
        k0 = k_mat(j, mid);
        kR = k_mat(j, mid+1);

        yL = vol(j, mid-1)^2;
        y0 = vol(j, mid)^2;
        yR = vol(j, mid+1)^2;

        psiATM_obs(j) = first_derivative_nonuniform(kL, k0, kR, yL, y0, yR);
    end

    % Starting guesses stated in the paper
    v0_guess      = max(vATM_obs(1),   1e-10);
    vInfP_guess   = max(vATM_obs(end), 1e-10);

    ratio = max(vATM_obs(end), 1e-10) / max(vATM_obs(1), 1e-10);
    kappaP_guess = log(ratio) / max(tau(end) - tau(1), 1e-10);
    if ~isfinite(kappaP_guess) || kappaP_guess <= 0
        kappaP_guess = 0.5;
    end

    % ---- Fit ATM variance: [v0, vInfPrime, kappaPrime]
    x0_var = [v0_guess; vInfP_guess; kappaP_guess];
    lb_var = [0; 0; 1e-6];
    ub_var = [Inf; Inf; Inf];

    var_obj = @(x) sum((atm_variance_heston_prime(x, tau) - vATM_obs).^2);
    x_var = fmincon(var_obj, x0_var, [], [], [], [], lb_var, ub_var, [], ...
        optimoptions('fmincon','Algorithm','sqp','Display','off'));

    v0_hat      = x_var(1);
    vInfP_hat   = x_var(2);
    kappaP_hat  = x_var(3);

    % ---- Fit rho*sigma from ATM skew
    % Paper fits skew after variance fit; product rho*sigma is recovered here.
    q0 = -0.05;        % rho*sigma is typically negative for FX Heston
    lb_q = -1.0;
    ub_q =  0.0;

    skew_obj = @(q) sum((atm_skew_heston_prime(q, kappaP_hat, tau) - psiATM_obs).^2);
    rhoSigma_hat = fmincon(skew_obj, q0, [], [], [], [], lb_q, ub_q, [], ...
        optimoptions('fmincon','Algorithm','sqp','Display','off'));

    % ---- Separate rho and sigma through rho-grid search
    rho_grid = linspace(p_min(4), -1e-6, rho_grid_n);

    best_val = inf;
    best_p   = [];

    for ii = 1:numel(rho_grid)
        rho_try = rho_grid(ii);
        sigma_try = rhoSigma_hat / rho_try;

        if ~isfinite(sigma_try) || sigma_try <= 0
            continue;
        end

        % Recover original kappa and vbar from primed quantities
        kappa_try = kappaP_hat + 0.5 * rhoSigma_hat;   % kappa' = kappa - rho*sigma/2
        if ~isfinite(kappa_try) || kappa_try <= 0
            continue;
        end

        vbar_try = vInfP_hat * (kappaP_hat / kappa_try);
        v0_try   = v0_hat;

        p_try = [kappa_try; vbar_try; sigma_try; rho_try; v0_try];

        if any(~isfinite(p_try))
            continue;
        end

        % Must lie inside the paper bounds
        if any(p_try < p_min) || any(p_try > p_max)
            continue;
        end

        r = objfun_IV_logF(p_try, tau_vec, K_star_vec, theta_vec, vol_vec, opflag_vec);
        val = sqrt(mean(r.^2)) + lambda2_reg * sum(p_try.^2);

        if val < best_val
            best_val = val;
            best_p = p_try;
        end
    end

    if isempty(best_p)
        % Fallback: use a clipped transformed candidate
        rho_try = -0.5;
        sigma_try = abs(rhoSigma_hat / rho_try);
        kappa_try = max(kappaP_hat + 0.5 * rhoSigma_hat, 1e-6);
        vbar_try  = max(vInfP_hat * (kappaP_hat / kappa_try), 0);
        v0_try    = max(v0_hat, 0);

        best_p = [kappa_try; vbar_try; sigma_try; rho_try; v0_try];
        best_p = max(best_p, p_min);
        best_p = min(best_p, p_max);
    end

    p0 = best_p;
end


function y = atm_variance_heston_prime(x, tau)
    % x = [v0, vInfPrime, kappaPrime]
    v0 = x(1);
    vInfP = x(2);
    kappaP = x(3);

    z = kappaP .* tau;
    g = (1 - exp(-z)) ./ max(z, 1e-12);

    y = vInfP - (vInfP - v0) .* g;
end


function y = atm_skew_heston_prime(rhoSigma, kappaP, tau)
    z = kappaP .* tau;
    g = (1 - exp(-z)) ./ max(z, 1e-12);

    y = (rhoSigma ./ max(z, 1e-12)) .* (1 - g);
end


function d = first_derivative_nonuniform(xm, x0, xp, ym, y0, yp)
    % Derivative at x0 from quadratic interpolation on a nonuniform grid
    term_m = ym * (x0 - xp) / ((xm - x0) * (xm - xp));
    term_0 = y0 * (2*x0 - xm - xp) / ((x0 - xm) * (x0 - xp));
    term_p = yp * (x0 - xm) / ((xp - xm) * (xp - x0));
    d = term_m + term_0 + term_p;
end

function [rmse_qd, mae_qd, r2_qd, vol_model_qd] = compute_quote_delta_surface_metrics_ADNNM( ...
    p, tau, delta, vol_market, max_iters)
% Compute quote-delta regenerated surface error.
%
% This is NOT the calibration-objective RMSE.
% It mimics the AD_NN_M MATLAB surface-generation comparison:
%   params -> regenerated Heston quote-delta IV surface -> compare to market IV surface
%
% AD_NN_M uses normalized world:
%   S0 = 1
%   rd = 0
%   rf = 0
%
% It also regenerates the surface from deltas rather than evaluating
% directly on the fixed market-derived K* grid.

    if nargin < 5 || isempty(max_iters)
        max_iters = 50;
    end

    tau = tau(:);
    rd0 = zeros(size(tau));
    rf0 = zeros(size(tau));

    S0_qd = 1.0;
    N = 1;

    % europeanPricing expects the 9-parameter format.
    p_core = [p(:); 0; 1; 0; 0];

    % IMPORTANT:
    % Do not pass VolSeed here if you want to mimic AD_NN_M exactly,
    % because AD_NN_M's MATLAB wrapper currently calls the surface function
    % with max_iters but without an explicit iv_seed.
    out = buildIVSInputFromHeston( ...
        p_core, S0_qd, delta, tau, rd0, rf0, N, ...
        'MaxIters', max_iters, ...
        'Mode', 'Model');

    vol_model_qd = out.vol;

    if ~isequal(size(vol_model_qd), size(vol_market))
        error('Quote-delta surface size mismatch: model %s vs market %s.', ...
            mat2str(size(vol_model_qd)), mat2str(size(vol_market)));
    end

    bad = ~isfinite(vol_model_qd);
    vol_model_qd(bad) = 10;

    residual = vol_model_qd - vol_market;

    rmse_qd = sqrt(mean(residual(:).^2));
    mae_qd  = mean(abs(residual(:)));

    sse = sum(residual(:).^2);
    sst = sum((vol_market(:) - mean(vol_market(:))).^2);

    if sst == 0
        r2_qd = NaN;
    else
        r2_qd = 1 - sse / sst;
    end
end

function [c, ceq] = nonlcon_first_moment_single_heston(p, eps_moment)
% fmincon enforces c <= 0; eps_moment = 0 allows rho*sigma = kappa.

    kappa = p(1);
    sigma = p(3);
    rho   = p(4);

    c = rho * sigma - kappa + eps_moment;   % require c <= 0
    ceq = [];
end
