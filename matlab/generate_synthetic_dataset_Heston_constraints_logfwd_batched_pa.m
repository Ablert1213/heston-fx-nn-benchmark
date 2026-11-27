function summary = generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
    method, n_target, enlarge_factor, rng_seed, range_mode, world_mode, ...
    batch_size, use_parallel, n_workers, draw_batch, varargin)
% =======================================================================
% Parallel batched forward-normalised synthetic Heston dataset generator
%
% The generator samples candidate Heston parameters, builds quote-delta
% surfaces with the bundled synthetic builder, and writes accepted surfaces
% and parameter rows to CSV in batches.
%
% Optional no-arbitrage filtering can be applied after surface generation
% through check_constraints_effect_Lorenzo.m. Dataset acceptance uses the
% price-space checks only. The checker also computes IV-space diagnostics,
% but those diagnostics do not reject candidates in this generator.
%
% Example:
%   generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
%       'qmc', 200000, 1.5, 66, 'manual', 'logf', 200, true, 8);
%
% Example with the constraint gate disabled:
%   generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
%       'qmc', 200000, 1.5, 66, 'manual', 'logf', 200, true, 8, [], ...
%       'ConstraintFilter', false);
% =======================================================================

%% ------------------ Defaults & mode flags ------------------------------
if nargin < 1 || isempty(method),         method = 'lhs';          end
if nargin < 2 || isempty(n_target),       n_target = 2e5;          end
if nargin < 3 || isempty(enlarge_factor), enlarge_factor = 2;    end
if nargin < 4 || isempty(rng_seed),       rng_seed = 66;           end
if nargin < 5 || isempty(range_mode),     range_mode = 'empirical';   end
if nargin < 6 || isempty(world_mode),     world_mode = 'forward-normalised'; end
if nargin < 7 || isempty(batch_size),     batch_size = 200;        end
if nargin < 8 || isempty(use_parallel),   use_parallel = true;     end
if nargin < 9,                            n_workers = [];          end
if nargin < 10 || isempty(draw_batch),    draw_batch = max(1000, 4 * batch_size); end

opt = parse_constraint_options(varargin{:});
summary = struct();
validateattributes(n_target, {'numeric'}, {'scalar','integer','positive','finite'});
validateattributes(enlarge_factor, {'numeric'}, {'scalar','positive','finite'});
validateattributes(batch_size, {'numeric'}, {'scalar','integer','positive','finite'});

range_mode = lower(string(range_mode));
world_mode = lower(string(world_mode));
LOGF_WORLD = any(strcmp(world_mode, {'forward-normalised','forward-normalized','logf','logforward','normalized','normalised'}));

method_str = char(method);
if ~any(strcmpi(method_str, {'uniform','lhs','tmvn','sobol','qmc','quasi','quasimontecarlo'}))
    error('Unknown sampling method: %s', method_str);
end
if ~any(strcmp(world_mode, {'forward-normalised','forward-normalized','logf','logforward','normalized','normalised','real','realworld'}))
    error('Unknown world_mode: %s', world_mode);
end

fprintf('[INFO] RANGE MODE = %s\n', range_mode);
fprintf('[INFO] WORLD MODE = %s (%s)\n', world_mode, ...
    ternary(LOGF_WORLD, 'forward-normalised: S0=1, rates=0', ...
                        'real FX world: S0, rd, rf sampled'));
fprintf('[INFO] Sampling method: %s | target: %d | enlarge: %.2f | batch=%d | draw_batch=%d\n', ...
    method_str, n_target, enlarge_factor, batch_size, draw_batch);
fprintf('[INFO] Constraint filter: %s\n', ...
    ternary(opt.ConstraintFilter, 'ON (price-space gates only)', 'OFF'));

rng(rng_seed);

%% ------------------ Safety: use synthetic-only builder ------------------
builder_path = which('buildIVSInputFromHeston_synthetic');

if isempty(builder_path)
    error(['Cannot find buildIVSInputFromHeston_synthetic.m. ', ...
           'Put it in a private/ folder beside this generator, or on the MATLAB path.']);
end

fprintf('[INFO] Synthetic IV builder = %s\n', builder_path);

constraint_path = which('check_constraints_effect_Lorenzo');
if opt.ConstraintFilter && isempty(constraint_path)
    error(['Constraint filter is enabled, but check_constraints_effect_Lorenzo.m ', ...
           'is not on the MATLAB path.']);
elseif ~isempty(constraint_path)
    fprintf('[INFO] Constraint checker = %s\n', constraint_path);
end

%% ------------------ Parallel pool --------------------------------------
if use_parallel && ~opt.DryRun
    pool = gcp('nocreate');

    if isempty(pool)
        if isempty(n_workers)
            pool = parpool('Threads');
        else
            pool = parpool('Threads', n_workers);
        end
    end
    % Try parpool('Threads') instead; the default is 'Processes' which is
    % more comprehensive, but slower; the default can be changed with
    % parallel.defaultClusterProfile('Threads')

    % Helps cluster / worker visibility. Safe to ignore if unsupported.
    try
        addAttachedFiles(pool, {builder_path});
    catch ME
        fprintf('[WARN] addAttachedFiles failed or unsupported: %s\n', ME.message);
    end

    fprintf('[INFO] Parallel mode ON with %d workers.\n', pool.NumWorkers);
else
    fprintf('[INFO] Parallel mode OFF. Running serial evaluation.\n');
end

%% ------------------ De-duplication -------------------------------------
% Keep disabled by default. If enabled, de-duplication is applied serially
% after parfor evaluation, so it remains parfor-safe.
DEDUP_ENABLE = false;
DEDUP_BY     = 'p_spot';  % 'p' | 'p_spot'
tol_p        = [1e-4, 1e-5, 1e-4, 1e-4, 1e-5];   % [kappa vbar sigma rho v0]
tol_spot     = 1e-4;

seen_keys = containers.Map('KeyType','char','ValueType','logical');
mk_key = @(p,spot) build_key(p, spot, DEDUP_BY, tol_p, tol_spot);

%% ------------------ Source data and calibration params -----------------
this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(this_dir);
fixtures_dir = fullfile(root_dir, 'examples', 'fixtures', 'market_eval_public');

% The bundled tiny fixtures keep the generator runnable on a clean checkout.
% Replace these paths with a larger market panel and benchmark calibration path
% when reproducing the full synthetic-data experiments.
data_file  = fullfile(fixtures_dir, 'market_quotes_tiny.csv');
param_file = fullfile(fixtures_dir, 'benchmark_calibration_tiny.csv');
if strlength(string(opt.MarketDataFile)) > 0, data_file = char(opt.MarketDataFile); end
if strlength(string(opt.ParameterFile)) > 0, param_file = char(opt.ParameterFile); end

src_data  = readtable(data_file);
src_param = readtable(param_file, 'VariableNamingRule','preserve');
src_data.Date = string(src_data.Date);

% Delta grid
delta = [-0.05, -0.10, -0.15, -0.25, -0.35, -0.50, ...
          0.50,  0.35,  0.25,  0.15,  0.10,  0.05];
n_del = numel(delta);

% Maturity grid from first date
first_d = src_data.Date(1);
tau = sort(unique(src_data.Maturity(src_data.Date == first_d)));
n_tau = numel(tau);

fprintf('[INFO] Grid: %d maturities x %d deltas = %d IV nodes per surface.\n', ...
    n_tau, n_del, n_tau * n_del);

%% ------------------ Parameter ranges -----------------------------------
switch range_mode

    case "empirical"

        P_dyn = src_param{:, {'kappa','vbar','sigma','rho','v0'}};
        const_val = [0 1 0 0];

        p_min_emp = min(P_dyn, [], 1);
        p_max_emp = max(P_dyn, [], 1);

        practical_min = [0.01, 1e-4, 0.02,  -0.95, 1e-4];
        practical_max = [5.00, 0.10, 1.00,  -0.05, 0.50];

        base_min = max(p_min_emp, practical_min);
        base_max = min(p_max_emp, practical_max);

        mid  = 0.5 * (base_min + base_max);
        half = 0.5 * (base_max - base_min) * enlarge_factor;

        rng_min = max(practical_min, mid - half);
        rng_max = min(practical_max, mid + half);

        names5 = {'kappa','vbar','sigma','rho','v0'};
        for j = 1:5
            fprintf('[RANGE] %-6s in [%.6g, %.6g]\n', names5{j}, rng_min(j), rng_max(j));
        end

        mu_P  = mean(P_dyn, 1);
        Sigma = cov(P_dyn);

    case "manual"

        kappa_range = [0.0001, 4.00];
        vbar_range  = [0.01,   0.50];
        sigma_range = [0.01,   1.00];
        rho_range   = [-0.99, -0.001];
        v0_range    = [0.01,   0.50];

        rng_min = [kappa_range(1), vbar_range(1), sigma_range(1), rho_range(1), v0_range(1)];
        rng_max = [kappa_range(2), vbar_range(2), sigma_range(2), rho_range(2), v0_range(2)];

        const_val = [0 1 0 0];

        P_dyn     = src_param{:, {'kappa','vbar','sigma','rho','v0'}};
        Sigma_emp = cov(P_dyn);
        std_emp   = sqrt(diag(Sigma_emp));
        Corr_emp  = Sigma_emp ./ (std_emp * std_emp.');

        range_width = rng_max - rng_min;
        std_P = range_width / 4;
        Sigma = diag(std_P) * Corr_emp * diag(std_P);

        mu_emp = mean(P_dyn, 1);
        mu_P   = min(max(mu_emp, rng_min), rng_max);

        names5 = {'kappa','vbar','sigma','rho','v0'};
        for j = 1:5
            fprintf('[RANGE] %-6s in [%.6g, %.6g]\n', names5{j}, rng_min(j), rng_max(j));
        end

    otherwise
        error('Unknown range_mode: %s. Use empirical | manual.', range_mode);
end

% Explicit intervals support the retrospective EC/ES designs without editing source.
if ~isempty(opt.ParameterLower) || ~isempty(opt.ParameterUpper)
    if isempty(opt.ParameterLower) || isempty(opt.ParameterUpper)
        error('Supply both ParameterLower and ParameterUpper.');
    end
    rng_min = double(opt.ParameterLower(:).');
    rng_max = double(opt.ParameterUpper(:).');
    % Preserve the source mean/covariance for a truncated Gaussian.
    mu_P = mean(P_dyn, 1);
    Sigma = cov(P_dyn);
end
if any(~isfinite(rng_min)) || any(~isfinite(rng_max)) || any(rng_min >= rng_max)
    error('Each parameter interval must be finite and have positive width.');
end
if any(rng_min([1 2 3 5]) <= 0) || rng_min(4) <= -1 || rng_max(4) >= 1
    error('Variance parameters must be positive and correlation bounds strictly inside (-1,1).');
end

% Harden Sigma for TMVN
if strcmpi(method_str, 'tmvn')
    Sigma = (Sigma + Sigma') / 2;
    [Vsig, Dsig] = eig(Sigma);
    Dsig = diag(max(diag(Dsig), 1e-12));
    Sigma = Vsig * Dsig * Vsig';
end

%% ------------------ Spot distribution ----------------------------------
USE_LOGNORMAL_SPOT = true;

spot_hist = src_data.SpotRate;
spot_hist = spot_hist(isfinite(spot_hist));

if USE_LOGNORMAL_SPOT
    logS = log(spot_hist);
    mu_S  = mean(logS);
    sig_S = std(logS);
else
    mu_S  = NaN;
    sig_S = NaN;
end

enlarge_S0 = 2;

if USE_LOGNORMAL_SPOT
    q1  = prctile(logS, 1);
    q99 = prctile(logS, 99);
    mid_q  = 0.5 * (q1 + q99);
    half_q = 0.5 * (q99 - q1);
    half_q_new = enlarge_S0 * half_q;

    SPOT_MIN = exp(mid_q - half_q_new);
    SPOT_MAX = exp(mid_q + half_q_new);
else
    SPOT_MIN = min(spot_hist);
    SPOT_MAX = max(spot_hist);
end

%% ------------------ Base/terms rate PCA setup ---------------------------
% Legacy input column names DomesticInterestRate and ForeignInterestRate are
% retained for compatibility. In this EUR/USD log-forward pipeline RD_mat is
% used as the base-currency yield curve and RF_mat as the terms-currency
% yield curve, so F0(tau) = S0 * exp((terms - base) * tau) in the builder.
dates = unique(src_data.Date);
n_dates = numel(dates);

RD_mat = nan(n_dates, n_tau);
RF_mat = nan(n_dates, n_tau);

for iD = 1:n_dates
    di = dates(iD);
    rows_d = (src_data.Date == di);

    for m = 1:n_tau
        rows_m = rows_d & (src_data.Maturity == tau(m));
        RD_mat(iD,m) = median(src_data.DomesticInterestRate(rows_m), 'omitnan');
        RF_mat(iD,m) = median(src_data.ForeignInterestRate(rows_m),  'omitnan');
    end
end

valid_rows = all(isfinite(RD_mat), 2) & all(isfinite(RF_mat), 2);
RD_mat = RD_mat(valid_rows, :);
RF_mat = RF_mat(valid_rows, :);

k_pca = min(3, n_tau);
rate_enlarge_factor = enlarge_factor;

% Domestic PCA
mu_rd = mean(RD_mat, 1);
C_rd  = cov(RD_mat);
[Vr, Dr] = eig(C_rd);
[eigvals_rd, idx_rd] = sort(diag(Dr), 'descend');
Ur = Vr(:, idx_rd);
lambda_rd = eigvals_rd(:);
Uk_rd = Ur(:, 1:k_pca);
Lk_rd = rate_enlarge_factor * sqrt(lambda_rd(1:k_pca));

rd_lo = prctile(RD_mat, 1);
rd_hi = prctile(RD_mat, 99);
rd_min = rd_lo - (rate_enlarge_factor - 1) .* (rd_hi - rd_lo);
rd_max = rd_hi + (rate_enlarge_factor - 1) .* (rd_hi - rd_lo);

% Foreign PCA
mu_rf = mean(RF_mat, 1);
C_rf  = cov(RF_mat);
[Vf, Df] = eig(C_rf);
[eigvals_rf, idx_rf] = sort(diag(Df), 'descend');
Uf = Vf(:, idx_rf);
lambda_rf = eigvals_rf(:);
Uk_rf = Uf(:, 1:k_pca);
Lk_rf = rate_enlarge_factor * sqrt(lambda_rf(1:k_pca));

rf_lo = prctile(RF_mat, 1);
rf_hi = prctile(RF_mat, 99);
rf_min = rf_lo - (rate_enlarge_factor - 1) .* (rf_hi - rf_lo);
rf_max = rf_hi + (rate_enlarge_factor - 1) .* (rf_hi - rf_lo);

%% ------------------ Median IV seed surface -----------------------------
IV_surface_raw = nan(n_tau, n_del);

for m = 1:n_tau
    for j = 1:n_del
        mask = (src_data.Maturity == tau(m)) & ...
               (abs(src_data.Delta - delta(j)) < 1e-12);

        IV_surface_raw(m,j) = median(src_data.ImpliedVol(mask), 'omitnan');
    end
end

% Fill missing row-wise
for m = 1:n_tau
    if any(~isfinite(IV_surface_raw(m,:)))
        row_vals = IV_surface_raw(m, isfinite(IV_surface_raw(m,:)));
        if ~isempty(row_vals)
            row_med = median(row_vals);
            IV_surface_raw(m, ~isfinite(IV_surface_raw(m,:))) = row_med;
        end
    end
end

% Fill remaining missing column-wise
col_med = median(IV_surface_raw, 'omitnan');
for j = 1:n_del
    miss = ~isfinite(IV_surface_raw(:,j));
    if any(miss)
        IV_surface_raw(miss,j) = col_med(j);
    end
end

if any(~isfinite(IV_surface_raw(:)))
    error('IV_surface_raw still contains NaN/Inf after filling.');
end

%% ------------------ Output files ---------------------------------------
summary.parameter_lower = rng_min;
summary.parameter_upper = rng_max;
summary.options = opt;
summary.source_market = data_file;
summary.source_parameters = param_file;
summary.maturities = tau;
summary.seed = rng_seed;
summary.damping = [-3 4];
summary.fourier_moment_check_enforced = false;
if opt.DryRun
    fprintf('[DRY RUN] Configuration validated; no surfaces generated or files written.\n');
    return;
end
outdir = char(opt.OutputDir);
if isempty(outdir), outdir = fullfile(root_dir, 'runs', 'synthetic'); end
if ~exist(outdir, 'dir')
    mkdir(outdir);
end

suffix_world = ternary(LOGF_WORLD, 'forward_normalised', 'realworld');
target_tag   = make_target_tag(n_target);

run_tag = sprintf('%dT_%dD_%gx_%s_%s_%s_%s_%s', n_tau, n_del, enlarge_factor, ...
    ternary(opt.ConstraintFilter, 'withCon', 'withoutCon'), char(range_mode), method_str, suffix_world, target_tag);
cleaned_out_name = fullfile(outdir, ['synthetic_surfaces_' run_tag '.csv']);

param_out_name = fullfile(outdir, ['synthetic_parameters_' run_tag '.csv']);

if ~opt.Overwrite && (isfile(cleaned_out_name) || isfile(param_out_name))
    error('Output already exists. Choose another OutputDir or explicitly set Overwrite=true.');
end

if exist(cleaned_out_name, 'file')
    delete(cleaned_out_name);
end

if exist(param_out_name, 'file')
    delete(param_out_name);
end

fprintf('[INFO] Cleaned output: %s\n', cleaned_out_name);
fprintf('[INFO] Param output:   %s\n', param_out_name);

clean_buf = table();
param_buf = table();

first_write_clean = true;
first_write_param = true;

param_keep = nan(n_target, 5);

%% ------------------ QMC setup ------------------------------------------
sob_template = [];

if any(strcmpi(method_str, {'sobol','qmc','quasi','quasimontecarlo'}))
    sob_template = sobolset(5);
    sob_template = scramble(sob_template, 'MatousekAffineOwen');
    sob_base_skip = 1024;
    sob_offset = 0;
else
    sob_base_skip = 0;
    sob_offset = 0;
end

%% ------------------ Sampling loop --------------------------------------
accepted   = 0;
n_drawn    = 0;
n_rejected = 0;
n_constraint_rejected = 0;

fprintf('[INFO] Sampling until %d accepted surfaces...\n', n_target);

while accepted < n_target

    max_candidates = opt.MaxCandidates;
    if isempty(max_candidates), max_candidates = max(1000, 100 * n_target); end
    if n_drawn >= max_candidates
        error('Candidate limit reached: accepted %d of %d. Inspect bounds and filtering; partial CSVs are preserved.', accepted, n_target);
    end

    remaining = n_target - accepted;
    this_draw = max(batch_size, min(draw_batch, max(batch_size, remaining)));
    this_draw = min(this_draw, max_candidates - n_drawn);

    % ------------------------------------------------------------
    % 1. Generate candidate parameter batch serially
    % ------------------------------------------------------------
    P_batch = sample_p5_batch( ...
        method_str, this_draw, rng_min, rng_max, mu_P, Sigma, ...
        sob_template, sob_base_skip, sob_offset);

    if any(strcmpi(method_str, {'sobol','qmc','quasi','quasimontecarlo'}))
        sob_offset = sob_offset + this_draw;
    end

    n_drawn = n_drawn + this_draw;

    % ------------------------------------------------------------
    % 2. Pre-sample spot/rate curves serially
    % ------------------------------------------------------------
    Spot_batch = ones(this_draw, 1);
    RD_batch   = zeros(this_draw, n_tau);
    RF_batch   = zeros(this_draw, n_tau);

    if ~LOGF_WORLD
        for b = 1:this_draw

            if USE_LOGNORMAL_SPOT
                Spot_i = exp(mu_S + sig_S * randn());
                Spot_i = min(max(Spot_i, SPOT_MIN), SPOT_MAX);
            else
                Spot_i = spot_hist(randi(numel(spot_hist)));
            end

            Spot_batch(b) = Spot_i;
            RD_batch(b,:) = sample_curve_pca_tmvn(mu_rd, Uk_rd, Lk_rd, rd_min, rd_max).';
            RF_batch(b,:) = sample_curve_pca_tmvn(mu_rf, Uk_rf, Lk_rf, rf_min, rf_max).';
        end
    end

    % ------------------------------------------------------------
    % 3. Evaluate candidates
    % ------------------------------------------------------------
    result_cells = cell(this_draw, 1);

    if use_parallel
        parfor b = 1:this_draw
            result_cells{b} = evaluate_one_heston_candidate( ...
                P_batch(b,:), ...
                Spot_batch(b), ...
                RD_batch(b,:).', ...
                RF_batch(b,:).', ...
                const_val, delta, tau, IV_surface_raw, opt.GenerationGuard, opt.GenerationGuardMargin);
        end
    else
        for b = 1:this_draw
            result_cells{b} = evaluate_one_heston_candidate( ...
                P_batch(b,:), ...
                Spot_batch(b), ...
                RD_batch(b,:).', ...
                RF_batch(b,:).', ...
                const_val, delta, tau, IV_surface_raw, opt.GenerationGuard, opt.GenerationGuardMargin);
        end
    end

    % ------------------------------------------------------------
    % 4. Serially collect accepted surfaces and write to disk
    % ------------------------------------------------------------
    for b = 1:this_draw

        if accepted >= n_target
            break;
        end

        res = result_cells{b};

        if ~res.ok
            n_rejected = n_rejected + 1;
            continue;
        end

        if opt.ConstraintFilter
            try
                Rcon = check_constraints_effect_Lorenzo( ...
                    res.out, res.Spot_i, ...
                    'Tol', opt.ConstraintTol, ...
                    'TolIVPos', opt.ConstraintTolIVPos, ...
                    'TolIVCalendar', opt.ConstraintTolIVCalendar, ...
                    'TolIVVertical', opt.ConstraintTolIVVertical, ...
                    'TolIVBfly', opt.ConstraintTolIVBfly, ...
                    'TolIVDupire', opt.ConstraintTolIVDupire, ...
                    'MaxIVCalendarViolFrac', opt.ConstraintMaxIVCalendarViolFrac, ...
                    'MaxIVVerticalViolFrac', opt.ConstraintMaxIVVerticalViolFrac, ...
                    'MaxIVBflyViolFrac', opt.ConstraintMaxIVBflyViolFrac, ...
                    'MaxIVDupireViolFrac', opt.ConstraintMaxIVDupireViolFrac, ...
                    'Verbose', opt.ConstraintVerbose);
            catch ME
                n_rejected = n_rejected + 1;
                n_constraint_rejected = n_constraint_rejected + 1;
                if opt.ConstraintVerbose
                    fprintf('[WARN] Constraint check failed: %s\n', ME.message);
                end
                continue;
            end

            % The paper's reported protocol filters on price-space
            % no-arbitrage conditions. IV-space quantities returned by the
            % checker are diagnostics and are not additional rejection gates.
            if ~Rcon.all_pass_price
                n_rejected = n_rejected + 1;
                n_constraint_rejected = n_constraint_rejected + 1;
                continue;
            end
        end

        if DEDUP_ENABLE
            key = mk_key(res.p5, res.Spot_i);
            if isKey(seen_keys, key)
                n_rejected = n_rejected + 1;
                continue;
            else
                seen_keys(key) = true;
            end
        end

        accepted = accepted + 1;

        % Final accepted synthetic surface ID
        res.tbl.Date(:) = accepted;
        res.param_row.Date = accepted;

        param_keep(accepted,:) = res.p5(:).';

        clean_buf = [clean_buf; res.tbl];             %#ok<AGROW>
        param_buf = [param_buf; res.param_row];       %#ok<AGROW>

        if mod(accepted, 1000) == 0
            fprintf('[INFO] Accepted %d / %d | drawn %d | rate %.3f%%\n', ...
                accepted, n_target, n_drawn, 100 * accepted / max(n_drawn, 1));
        end

        if mod(accepted, batch_size) == 0 || accepted == n_target

            append_table_csv(clean_buf, cleaned_out_name, first_write_clean);
            append_table_csv(param_buf,  param_out_name,   first_write_param);

            first_write_clean = false;
            first_write_param = false;

            clean_buf = table();
            param_buf = table();

            fprintf('[WRITE] accepted=%d/%d | drawn=%d | rejected=%d | constraint_rejected=%d\n', ...
                accepted, n_target, n_drawn, n_rejected, n_constraint_rejected);
        end
    end
end

rej_rate = n_rejected / max(n_drawn, 1);

fprintf('[STATS] Method=%s | drawn=%d | accepted=%d | rejected=%d | constraint_rejected=%d | rejection rate=%.3f\n', ...
    method_str, n_drawn, accepted, n_rejected, n_constraint_rejected, rej_rate);

fprintf('[DONE] %d surfaces written to:\n  %s\n', accepted, cleaned_out_name);
fprintf('[DONE] %d param rows written to:\n  %s\n', accepted, param_out_name);
summary.accepted = accepted;
summary.candidates_drawn = n_drawn;
summary.rejected_processed = n_rejected;
summary.constraint_rejected = n_constraint_rejected;
summary.unprocessed_candidates = n_drawn - accepted - n_rejected;
summary.surface_csv = cleaned_out_name;
summary.parameter_csv = param_out_name;
fid = fopen(fullfile(outdir, ['generation_' run_tag '.json']), 'w');
if fid < 0, error('Cannot write generation manifest.'); end
cleanup_manifest = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', jsonencode(summary, PrettyPrint=true));

end

%% ============================ Helpers ==================================

function res = evaluate_one_heston_candidate(p5, Spot_i, rd_vec, rf_vec, const_val, delta, tau, IV_surface_raw, generation_guard, guard_margin)

res = struct();
res.ok = false;
res.tbl = table();
res.param_row = table();
res.p5 = p5;
res.Spot_i = Spot_i;
res.out = struct();
res.err = "";

% Historical positive-correlation generation guard, applied before pricing.
% This does not guarantee higher/negative moment finiteness for Fourier damping.
if generation_guard && p5(4) > 0 && p5(1) <= p5(4) * p5(3) + guard_margin
    res.err = "positive-correlation generation guard";
    return;
end

try
    p_try = [p5, const_val];

    out_i = buildIVSInputFromHeston_synthetic( ...
        p_try, Spot_i, delta, tau, rd_vec, rf_vec, 1, ...
        'VolSeed', IV_surface_raw, ...
        'MaxIters', 50, ...
        'Mode', 'HestonIV', ...
        'Verbose', false);

catch ME
    res.err = "buildIVSInputFromHeston_synthetic failed: " + string(ME.message);
    return;
end

K_mat   = out_i.K;
V_mat   = out_i.V;
vol_mat = out_i.vol;
tau_mat = out_i.tau_mat;
rd_mat  = out_i.rd_mat;
rf_mat  = out_i.rf_mat;
dmat    = out_i.delta_mat;
th_mat  = out_i.theta_mat;

n_rows = numel(K_mat);

OptionType = cell(n_rows, 1);
is_call = th_mat(:) > 0;
OptionType(is_call)  = {'Call'};
OptionType(~is_call) = {'Put'};

% Keep legacy CSV column names so existing AD_NN loaders remain compatible.
tbl = table( ...
    zeros(n_rows, 1), ...
    repmat(Spot_i, n_rows, 1), ...
    tau_mat(:), ...
    OptionType, ...
    vol_mat(:), ...
    V_mat(:), ...
    dmat(:), ...
    rd_mat(:), ...
    rf_mat(:), ...
    'VariableNames', {'Date','SpotRate','Maturity','OptionType', ...
                      'ImpliedVol','OptionPrice','Delta', ...
                      'DomesticInterestRate','ForeignInterestRate'});

param_varnames = {'Date','SourceIdx','kappa','vbar','sigma','rho','v0','c1','c2','c3','c4'};
param_row = array2table([0, 0, p5, const_val], 'VariableNames', param_varnames);

res.ok = true;
res.tbl = tbl;
res.param_row = param_row;
res.p5 = p5;
res.Spot_i = Spot_i;
res.out = out_i;

end

function opt = parse_constraint_options(varargin)

ip = inputParser;
ip.addParameter('MarketDataFile', '', @(x) ischar(x) || isstring(x));
ip.addParameter('ParameterFile', '', @(x) ischar(x) || isstring(x));
ip.addParameter('OutputDir', '', @(x) ischar(x) || isstring(x));
ip.addParameter('ParameterLower', [], @(x) isempty(x) || (isnumeric(x) && numel(x)==5));
ip.addParameter('ParameterUpper', [], @(x) isempty(x) || (isnumeric(x) && numel(x)==5));
ip.addParameter('GenerationGuard', true, @(x) islogical(x) && isscalar(x));
ip.addParameter('GenerationGuardMargin', 1e-6, @(x) isnumeric(x) && isscalar(x) && isfinite(x) && x>=0);
ip.addParameter('MaxCandidates', [], @(x) isempty(x) || (isnumeric(x) && isscalar(x) && isfinite(x) && x>=1 && fix(x)==x));
ip.addParameter('Overwrite', false, @(x) islogical(x) && isscalar(x));
ip.addParameter('DryRun', false, @(x) islogical(x) && isscalar(x));
ip.addParameter('ConstraintFilter', true, @(x) islogical(x) || isnumeric(x));
ip.addParameter('ConstraintTol', 1e-5, @(x) isnumeric(x) && isscalar(x) && x >= 0);
ip.addParameter('ConstraintTolIVPos', 1e-8, @(x) isnumeric(x) && isscalar(x) && x >= 0);
ip.addParameter('ConstraintTolIVCalendar', 1e-10, @(x) isnumeric(x) && isscalar(x) && x >= 0);
ip.addParameter('ConstraintTolIVVertical', 1e-10, @(x) isnumeric(x) && isscalar(x) && x >= 0);
ip.addParameter('ConstraintTolIVBfly', 1e-10, @(x) isnumeric(x) && isscalar(x) && x >= 0);
ip.addParameter('ConstraintTolIVDupire', 1e-10, @(x) isnumeric(x) && isscalar(x) && x >= 0);
% These settings reproduce the historical diagnostic configuration. Values
% above one make the IV-shape gates non-binding even if all_pass is inspected
% outside this generator; generation itself uses all_pass_price explicitly.
ip.addParameter('ConstraintMaxIVCalendarViolFrac', 10, @(x) isnumeric(x) && isscalar(x) && x >= 0);
ip.addParameter('ConstraintMaxIVVerticalViolFrac', 10, @(x) isnumeric(x) && isscalar(x) && x >= 0);
ip.addParameter('ConstraintMaxIVBflyViolFrac', 10, @(x) isnumeric(x) && isscalar(x) && x >= 0);
ip.addParameter('ConstraintMaxIVDupireViolFrac', 10, @(x) isnumeric(x) && isscalar(x) && x >= 0);
ip.addParameter('ConstraintVerbose', false, @(x) islogical(x) || isnumeric(x));
ip.parse(varargin{:});
opt = ip.Results;
opt.ConstraintFilter = logical(opt.ConstraintFilter);
opt.ConstraintVerbose = logical(opt.ConstraintVerbose);

end

function P_batch = sample_p5_batch(method_str, draw_batch, rng_min, rng_max, mu_P, Sigma, sob_template, sob_base_skip, sob_offset)

method_str = char(method_str);

if strcmpi(method_str, 'uniform')

    U = rand(draw_batch, 5);
    P_batch = rng_min + (rng_max - rng_min) .* U;

elseif strcmpi(method_str, 'lhs')

    U = lhsdesign(draw_batch, 5, 'smooth', 'on');
    P_batch = rng_min + (rng_max - rng_min) .* U;

elseif strcmpi(method_str, 'tmvn')

    P_batch = nan(draw_batch, 5);
    filled = 0;
    max_outer = 200;

    for outer = 1:max_outer

        if filled >= draw_batch
            break;
        end

        cand_pool = max(20000, 5 * draw_batch);
        cand = mvnrnd(mu_P, Sigma, cand_pool);

        mask = all(cand >= rng_min & cand <= rng_max, 2);
        cand = cand(mask,:);

        if isempty(cand)
            continue;
        end

        n_take = min(size(cand, 1), draw_batch - filled);
        P_batch(filled+1:filled+n_take, :) = cand(1:n_take, :);
        filled = filled + n_take;
    end

    if filled < draw_batch
        error('TMVN sampler failed to fill candidate batch. Check bounds/Sigma.');
    end

elseif any(strcmpi(method_str, {'sobol','qmc','quasi','quasimontecarlo'}))

    if isempty(sob_template)
        error('Sobol object was not initialised.');
    end

    sob = sob_template;
    sob.Skip = sob_base_skip + sob_offset;

    U = net(sob, draw_batch);
    P_batch = rng_min + (rng_max - rng_min) .* U;

else

    error('Unknown method: %s', method_str);

end

end

function append_table_csv(T, filename, is_first)
% Append table to CSV without reading whole file into memory.
    if isempty(T)
        return;
    end

    if is_first
        writetable(T, filename);
    else
        % Fail visibly rather than overwriting earlier batches on an append error.
        writetable(T, filename, 'WriteMode', 'append', 'WriteVariableNames', false);
    end
end

function key = build_key(p, spot, mode, tol_p, tol_spot)

    if nargin < 3
        mode = 'p_spot';
    end

    if strcmpi(mode, 'p')
        key = sprintf('p:%s', sprintf('%0.5g_', round(p ./ tol_p) .* tol_p));
    else
        key = sprintf('p:%s|s:%0.5g', ...
            sprintf('%0.5g_', round(p ./ tol_p) .* tol_p), ...
            round(spot / tol_spot) * tol_spot);
    end

end

function r_vec = sample_curve_pca_tmvn(mu_vec, Uk, Lk, r_min, r_max)

    max_tries = 500;
    k_pca = numel(Lk);

    for t = 1:max_tries
        z = randn(k_pca, 1);
        f = Lk(:) .* z;
        r_vec = mu_vec(:) + Uk * f;

        if all(r_vec >= r_min(:) - 1e-12) && all(r_vec <= r_max(:) + 1e-12)
            return;
        end
    end

    warning('sample_curve_pca_tmvn: max_tries exceeded, using clipped mean curve.');
    r_vec = min(max(mu_vec(:), r_min(:)), r_max(:));

end

function out = ternary(cond, a, b)

    if cond
        out = a;
    else
        out = b;
    end

end

function tag = make_target_tag(n_target)

    if abs(n_target / 1000 - round(n_target / 1000)) < 1e-12
        tag = sprintf('%dK', round(n_target / 1000));
    else
        tag = sprintf('%d', round(n_target));
    end

end
