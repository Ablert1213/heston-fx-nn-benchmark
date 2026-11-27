function R = check_constraints_effect_Lorenzo(out, S0, varargin)
% =======================================================================
% Constraint diagnostics for a Heston quote-delta surface.
%
% Reference:
%   Lorenzo Lombardi, Rosaria Cerrone, Guido Germano,
%   "Model calibration with no-arbitrage constraints
%    on the option prices or on the implied volatility".
%
% Input `out` is the surface struct returned by buildIVSInputFromHeston or
% buildIVSInputFromHeston_synthetic. The checker evaluates:
%   - price positivity
%   - price calendar / vertical / butterfly / Dupire conditions
%   - IV positivity
%   - IV calendar / vertical / butterfly / Dupire conditions
%
% Price-space conditions are treated as hard gates under `Tol`.
% IV-space conditions use their own tolerances and optional fractional
% violation gates to absorb small numerical noise.
%
% Usage example:
%   R = check_constraints_effect_Lorenzo(out, S0, ...
%        'Tol',1e-10, ...
%        'TolIVPos',1e-8, ...
%        'TolIVCalendar',1e-10, ...
%        'TolIVVertical',1e-10, ...
%        'TolIVBfly',1e-10, ...
%        'TolIVDupire',1e-10, ...
%        'MaxIVCalendarViolFrac',0.2, ...  % allow 20% of points to exceed Tol
%        'MaxIVVerticalViolFrac',0.2, ...
%        'MaxIVBflyViolFrac',0.2, ...
%        'MaxIVDupireViolFrac',0.2, ...
%        'Verbose',true);
% =======================================================================

ip = inputParser;
% Price-space tolerance
ip.addParameter('Tol',           1e-12);

% IV-space tolerances (same scale as your math; you can keep them small)
ip.addParameter('TolIVPos',      1e-8);
ip.addParameter('TolIVCalendar', 1e-10);
ip.addParameter('TolIVVertical', 1e-10);
ip.addParameter('TolIVBfly',     1e-10);
ip.addParameter('TolIVDupire',   1e-10);

% Gate rates (fractions of allowed violations) - default 0 = fully strict
ip.addParameter('MaxIVCalendarViolFrac', 0.0);
ip.addParameter('MaxIVVerticalViolFrac', 0.0);
ip.addParameter('MaxIVBflyViolFrac',     0.0);
ip.addParameter('MaxIVDupireViolFrac',   0.0);

ip.addParameter('Verbose',       true);
ip.parse(varargin{:});
opt     = ip.Results;
Tol     = opt.Tol;
Verbose = opt.Verbose;

% --- Unpack --------------------------------------------------------------
K          = out.K;             % (NT x NC)
V_model    = out.V;             % (NT x NC)
tau_mat    = out.tau_mat;       % (NT x NC)
theta_mat  = out.theta_mat;     % +1=Call, -1=Put
if isfield(out, 'y_base_mat')
    Yb_mat = out.y_base_mat;    % base-currency yield
else
    Yb_mat = out.rd_mat;        % legacy base-yield slot
end
if isfield(out, 'y_terms_mat')
    Yt_mat = out.y_terms_mat;   % terms-currency yield
else
    Yt_mat = out.rf_mat;        % legacy terms-yield slot
end
vol_model  = out.vol;           % (NT x NC) implied vols

K0         = K;
tau_mat0   = tau_mat;
Yt_mat0    = Yt_mat;
Yb_mat0    = Yb_mat;

[NT,NC] = size(K);

% small helpers
strip = @(c) c(~isnan(c) & ~isinf(c));
isok  = @(c,T) all(strip(c) <= T);
cnt   = @(c,T) sum(strip(c) > T);

% gating helper for IV constraints: keeps Tol, allows a fraction of violations
gateFrac = @(c,T,maxFrac) localGateFrac(c,T,maxFrac,strip);

%% ===================== (A) PRICE-SPACE CONSTRAINTS ======================

% 1. Positivity on prices
cV = -V_model(:); % V >= 0  ->  -V <= 0

% ---------------- Split call/put ------------
isCall = (theta_mat(1,:) == +1);
isPut  = (theta_mat(1,:) == -1);
V_call = V_model(:, isCall);
V_put  = V_model(:, isPut);
K_call = K(:, isCall);
K_put  = K(:, isPut);

% Common precomps
disc_r     = exp(-Yt_mat(:,1) .* tau_mat(:,1));    % terms-currency discount
disc_q     = exp(-Yb_mat(:,1) .* tau_mat(:,1));    % base-currency discount
disc_r_mat = repmat(disc_r, 1, size(K_put,2));
disc_q_mat = repmat(disc_q, 1, size(K_put,2));

%% ====== 2) Calendar Spread (PRICE) ======================================
% ---- CALLS ----
dVtau_call_all = diff(V_call, 1, 1);         % (NT-1) x NC_call
dVK_call_all   = diff(V_call, 1, 2);         % NT x (NC_call-1)
dK_call_all    = diff(K_call, 1, 2);         % NT x (NC_call-1)
slope_call_all = dVK_call_all ./ dK_call_all;

NC_call   = size(V_call,2);
ctau_call = [];
if NC_call >= 3
    ctau_call = -( dVtau_call_all(:,1:end-1) ...
        - slope_call_all(1:end-1,:) .* (K_call(2:end,1:end-1) - K_call(1:end-1,1:end-1)) );
end
c_calendar_call = ctau_call(:);

% ---- PUTS ----
dVtau_put_all = diff(V_put, 1, 1);
dVK_put_all   = diff(V_put, 1, 2);
dK_put_all    = diff(K_put, 1, 2);
slope_put_all = dVK_put_all ./ dK_put_all;

NC_put     = size(V_put,2);
ctau_put   = [];
if NC_put >= 3
    ctau_put = dVtau_put_all(:,1:end-1) ...
      - ((slope_put_all(1:end-1,:) - disc_r_mat(1:end-1,1:end-1)) .* ...
         (K_put(2:end,1:end-1) - K_put(1:end-1,1:end-1))) ...
      - K_put(2:end,1:end-1).*disc_r_mat(2:end,1:end-1) ...
      + K_put(1:end-1,1:end-1).*disc_r_mat(1:end-1,1:end-1) ...
      + S0.*(disc_q_mat(2:end,1:end-1) - disc_q_mat(1:end-1,1:end-1));
end
c_calendar_put = -ctau_put(:);

%% ====== 3) Vertical spread (PRICE) ======================================
% Calls: slope in [-e^{-terms tau}, 0]
disc_r_rep       = repmat(disc_r, 1, size(slope_call_all,2));
c_lower_call     = -(slope_call_all + disc_r_rep); % slope >= -disc_r
c_upper_call     =  (slope_call_all);              % slope <= 0

% last interval for calls
if ~isempty(V_call)
    slope_last_c   = (V_call(:,end) - V_call(:,end-1)) ./ ...
                     (K_call(:,end) - K_call(:,end-1));
else
    slope_last_c   = [];
end
c_lower_last_c = -slope_last_c - disc_r;
c_upper_last_c =  slope_last_c;

c_slope_call_full = [c_lower_call(:); c_upper_call(:); ...
                     c_lower_last_c(:); c_upper_last_c(:)];

% Puts: slope in [0, e^{-terms tau}]
disc_r_put_rep = repmat(disc_r, 1, size(slope_put_all,2));
c_lower_put    = -(slope_put_all);                 % slope >= 0
c_upper_put    =  (slope_put_all - disc_r_put_rep);% slope <= disc_r

if ~isempty(V_put)
    slope_last_p   = (V_put(:,end) - V_put(:,end-1)) ./ ...
                     (K_put(:,end) - K_put(:,end-1));
else
    slope_last_p   = [];
end
c_lower_last_p = -slope_last_p;
c_upper_last_p =  slope_last_p - disc_r;

c_slope_put_full = [c_lower_put(:); c_upper_put(:); ...
                    c_lower_last_p(:); c_upper_last_p(:)];

%% ====== 4) Butterfly (convexity in K, PRICE) ===========================
cK2_call = [];
if size(slope_call_all,2) >= 2
    cK2_call = -( slope_call_all(:,2:end) - slope_call_all(:,1:end-1) );
end
cK2_call = cK2_call(:);

cK2_put = [];
if size(slope_put_all,2) >= 2
    cK2_put  = -( slope_put_all(:,2:end)  - slope_put_all(:,1:end-1) );
end
cK2_put  = cK2_put(:);

%% ====== 5) Dupire (local variance >= 0, PRICE) =========================
% CALL
c_sigma_call = [];
if NC_call >= 3
    d2V_dK2_call = 2 .* (slope_call_all(:,2:end) - slope_call_all(:,1:end-1)) ...
                   ./ (K_call(:,3:end) - K_call(:,1:end-2));
    cols_call    = 2:(NC_call-1);

    dtau_call     = diff(tau_mat(:,1));                         % (NT-1) x 1
    dtau_call_rep = repmat(dtau_call, 1, NC_call-1);            % (NT-1) x (NC_call-1)

    term1_call = dVtau_call_all(:, cols_call) ./ dtau_call_rep(:, cols_call-1);

    term2_call = ( (Yt_mat(1:end-1, cols_call) - Yb_mat(1:end-1, cols_call)) .* ...
                   K_call(1:end-1, cols_call) ...
                 - (K_call(2:end, cols_call) - K_call(1:end-1, cols_call)) ./ ...
                   dtau_call_rep(:, cols_call-1) ) ...
                 .* slope_call_all(1:end-1, cols_call);

    term3_call = Yb_mat(1:end-1, cols_call) .* V_call(1:end-1, cols_call);

    num_call = term1_call + term2_call + term3_call;

    den_call = 0.5 .* (K_call(1:end-1, cols_call).^2) .* d2V_dK2_call(1:end-1,:);
    epsH     = 1e-14;
    den_call = sign(den_call).*max(abs(den_call), epsH);

    c_sigma_call = -(num_call ./ den_call);
end
c_sigma_call = c_sigma_call(:);

% PUT
c_sigma_put = [];
if NC_put >= 3
    d2V_dK2_put = 2 .* (slope_put_all(:,2:end) - slope_put_all(:,1:end-1)) ...
                   ./ (K_put(:,3:end) - K_put(:,1:end-2));
    cols_put2   = 2:(NC_put-1);

    dtau_put     = diff(tau_mat(:,1));
    dtau_put_rep = repmat(dtau_put, 1, NC_put-1);

    term1_put = dVtau_put_all(:, cols_put2) ./ dtau_put_rep(:, cols_put2-1);

    term2_put = ( (Yt_mat(1:end-1, cols_put2) - Yb_mat(1:end-1, cols_put2)) .* ...
                   K_put(1:end-1, cols_put2) ...
                 - (K_put(2:end, cols_put2) - K_put(1:end-1, cols_put2)) ./ ...
                   dtau_put_rep(:, cols_put2-1) ) ...
                 .* slope_put_all(1:end-1, cols_put2);

    term3_put = Yb_mat(1:end-1, cols_put2) .* V_put(1:end-1, cols_put2);

    num_put = term1_put + term2_put + term3_put;

    den_put = 0.5 .* (K_put(1:end-1, cols_put2).^2) .* d2V_dK2_put(1:end-1,:);
    epsH    = 1e-14;
    den_put = sign(den_put).*max(abs(den_put), epsH);

    c_sigma_put = -(num_put ./ den_put);
end
c_sigma_put = c_sigma_put(:);

%% ====== PRICE-space pass/fail (STRICT) =================================
pass_positivity   = isok(cV,               Tol);
pass_calendar_call= isempty(c_calendar_call) || isok(c_calendar_call, Tol);
pass_calendar_put = isempty(c_calendar_put)  || isok(c_calendar_put,  Tol);
pass_slope_call   = isempty(c_slope_call_full) || isok(c_slope_call_full, Tol);
pass_slope_put    = isempty(c_slope_put_full)  || isok(c_slope_put_full,  Tol);
pass_bfly_call    = isempty(cK2_call) || isok(cK2_call, Tol);
pass_bfly_put     = isempty(cK2_put)  || isok(cK2_put,  Tol);
pass_dupire_call  = isempty(c_sigma_call) || isok(c_sigma_call, Tol);
pass_dupire_put   = isempty(c_sigma_put)  || isok(c_sigma_put,  Tol);

all_pass_price = pass_positivity & pass_calendar_call & pass_calendar_put & ...
                 pass_slope_call & pass_slope_put & pass_bfly_call & pass_bfly_put & ...
                 pass_dupire_call & pass_dupire_put;

%% ===================== (B) IV-SURFACE CONSTRAINTS =======================

% 0. Constraint on positive prices (using model prices)
c_price = -V_model(:);

% 1. Positivity: Xi (sigma) >= 0, so -sigma <= 0
c_pos = -vol_model(:);

% Common vol derivatives
dSigma_dtau = diff(vol_model, 1, 1) ./ diff(tau_mat0, 1, 1); 
dSigma_dK   = diff(vol_model, 1, 2) ./ diff(K0, 1, 2); 
dK_dtau     = diff(K0, 1, 1) ./ diff(tau_mat0, 1, 1);

%% 2. Durrleman Calendar Spreads:
% (d sigma / d tau) - (d sigma / d K)(dK / d tau) + sigma / (2 tau) >= 0
c_monotonicity = -(dSigma_dtau(:,1:end-1) ...
    - dSigma_dK(1:end-1,:) .* dK_dtau(:,1:end-1) ...
    + vol_model(1:end-1,1:end-1) ./ (2 .* tau_mat0(1:end-1,1:end-1)));
c_monotonicity = c_monotonicity(:);

%% 3. Durrleman Vertical Spreads:
d1_mat = ( log(S0 ./ K0) + (Yt_mat0 - Yb_mat0 + 0.5 .* vol_model.^2) .* tau_mat0 ) ...
         ./ (vol_model .* sqrt(tau_mat0));
d2_mat = d1_mat - vol_model .* sqrt(tau_mat0);

term_d1 = normcdf(-d1_mat(:,1:end-1)) ./ ...
          (normpdf(d1_mat(:,1:end-1)) .* sqrt(tau_mat0(:,1:end-1)));
term_d2 = normcdf( d2_mat(:,1:end-1)) ./ ...
          (normpdf(d2_mat(:,1:end-1)) .* sqrt(tau_mat0(:,1:end-1)));

% lower bound: 0 <= K_i * d sigma / d K + Phi(-d1) / (phi(d1) * sqrt(tau))
c_lower = -(K0(:,1:end-1) .* dSigma_dK + term_d1);
% upper bound: K_i * d sigma / d K - Phi(d2) / (phi(d2) * sqrt(tau)) <= 0
c_upper =  K0(:,1:end-1) .* dSigma_dK - term_d2;

% Last strike column: backward difference
dSigma_dK_last = (vol_model(:,end) - vol_model(:,end-1)) ./ (K0(:,end) - K0(:,end-1));
d1_last = ( log(S0 ./ K0(:,end)) + (Yt_mat0(:,end) - Yb_mat0(:,end) + 0.5 .* vol_model(:,end).^2) .* tau_mat0(:,end) ) ...
          ./ (vol_model(:,end) .* sqrt(tau_mat0(:,end)));
d2_last = d1_last - vol_model(:,end) .* sqrt(tau_mat0(:,end));

term_d1_last = normcdf(-d1_last) ./ (normpdf(d1_last) .* sqrt(tau_mat0(:,end)));
term_d2_last = normcdf( d2_last) ./ (normpdf(d2_last) .* sqrt(tau_mat0(:,end)));
c_lower_last = -(K0(:,end) .* dSigma_dK_last + term_d1_last);
c_upper_last =  K0(:,end) .* dSigma_dK_last - term_d2_last;

c_vertical = [c_lower(:); c_upper(:); c_lower_last(:); c_upper_last(:)];

%% 4. Durrleman Butterfly Spreads:
% second derivative along K (non-uniform)
d2Sigma_dK2 = 2 .* (dSigma_dK(:,2:end) - dSigma_dK(:,1:end-1)) ...
              ./ (K0(:,3:end) - K0(:,1:end-2));

% term1: squared term built from log-forward moneyness log(K/F), where
% F = S0 * exp((rd-rf) * tau).
F_bfly = S0 .* exp( (Yt_mat0 - Yb_mat0) .* tau_mat0 );
term1 = (1 - log(K0(:,2:end-1)./F_bfly(:,2:end-1)) ...
            ./ vol_model(:,2:end-1) ...
            .* K0(:,2:end-1) .* dSigma_dK(:,2:end)).^2;

% term2: negative quadratic term
term2 = -0.25 .* tau_mat0(:,2:end-1).^2 .* vol_model(:,2:end-1).^2 ...
        .* (K0(:,2:end-1) .* dSigma_dK(:,2:end)).^2;

% term3: linear term with second derivative
term3 = tau_mat0(:,2:end-1) .* vol_model(:,2:end-1) .* ...
       ( K0(:,2:end-1) .* dSigma_dK(:,2:end) ...
       + K0(:,2:end-1).^2 .* d2Sigma_dK2 );

c_durr = term1 + term2 + term3;
c_durr = -c_durr(:);   % for fmincon: need c_durr <= 0

%% 5. Dupire condition in IV-form:
F_mat0 = S0 .* exp( (Yt_mat0 - Yb_mat0) .* tau_mat0 );
F_tau  = F_mat0(1:end-1, 2:end-1);

logKF = log(K0(1:end-1, 2:end-1) ./ F_tau);

% reuse dSigma_dtau, dSigma_dK, dK_dtau
A = vol_model(1:end-1, 2:end-1) .* ...
    ( 2 .* tau_mat0(1:end-1, 2:end-1) .* ...
      ( dSigma_dtau(:,2:end-1) - dSigma_dK(1:end-1,2:end).*dK_dtau(:,2:end-1) ) ...
      + vol_model(1:end-1, 2:end-1) );

B1 = - 2 .* K0(1:end-1, 2:end-1) ...
       .* (logKF ./ vol_model(1:end-1, 2:end-1)) ...
       .* dSigma_dK(1:end-1,2:end);

B2 = (K0(1:end-1, 2:end-1) .* tau_mat0(1:end-1, 2:end-1) .* vol_model(1:end-1, 2:end-1)).^2 ...
     .* (dSigma_dK(1:end-1,2:end)).^2 ...
     .* (-1/4 - 1 ./ (vol_model(1:end-1,2:end-1).^2 .* tau_mat0(1:end-1,2:end-1)) ...
         + (logKF.^2) ./ (vol_model(1:end-1,2:end-1).^4 .* tau_mat0(1:end-1,2:end-1).^2));

B3 = tau_mat0(1:end-1, 2:end-1) .* K0(1:end-1, 2:end-1).^2 .* ...
     ( (vol_model(1:end-1, 2:end-1) ./ K0(1:end-1, 2:end-1)) .* dSigma_dK(1:end-1,2:end) ...
       + (dSigma_dK(1:end-1,2:end)).^2 ...
       + vol_model(1:end-1, 2:end-1) .* d2Sigma_dK2(1:end-1,:) );

B = 1 + B1 + B2 + B3;

c_dupire = -(A ./ B);
c_dupire = c_dupire(:);

%% ====== IV-space pass/fail WITH GATE RATES ==============================

% These two are usually kept strict with no gating because they are simple:
pass_iv_price   = isok(c_price, opt.Tol);
pass_iv_pos     = isok(c_pos,   opt.TolIVPos);

% For calendar / vertical / bfly / Dupire we allow a FRACTION of points
% to exceed TolIV* (maxFrac parameters). This implements the "gate rate".
[pass_iv_calendar, nCalViol, fracCalViol, nCalTot] = ...
    gateFrac(c_monotonicity, opt.TolIVCalendar, opt.MaxIVCalendarViolFrac);
[pass_iv_vertical, nVertViol, fracVertViol, nVertTot] = ...
    gateFrac(c_vertical,     opt.TolIVVertical, opt.MaxIVVerticalViolFrac);
[pass_iv_bfly,     nBflyViol, fracBflyViol, nBflyTot] = ...
    gateFrac(c_durr,        opt.TolIVBfly,     opt.MaxIVBflyViolFrac);
[pass_iv_dupire,   nDupViol, fracDupViol, nDupTot] = ...
    gateFrac(c_dupire,      opt.TolIVDupire,   opt.MaxIVDupireViolFrac);

all_pass_iv = pass_iv_price & pass_iv_pos & ...
              pass_iv_calendar & pass_iv_vertical & pass_iv_bfly & pass_iv_dupire;

all_pass = all_pass_price & all_pass_iv;

%% ======================= Build result struct ============================

R = struct();

% price-space flags + counts
R.pass_positivity    = pass_positivity;    R.fail_positivity    = cnt(cV, Tol);
R.pass_calendar_call = pass_calendar_call; R.fail_calendar_call = cnt(c_calendar_call, Tol);
R.pass_calendar_put  = pass_calendar_put;  R.fail_calendar_put  = cnt(c_calendar_put,  Tol);
R.pass_slope_call    = pass_slope_call;    R.fail_slope_call    = cnt(c_slope_call_full, Tol);
R.pass_slope_put     = pass_slope_put;     R.fail_slope_put     = cnt(c_slope_put_full,  Tol);
R.pass_bfly_call     = pass_bfly_call;     R.fail_bfly_call     = cnt(cK2_call,  Tol);
R.pass_bfly_put      = pass_bfly_put;      R.fail_bfly_put      = cnt(cK2_put,   Tol);
R.pass_dupire_call   = pass_dupire_call;   R.fail_dupire_call   = cnt(c_sigma_call, Tol);
R.pass_dupire_put    = pass_dupire_put;    R.fail_dupire_put    = cnt(c_sigma_put,  Tol);

R.c_positivity    = cV;
R.c_calendar_call = c_calendar_call;
R.c_calendar_put  = c_calendar_put;
R.c_slope_call    = c_slope_call_full;
R.c_slope_put     = c_slope_put_full;
R.c_bfly_call     = cK2_call;
R.c_bfly_put      = cK2_put;
R.c_dupire_call   = c_sigma_call;
R.c_dupire_put    = c_sigma_put;

% IV-space flags + counts / fractions
R.pass_iv_price       = pass_iv_price;
R.pass_iv_pos         = pass_iv_pos;
R.pass_iv_calendar    = pass_iv_calendar;
R.pass_iv_vertical    = pass_iv_vertical;
R.pass_iv_bfly        = pass_iv_bfly;
R.pass_iv_dupire      = pass_iv_dupire;

R.fail_iv_price       = cnt(c_price, opt.Tol);
R.fail_iv_pos         = cnt(c_pos,   opt.TolIVPos);
R.fail_iv_calendar    = nCalViol;
R.fail_iv_vertical    = nVertViol;
R.fail_iv_bfly        = nBflyViol;
R.fail_iv_dupire      = nDupViol;

R.frac_iv_calendar    = fracCalViol;
R.frac_iv_vertical    = fracVertViol;
R.frac_iv_bfly        = fracBflyViol;
R.frac_iv_dupire      = fracDupViol;

R.n_iv_calendar_total = nCalTot;
R.n_iv_vertical_total = nVertTot;
R.n_iv_bfly_total     = nBflyTot;
R.n_iv_dupire_total   = nDupTot;

R.c_iv_price          = c_price;
R.c_iv_pos            = c_pos;
R.c_iv_calendar       = c_monotonicity;
R.c_iv_vertical       = c_vertical;
R.c_iv_bfly           = c_durr;
R.c_iv_dupire         = c_dupire;

R.all_pass_price = all_pass_price;
R.all_pass_iv    = all_pass_iv;
R.all_pass       = all_pass;

%% ======================= Verbose output =================================
if Verbose
    fprintf(['[Lorenzo] PRICE: pos=%d calC=%d calP=%d slopeC=%d slopeP=%d ' ...
             'bflyC=%d bflyP=%d dupC=%d dupP=%d | ALL_PRICE=%d\n'], ...
        pass_positivity,pass_calendar_call,pass_calendar_put, ...
        pass_slope_call,pass_slope_put,pass_bfly_call,pass_bfly_put, ...
        pass_dupire_call,pass_dupire_put,all_pass_price);

    fprintf(['[Lorenzo] IV   : price=%d pos_sigma=%d cal=%d vert=%d bfly=%d dup=%d ' ...
             '| ALL_IV=%d | ALL=%d\n'], ...
        pass_iv_price, pass_iv_pos, pass_iv_calendar, ...
        pass_iv_vertical, pass_iv_bfly, pass_iv_dupire, ...
        all_pass_iv, all_pass);

    % Detailed gate diagnostics and suggestions
    if nCalTot > 0
        fprintf('[IV-GATE] Calendar: viol=%d / %d (frac=%.4f), Tol=%.1e, MaxFrac=%.4f\n',...
            nCalViol, nCalTot, fracCalViol, opt.TolIVCalendar, opt.MaxIVCalendarViolFrac);
        if ~pass_iv_calendar
            fprintf('[IV-SUGGEST] To pass calendar with SAME Tol, set MaxIVCalendarViolFrac >= %.4f\n',...
                fracCalViol);
        end
    end

    if nVertTot > 0
        fprintf('[IV-GATE] Vertical: viol=%d / %d (frac=%.4f), Tol=%.1e, MaxFrac=%.4f\n',...
            nVertViol, nVertTot, fracVertViol, opt.TolIVVertical, opt.MaxIVVerticalViolFrac);
        if ~pass_iv_vertical
            fprintf('[IV-SUGGEST] To pass vertical with SAME Tol, set MaxIVVerticalViolFrac >= %.4f\n',...
                fracVertViol);
        end
    end

    if nBflyTot > 0
        fprintf('[IV-GATE] Bfly    : viol=%d / %d (frac=%.4f), Tol=%.1e, MaxFrac=%.4f\n',...
            nBflyViol, nBflyTot, fracBflyViol, opt.TolIVBfly, opt.MaxIVBflyViolFrac);
        if ~pass_iv_bfly
            fprintf('[IV-SUGGEST] To pass butterfly with SAME Tol, set MaxIVBflyViolFrac >= %.4f\n',...
                fracBflyViol);
        end
    end

    if nDupTot > 0
        fprintf('[IV-GATE] Dupire  : viol=%d / %d (frac=%.4f), Tol=%.1e, MaxFrac=%.4f\n',...
            nDupViol, nDupTot, fracDupViol, opt.TolIVDupire, opt.MaxIVDupireViolFrac);
        if ~pass_iv_dupire
            fprintf('[IV-SUGGEST] To pass Dupire(sigma) with SAME Tol, set MaxIVDupireViolFrac >= %.4f\n',...
                fracDupViol);
        end
    end
end
end

%% ------- local helper: gate with fractional violations ------------------
function [pass, nViol, fracViol, nTot] = localGateFrac(c, Tol, maxFrac, strip)
vals = strip(c);
nTot = numel(vals);
if nTot == 0
    pass = true;
    nViol = 0;
    fracViol = 0.0;
    return;
end
viol = vals > Tol;
nViol = sum(viol);
fracViol = nViol / nTot;
pass = (fracViol <= maxFrac);
end
