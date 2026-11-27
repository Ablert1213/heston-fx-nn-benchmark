function test_price_constraints(checker_dir)
% Unit tests only: no production data or calibration outputs are loaded.
if nargin < 1
    checker_dir = fileparts(fileparts(mfilename('fullpath')));
end
old_path = path;
cleanup = onCleanup(@() path(old_path)); %#ok<NASGU>
addpath(checker_dir, '-begin');
clear check_constraints_effect_Lorenzo;
fprintf('Checker: %s\n', which('check_constraints_effect_Lorenzo'));

R = black_surface_fixture();
assert(R.all_pass_price, 'A regular zero-rate Black surface must pass all price-space checks.');
assert(R.pass_iv_pos, 'A regular positive-IV surface must pass IV positivity.');
fprintf('PASS: regular Black surface accepted by every price-space check.\n');

out = black_surface_out();
out.V(1,1) = -0.01;
R = run_checker(out);
assert(~R.pass_positivity && R.fail_positivity >= 1, ...
    'A negative option price must fail price positivity.');
fprintf('PASS: negative-price violation detected.\n');

out = repeated_surface_out([0.30, 0.35, 0.25, 0.20], ...
    [0.05, 0.10, 0.15, 0.20], 0.20);
R = run_checker(out);
assert(~R.pass_slope_call && R.fail_slope_call >= 1, ...
    'An increasing call-price interval must fail the call vertical-spread bound.');
fprintf('PASS: call vertical-spread violation detected.\n');

out = repeated_surface_out([0.30, 0.27, 0.24, 0.21], ...
    [0.20, 0.15, 0.25, 0.30], 0.20);
R = run_checker(out);
assert(~R.pass_slope_put && R.fail_slope_put >= 1, ...
    'A decreasing put-price interval must fail the put vertical-spread bound.');
fprintf('PASS: put vertical-spread violation detected.\n');

K = [0.80, 0.95, 1.05, 1.20];
C = [0.30, 0.27, 0.22, 0.10];
P = C - 1 + K;
out = repeated_surface_out(C, P, 0.20);
R = run_checker(out);
assert(~R.pass_bfly_call && ~R.pass_bfly_put, ...
    'Decreasing adjacent strike slopes must fail call and put convexity.');
assert(R.pass_slope_call && R.pass_slope_put, ...
    'The convexity fixture should remain inside the vertical-spread bounds.');
fprintf('PASS: call and put butterfly violations detected independently of slope bounds.\n');

R = fixture(0, -0.01, 0, 0);
assert(~R.pass_calendar_put, 'A decreasing fixed-strike put must fail the calendar check.');
assert(~R.pass_calendar_call, 'A decreasing fixed-strike call must fail the calendar check.');
assert_close(R.c_calendar_put, R.c_calendar_call, 1e-12, 'Fixed-strike parity');
fprintf('PASS: decreasing fixed-strike prices rejected.\n');

R = fixture(0, 0.01, 0, 0);
assert(R.pass_calendar_put && R.pass_calendar_call, 'Increasing prices should pass the calendar check.');
fprintf('PASS: increasing fixed-strike prices accepted by calendar checks.\n');

out = black_surface_out();
out.V(2,:) = out.V(1,:) - 0.01;
R = run_checker(out);
assert(~R.pass_dupire_call && ~R.pass_dupire_put, ...
    'Negative time value over positive strike curvature must fail the Dupire sign proxy.');
fprintf('PASS: call and put Dupire-proxy violations detected.\n');

out = black_surface_out();
out.vol(1,1) = -0.01;
R = run_checker(out);
assert(R.all_pass_price, 'Negative IV must not change the independent price-only acceptance gate.');
assert(~R.pass_iv_pos && R.fail_iv_pos >= 1, ...
    'A negative implied volatility must fail IV positivity.');
fprintf('PASS: negative-IV violation detected.\n');

for time_change = [-0.01, 0.01]
    R = fixture(0.03, time_change, 0, 0);
    assert_close(R.c_calendar_put, -time_change * ones(size(R.c_calendar_put)), 1e-12, 'Moving-strike correction');
    assert_close(R.c_calendar_put, R.c_calendar_call, 1e-12, 'Moving-strike parity');
end
fprintf('PASS: moving-strike correction for linear fixtures.\n');

R = fixture(0.03, 0.01, 0.04, 0.02);
assert_close(R.c_calendar_put, R.c_calendar_call, 1e-12, 'Nonzero-rate put-call parity');
fprintf('PASS: discounted put-call-parity calendar identity.\n');

S = 1.2;
rd = 0.04;
rf = 0.025;
sigma = 0.18;
max_errors = zeros(1, 5);
for T = [0.25, 0.75, 1, 3, 5]
    F = S * exp((rd-rf)*T);
    D = exp(-rd*T);
    for k = [0.75, 1, 1.25]
        K = F*k;
        [c, ck, ckk, ct] = normalised_black(k, T, sigma);
        raw = black_call(S, K, T, rd, rf, sigma);
        hK = 1e-4*K;
        hT = 1e-5;
        raw_up = black_call(S, K+hK, T, rd, rf, sigma);
        raw_dn = black_call(S, K-hK, T, rd, rf, sigma);
        raw_k = (raw_up-raw_dn)/(2*hK);
        raw_kk = (raw_up-2*raw+raw_dn)/hK^2;
        raw_t = (black_call(S, K, T+hT, rd, rf, sigma) ...
            - black_call(S, K, T-hT, rd, rf, sigma))/(2*hT);
        transformed_t = (raw_t+(rd-rf)*K*raw_k+rf*raw)/(D*F);
        errs = abs([raw/(D*F)-c, raw_k/D-ck, F*raw_kk/D-ckk, ...
            transformed_t-ct, 2*ct/(k^2*ckk)-sigma^2]);
        max_errors = max(max_errors, errs);
        assert(c >= 0 && ck >= -1 && ck <= 0 && ckk >= 0 && ct >= 0);
    end
end
assert(all(max_errors < [1e-12, 1e-6, 1e-5, 1e-6, 1e-12]), ...
    'Normalised/raw Black-price derivative identity failed.');
fprintf('PASS: 15 Black-price coordinate tests; max errors [price slope curvature calendar Dupire]:\n');
disp(max_errors);
fprintf(['ALL TESTS PASSED. The suite exercises every binding price-space family and IV positivity; ' ...
    'it does not certify historical datasets or the non-binding IV diagnostics.\n']);
end

function R = black_surface_fixture()
R = run_checker(black_surface_out());
end

function out = black_surface_out()
Krow = [0.80, 0.95, 1.05, 1.20];
T = [0.5; 1.0];
sigma = 0.20;
C = zeros(2,4);
for j = 1:2
    for i = 1:4
        C(j,i) = normalised_black(Krow(i), T(j), sigma);
    end
end
P = C - 1 + repmat(Krow, 2, 1);
out = make_out(repmat(Krow, 2, 1), C, P, sigma*ones(2,8));
end

function out = repeated_surface_out(Crow, Prow, sigma)
Krow = [0.80, 0.95, 1.05, 1.20];
out = make_out(repmat(Krow, 2, 1), repmat(Crow, 2, 1), ...
    repmat(Prow, 2, 1), sigma*ones(2,8));
end

function out = make_out(K, C, P, vol)
T = [0.5; 1.0];
out.K = [K K];
out.V = [C P];
out.tau_mat = repmat(T, 1, 8);
out.theta_mat = repmat([ones(1,4), -ones(1,4)], 2, 1);
out.y_base_mat = zeros(2,8);
out.y_terms_mat = zeros(2,8);
out.rd_mat = out.y_base_mat;
out.rf_mat = out.y_terms_mat;
out.vol = vol;
end

function R = run_checker(out)
R = check_constraints_effect_Lorenzo(out, 1, 'Tol', 1e-5, ...
    'TolIVPos', 1e-8, 'TolIVCalendar', 1e-10, ...
    'TolIVVertical', 1e-10, 'TolIVBfly', 1e-10, 'TolIVDupire', 1e-10, ...
    'MaxIVCalendarViolFrac', 10, 'MaxIVVerticalViolFrac', 10, ...
    'MaxIVBflyViolFrac', 10, 'MaxIVDupireViolFrac', 10, 'Verbose', false);
end

function R = fixture(strike_shift, time_change, rd, rf)
K = [0.8, 0.95, 1.05, 1.2];
K = [K; K+strike_shift];
T = [0.5; 1.0];
C = 0.8-0.5*K + [0; time_change];
P = C-exp(-rf*T)+K.*exp(-rd*T);
out.K = [K K];
out.V = [C P];
out.tau_mat = repmat(T, 1, 8);
out.theta_mat = repmat([ones(1,4), -ones(1,4)], 2, 1);
out.y_base_mat = rf*ones(2,8);
out.y_terms_mat = rd*ones(2,8);
out.rd_mat = out.y_base_mat;
out.rf_mat = out.y_terms_mat;
out.vol = 0.2*ones(2,8);
% Inspect calendar fields, not global acceptance: these are algebraic fixtures.
R = run_checker(out);
end

function value = black_call(S, K, T, rd, rf, sigma)
d1 = (log(S/K)+(rd-rf+sigma^2/2)*T)/(sigma*sqrt(T));
d2 = d1-sigma*sqrt(T);
value = S*exp(-rf*T)*normal_cdf(d1)-K*exp(-rd*T)*normal_cdf(d2);
end

function [c, ck, ckk, ct] = normalised_black(k, T, sigma)
d1 = (-log(k)+sigma^2*T/2)/(sigma*sqrt(T));
d2 = d1-sigma*sqrt(T);
c = normal_cdf(d1)-k*normal_cdf(d2);
ck = -normal_cdf(d2);
ckk = exp(-d2^2/2)/sqrt(2*pi)/(k*sigma*sqrt(T));
ct = exp(-d1^2/2)/sqrt(2*pi)*sigma/(2*sqrt(T));
end

function p = normal_cdf(x)
p = 0.5*erfc(-x/sqrt(2));
end

function assert_close(a, b, tol, name)
assert(all(isfinite(a(:))) && all(isfinite(b(:))), '%s: non-finite value', name);
assert(isequal(size(a),size(b)) && all(abs(a(:)-b(:)) <= tol), '%s failed', name);
end
