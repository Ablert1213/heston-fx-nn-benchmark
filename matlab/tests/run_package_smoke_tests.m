function run_package_smoke_tests()
% Small deterministic checks only: no datasets, training or calibration runs.
test_dir = fileparts(mfilename('fullpath'));
matlab_dir = fileparts(test_dir);
root = fileparts(matlab_dir);
addpath(matlab_dir, test_dir, '-begin');
test_price_constraints(matlab_dir);

files = dir(fullfile(matlab_dir, '*.m'));
for i = 1:numel(files)
    issues = checkcode(fullfile(files(i).folder, files(i).name), '-id');
    % Report warnings, but fail on parse errors rather than legacy style warnings.
    assert(~any(strcmp({issues.id}, 'PARSE')), 'MATLAB parse error in %s', files(i).name);
end

tau = [1/3; 0.5; 0.75; 1; 1.5; 2; 3; 4; 5];
delta = [-0.05 -0.1 -0.15 -0.25 -0.35 0.5 0.35 0.25 0.15 0.1 0.05];
vol = 0.10*ones(9,11);
base = 0.02*ones(9,1); terms = 0.04*ones(9,1); spot = 1.1;
out = buildIVSInputFromHeston([0.8 0.009 0.18 -0.3 0.006], spot, delta, tau, base, terms, 1, ...
    'Mode','MarketVol','MarketVol',vol);
assert(isequal(size(out.vol), [9 11]) && all(isfinite(out.vol(:))) && all(out.vol(:)>0));
assert(max(abs(out.K_star(:,6)-exp(0.5*0.1^2*tau)))<1e-12, 'ATM must use DNS rather than K=F.');
% Unit spot/rate scaling must leave the fixed-K* numerical Heston IV unchanged.
out0 = buildIVSInputFromHeston([0.8 0.009 0.18 -0.3 0.006], 1, delta, tau, zeros(9,1), zeros(9,1), 1, ...
    'Mode','MarketVol','MarketVol',vol);
assert(max(abs(out.K_star(tau>=1,:)-out0.K_star(tau>=1,:)),[],'all')<1e-12);
assert(max(abs(out.vol(tau>=1,:)-out0.vol(tau>=1,:)),[],'all')<1e-8);
assert(contains(which('europeanPricing'), matlab_dir), 'Pricing resolved outside package.');
fprintf('PASS: 99-node pricing, DNS ATM and forward-delta normalisation.\n');

for method = {'uniform','lhs','qmc','tmvn'}
    cfg = generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
        method{1}, 1, 2, 66, 'empirical','logf',1,false,[],1,'DryRun',true);
    assert(cfg.options.GenerationGuard && cfg.options.ConstraintFilter);
    assert(cfg.options.ConstraintTol==1e-5);
    assert(~cfg.fourier_moment_check_enforced);
    assert(contains(cfg.source_market, root));
end
fprintf('PASS: all four samplers configure without generating any surfaces.\n');
canonical = generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
    'lhs',1,2,66,'empirical','forward-normalised',1,false,[],1,'DryRun',true);
legacy = generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
    'lhs',1,2,66,'empirical','logf',1,false,[],1,'DryRun',true);
assert(isequaln(canonical, legacy), 'Forward-normalised alias changed generation settings.');
fprintf('PASS: forward-normalised and legacy logf modes use identical settings.\n');
fprintf('ALL PACKAGE MATLAB SMOKE TESTS PASSED.\n');
end
