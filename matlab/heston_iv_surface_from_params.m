function [tau_out, delta_put_pos_out, iv_out] = heston_iv_surface_from_params( ...
    p5, tau, delta, S0, rd_vec, rf_vec, max_iters, market_vol, mode)
% -------------------------------------------------------------------------
% Heston IV surface wrapper with benchmark fixed-K* and diagnostic modes.
%
% MarketVol:
%   - Build K once from market IV + real spot/rates.
%   - Normalize to K* and evaluate Heston at fixed K*.
%
% HestonIV:
%   - Regenerate the quote-delta Heston surface iteratively (diagnostic).
% -------------------------------------------------------------------------

    if nargin < 4 || isempty(S0), S0 = 1.0; end
    if nargin < 5 || isempty(rd_vec), rd_vec = zeros(size(tau)); end
    if nargin < 6 || isempty(rf_vec), rf_vec = zeros(size(tau)); end
    if nargin < 7 || isempty(max_iters), max_iters = 50; end
    if nargin < 8, market_vol = []; end
    if nargin < 9 || isempty(mode)
        if ~isempty(market_vol)
            mode = 'MarketVol';
        else
            mode = 'HestonIV';
        end
    end

    tau = double(tau(:));
    rd_vec = double(rd_vec(:));
    rf_vec = double(rf_vec(:));
    delta = double(delta(:).');
    mode = string(mode);

    if mode == "Model"
        mode = "HestonIV";
    end

    if mode == "MarketVol"
        if isempty(market_vol)
            error("MarketVol mode requires market_vol.");
        end
        delta_use = delta;
        market_vol = ensure_surface_matrix_local(market_vol, numel(tau), numel(delta_use), "market_vol");
    elseif mode == "HestonIV"
        delta_use = [-0.05 -0.10 -0.15 -0.25 -0.35 -0.50 ...
                      0.50  0.35  0.25  0.15  0.10  0.05];
    else
        error("Unknown mode '%s'. Use 'MarketVol' or 'HestonIV'.", char(mode));
    end

    builder_args = {'MaxIters', max_iters, 'Mode', char(mode)};
    if mode == "MarketVol"
        builder_args = [builder_args, {'MarketVol', market_vol}];
    end

    out_i = buildIVSInputFromHeston( ...
        p5, S0, delta_use, tau, rd_vec, rf_vec, 1, builder_args{:});

    vol = out_i.vol;
    delta_row = out_i.delta_mat(1,:);
    tau_out = out_i.tau_mat(:,1);

    put_delta = delta_row;
    is_call = (delta_row > 0);
    put_delta(is_call) = -(1 - delta_row(is_call));

    keys = round(put_delta, 6);
    [uniq_pd, ~, grp] = unique(keys, 'stable');

    iv_coll = zeros(size(vol,1), numel(uniq_pd));
    for g = 1:numel(uniq_pd)
        cols = find(grp == g);
        if numel(cols) == 1
            iv_coll(:,g) = vol(:,cols);
        else
            call_col = cols(delta_row(cols) > 0);
            if ~isempty(call_col)
                iv_coll(:,g) = vol(:,call_col(1));
            else
                iv_coll(:,g) = mean(vol(:,cols),2);
            end
        end
    end

    delta_put_pos_out = -uniq_pd;
    iv_out = iv_coll;
end

function surf = ensure_surface_matrix_local(values, n_tau, n_delta, name)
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
