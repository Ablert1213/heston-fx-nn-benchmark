function vol = black_iv_normalised(K_star, tau, value, option_class)
% Normalised Black IVs, using one array call where supported by MATLAB.
% Preserve the historical per-quote exception handling if the array call fails.
K_star = K_star(:);
tau = tau(:);
value = value(:);
option_class = option_class(:);
try
    vol = blsimpv(1, K_star, 0, tau, abs(value), ...
        'Yield', 0, 'Class', option_class, 'Method', 'jackel2016');
catch
    vol = nan(size(tau));
    for i = 1:numel(tau)
        try
            vol(i) = blsimpv(1, K_star(i), 0, tau(i), abs(value(i)), ...
                'Yield', 0, 'Class', option_class{i}, 'Method', 'jackel2016');
        catch
            vol(i) = NaN;
        end
    end
end
vol = vol(:);
end
