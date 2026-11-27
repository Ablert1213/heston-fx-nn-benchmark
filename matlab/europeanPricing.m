function option_price = europeanPricing(p,tau,K,theta,S0,Ym,Yn,N)

% Arguments validation and default values
arguments
    p(:,1) double {mustBeNumeric};
    tau double {mustBePositive};
    K double {mustBePositive};
    theta {mustBeNumeric};
    S0 double {mustBePositive};
    Ym double {mustBeNumeric};
    Yn double {mustBeNumeric};
    N {mustBePositive} = 1;
end

% Model parameters
kappa = p(    1:  N);
vbar  = p(  N+1:2*N);
sigma = p(2*N+1:3*N); 
rho   = p(3*N+1:4*N);
v0    = p(4*N+1:5*N); 
am    = p(5*N+1:6*N);
an    = p(6*N+1:7*N);
rm    = p(7*N+1:8*N);
rn    = p(8*N+1:9*N);

% Reshape to vectors
s = size(tau);
tau = tau(:);
K = K(:);
theta = theta(:);
Ym = Ym(:);
Yn = Yn(:);

% Gnoatto and Grasselli (2014) set r0m and r0n as time-independent model parameters
% that are optimised to match the yield curves; \int_0^\tau r0k dt = r0k \tau, k = m,n.

% Germano and Hao (2025) set r0m(t) and r0n(t) as time-dependent parameters
% whose integrals are set such that the yield curves are reproduced exactly;
% \int_0^\tau r0k(t) dt = y0k \tau, k = m,n.
% If rm = rn = 0 the interest rates are deterministic and y0k = yk = Yk.

% Set ym such that phi(0,tau|x0,v0) = Ym; m = base currency
b = 2*rm;
c = kappa;
d = sqrt(c.^2+sigma.^2.*b);
g = (c-d)./(c+d);
y0m = zeros(size(tau));
for i = 1:length(tau) % this should be vectorised
    y0m(i) = Ym(i) + (kappa.*vbar./sigma.^2).'*(c-d+2*log((1-g)./(1-g.*exp(-d*tau(i))))/tau(i)) ...
             + (v0./sigma.^2).'*((c-d).*(1-exp(-d*tau(i)))./(1-g.*exp(-d*tau(i))))/tau(i);
end

% Set yn such that phi(0,tau|x0,v0) = Yn; n = term currency
b = 2*rn;
c = kappa;
d = sqrt(c.^2+sigma.^2.*b);
g = (c-d)./(c+d);
y0n = zeros(size(tau));
for i = 1:length(tau) % this should be vectorised
    y0n(i) = Yn(i) + (kappa.*vbar./sigma.^2).'*(c-d+2*log((1-g)./(1-g.*exp(-d*tau(i))))/tau(i)) ...
             + (v0./sigma.^2).'*((c-d).*(1-exp(-d*tau(i)))./(1-g.*exp(-d*tau(i))))/tau(i);
end

% Fourier parameters
u = 80; % 10 5 4 upper bound of the support in real space
ngrid = 2^12; % 2^10 2^8 2^8 2^5 number of grid points

% Grid in Fourier space
dxi = pi/u; % Nyquist relation: grid step in Fourier space
xi = dxi*(0:ngrid-1); % grid in Fourier space

% figure
% hold on
option_price = zeros(size(tau));
for i = 1:length(tau)

    % Damping parameter
    if theta(i) > 0
        alpha = -3; % call
    else
        alpha =  4; % put
    end

    %% Discounted conditional characteristic function

    % Shifted grid
    xi_shifted = xi+1i*alpha;

    % Auxiliary functions to compute the shifted DCCF
    c = kappa-rho.*sigma.*(an-am)*1i*xi_shifted;
    b = (an-am).^2*xi_shifted.^2 + (an.^2-am.^2)*1i*xi_shifted - 2*(rn-rm)*1i*xi_shifted + 2*rn;
    d = sqrt(c.^2+sigma.^2.*b);
    g = (c-d)./(c+d);

    % Shifted discounted conditional characteristic function
    phi = exp((-y0n(i)+1i*xi_shifted*(y0n(i)-y0m(i)))*tau(i) ...
          + (kappa.*vbar./sigma.^2).'*((c-d)*tau(i)+2*log((1-g)./(1-g.*exp(-d*tau(i))))) ...
          + (v0./sigma.^2).'*((c-d).*(1-exp(-d*tau(i)))./(1-g.*exp(-d*tau(i)))));

    %% Fourier transform of the damped payoff

    % Log-parameters
    C = S0; % scale parameter such that S = C*exp(x)
    k = log(K(i)/C); % log strike
    l = -u; % lower bound of the support in real space
    
    % Integration bounds
    if theta(i) == 1 % call
        a = max(l,k);
        b = u;
    else % put
        a = min(k,u);
        b = l;
    end
    
    % Fusai, Germano, Marazzina 2016 Eq. (35)
    % = Green, Fusai, Abrahams 2010 Eq. (3.26) with extension to put option
    xi2 = alpha + 1i*xi;
    G = C*((exp(b*(1+xi2))-exp(a*(1+xi2)))./(1+xi2) ...
        - (exp(k+b*xi2)-exp(k+a*xi2))./xi2);
    
    % Eliminable discontinuities for xi = 0, otherwise 0/0 = NaN
    if alpha == 0
        G(1) = C*(exp(b)-exp(a)-exp(k)*(b-a));
    elseif alpha == -1
        G(1) = C*(b-a+exp(k-b)-exp(k-a));
    end
    payoff = G;
    
    %% Option price from Plancherel's theorem
    integrand = real(conj(payoff).*phi);
    option_price(i) = trapz(integrand)*dxi/pi;

end % end loop over maturities tau

% Reshape to matrix
option_price = reshape(option_price,s);

% xlabel('\xi')
% ylabel('integrand')
% legend('tau(1)','tau(end)')
% hold off
