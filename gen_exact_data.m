Nt = 500;                    % number of time steps
Nx = 500;                    % number of grid points
x = linspace(0, 1, Nx);      % location
t = linspace(0, 2e-5, Nt);      % time

source_freq = 1e6;           % source frequency
p0 = 10e6;                    % initial pressure
c0 = 1500;                   % sound speed
rho0 = 1000;                 % density
BonA = -2.0000;                    % nonlinearity parameter
alpha_0 = 1e-6;                 % absorption parameter

func_mendousse(x, t, Nt, Nx, source_freq, p0, c0, rho0, BonA, alpha_0)