function params = params()
    params.p0 = 1e-6;                       % source pressure [Pa]
    params.c0 = 1500;                       % sound speed [m/s]
    params.rho0 = 1000;                     % density [kg/m^3]
    params.alpha_0 = 1e-6;                  % absorption coefficient [dB/(MHz^2 cm)] (original : 0.25)
    params.sigma = 1e-6;                    % shock parameter (original : 2)
    params.source_freq = 1e6;               % frequency [Hz]
    params.points_per_wavelength = 3;       % number of grid points per wavelength at f0
    params.wavelength_separation = 15;      % separation (number of waves) between the source and detector
    params.pml_size = 80;                   % PML size
    params.pml_alpha = 1.5;                 % PML absorption coefficient [Np/grid point]
    params.CFL = 0.25;                      % CFL number
end