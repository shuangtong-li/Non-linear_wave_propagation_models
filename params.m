function params = params()
    params.p0 = 1e-6;
    params.c0 = 1500;
    params.rho0 = 1000;
    params.alpha_0 = 1e-6;
    params.sigma = 1e-6;
    params.source_freq = 1e6;
    params.points_per_wavelength = 3;
    params.wavelength_separation = 15;
    params.pml_size = 80;
    params.pml_alpha = 1.5;
    params.CFL = 0.25;
end