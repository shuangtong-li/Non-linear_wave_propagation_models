clearvars;

%% parameters
params = jsondecode(fileread('LinearHomo1D.json'));
p0 = params.LinearHomo1D.p0;
c0 = params.LinearHomo1D.c0;
rho0 = params.LinearHomo1D.rho0;
alpha_0 = params.LinearHomo1D.alpha_0;
sigma = params.LinearHomo1D.sigma;
source_freq = params.LinearHomo1D.source_freq;
points_per_wavelength = params.LinearHomo1D.points_per_wavelength;
wavelength_separation = params.LinearHomo1D.wavelength_separation;
pml_size = params.LinearHomo1D.pml_size;
pml_alpha = params.LinearHomo1D.pml_alpha;
CFL = params.LinearHomo1D.CFL;

%% grid
dx = c0 / (points_per_wavelength * source_freq);
Nx = wavelength_separation * points_per_wavelength + 20;
kgrid = kWaveGrid(Nx, dx);

%% medium
medium.sound_speed = c0;
medium.density = rho0;
medium.alpha_power = 2;
medium.alpha_coeff = alpha_0;
f_max = min(medium.sound_speed) / (2 * dx); 

%% source
source_pos = 10;
source.p_mask = zeros(Nx, 1);
source.p_mask(source_pos) = 1;

%% sensor
sensor.mask = zeros(Nx, 1);
x_px = wavelength_separation * points_per_wavelength;
sensor.mask(source_pos + x_px) = 1;
x = x_px * dx;

%% nonlinearity
mach_num = p0 / (rho0 * c0.^2);
k = 2 * pi * source_freq / c0;
BonA = 2 * (sigma / (mach_num * k * x) - 1);
medium.BonA = BonA;

input_args = {'PlotFreq', 20, 'PlotScale', [-1, 1] * p0 * 1.05, ...
    'PMLInside', false, 'PMLSize', pml_size, 'PMLAlpha', pml_alpha};

%% time
points_per_period = round(points_per_wavelength / CFL);
dt = 1 / (points_per_period * source_freq);
t_end = 25e-6;
Nt = round(t_end / dt);
kgrid.setTime(Nt, dt);

%sensor.record_start_index = kgrid.Nt - 3 * points_per_period + 1;
source.p = p0 * sin(2 * pi * source_freq * kgrid.t_array);

%% K-Wave simulation
%sensor_data = kspaceFirstOrder1D(kgrid, medium, source, sensor, input_args{:});

%% mendousse
t_axis = (0:Nt-1) .* dt; 
func_mendousse(x * ones(size(t_axis)), t_axis, Nx, source_freq, p0, c0, rho0, BonA, alpha_0)
