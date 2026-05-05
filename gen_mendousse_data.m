clearvars;

%% parameters
params = jsondecode(fileread('params.json'));

model_type = 'LinearHomo1D_2'; 
%model_type = 'NonlinearHomo1D'; 
model_params = params.(model_type); 

p0 = model_params.p0;
c0 = model_params.c0;
rho0 = model_params.rho0;
alpha_0 = model_params.alpha_0;
sigma = model_params.sigma;
source_freq = model_params.source_freq;
points_per_wavelength = model_params.points_per_wavelength;
wavelength_separation = model_params.wavelength_separation;
pml_size = model_params.pml_size;
pml_alpha = model_params.pml_alpha;
CFL = model_params.CFL;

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
dt = 1 / (points_per_period * source_freq) / 2;
t_end = 25e-6;
Nt = round(t_end / dt);
kgrid.setTime(Nt, dt);

%sensor.record_start_index = kgrid.Nt - 3 * points_per_period + 1;
source.p = p0 * sin(2 * pi * source_freq * kgrid.t_array);

%% K-Wave simulation
%sensor_data = kspaceFirstOrder1D(kgrid, medium, source, sensor, input_args{:});

%% mendousse
t_axis = (0:(2*Nt-1)) .* dt; 
func_mendousse(x * ones(size(t_axis)), t_axis, Nx, source_freq, p0, c0, rho0, BonA, alpha_0)
