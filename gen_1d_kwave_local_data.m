clearvars;

%% parameters
params = jsondecode(fileread('params.json'));

% model_type = 'LinearHomo1D_2'; 
model_type = 'NonlinearHomo1D'; 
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

num_cycles = model_params.num_cycles;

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
sensor.mask = ones(Nx,1); % record every spatial and time grid points
x_px = wavelength_separation * points_per_wavelength;
x = x_px * dx;

sensor.record = {'p','u','rho'};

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

tc = 3 / source_freq;          % when the pulse occurs
stdev = num_cycles/(6*source_freq); % width of pulse

env = exp(-((kgrid.t_array - tc) / (sqrt(2) * stdev)).^2);

source.p = p0 * sin(2 * pi * source_freq * kgrid.t_array) .* env;

%% run the simulation
sensor_data = kspaceFirstOrder1D(kgrid, medium, source, sensor, input_args{:});

%% mendousse
%t_axis = (0:(length(sensor_data) - 1)) .* dt; 
%disp(t_axis)
%func_mendousse(x * ones(size(t_axis)), t_axis, Nt, Nx, source_freq, p0, c0, rho0, BonA, alpha_0)

%% reconstruct density
%sensor_data.rho = sensor_data.p ./ (c0.^2);

%% save manually
project_root = 'E:\GitHub\Non-linear_wave_propagation_models';
data_dir = fullfile(project_root, 'data');

if ~exist(data_dir, 'dir')
    mkdir(data_dir);
end

basename = sprintf('1d_kWave_BonA_%d_Nt_%d_Nx_%d_local_%d', round(BonA), Nt, Nx, num_cycles);
fullpath = fullfile(data_dir, [basename, '.mat']);

save(fullpath, 'sensor_data', 'kgrid', 'medium', 'source', '-v7.3');
disp(['Saved k-Wave results to ', fullpath]);

%% save as excel
xls_fullpath = fullfile(data_dir, [basename, '.xlsx']);
row_idx = 1:Nx;
col_idx = (Nt-200):Nt;

p_data = sensor_data.p(row_idx, col_idx);
u_data = sensor_data.ux(row_idx, col_idx);
rho_data = sensor_data.rhox(row_idx, col_idx);

writematrix(p_data, xls_fullpath, 'Sheet', 'Pressure_p');
writematrix(u_data, xls_fullpath, 'Sheet', 'Velocity_u');
writematrix(rho_data, xls_fullpath, 'Sheet', 'Density_rho');

disp(['Saved Excel file to ', xls_fullpath]);