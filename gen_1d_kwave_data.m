clearvars;

%% parameters
params = jsondecode(fileread('params.json'));
fieldnames(params)
case_name = 'BonA_0';

p0 = params.(case_name).p0;
c0 = params.(case_name).c0;
rho0 = params.(case_name).rho0;
alpha_0 = params.(case_name).alpha_0; % control attenuation
alpha_0 = 6;
% sigma = params.(case_name).sigma; % control nonlinearity
source_freq = params.(case_name).source_freq;
points_per_wavelength = params.(case_name).points_per_wavelength;
wavelength_separation = params.(case_name).wavelength_separation;
pml_size = params.(case_name).pml_size;
pml_alpha = params.(case_name).pml_alpha;
CFL = params.(case_name).CFL;

BonA = params.(case_name).BonA;
Nt = params.(case_name).Nt;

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
% mach_num = p0 / (rho0 * c0.^2);
% k = 2 * pi * source_freq / c0;
% BonA = 2 * (sigma / (mach_num * k * x) - 1);
medium.BonA = BonA;

input_args = {'PlotFreq', 20, 'PlotScale', [-1, 1] * p0 * 1.05, ...
    'PMLInside', false, 'PMLSize', pml_size, 'PMLAlpha', pml_alpha};

%% time
points_per_period = round(points_per_wavelength / CFL);
dt = 1 / (points_per_period * source_freq);
%t_end = 25e-6;
%Nt = round(t_end / dt);
t_end = round(Nt * dt);
kgrid.setTime(Nt, dt);

tc = 3 / source_freq;          % Center time of the pulse 
stdev = 1 / source_freq;       % Standard deviation / width of the pulse

env = exp(-((kgrid.t_array - tc) / (sqrt(2) * stdev)).^2);

source.p = p0 * sin(2 * pi * source_freq * kgrid.t_array) .* env;

%sensor.record_start_index = kgrid.Nt - 3 * points_per_period + 1;
%source.p = p0 * sin(2 * pi * source_freq * kgrid.t_array);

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

%filename = sprintf('1d_kWave_BonA_%d_Nt_%d_Nx_%d_y2.mat', round(BonA), Nt, Nx);
filename = sprintf('1d_kWave_BonA_4_no_absorption.mat');
%filename = sprintf('1d_kWave_BonA_0_with_absorption.mat');

fullpath = fullfile(data_dir, filename);

%save(fullpath, 'sensor_data', 'kgrid', 'medium', 'source', '-v7.3');
%disp(['Saved k-Wave results to ', fullpath]);



