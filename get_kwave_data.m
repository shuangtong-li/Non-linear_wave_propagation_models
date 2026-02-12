clearvars;

%% parameters
p0 = 1e-6;
c0 = 1500;
rho0 = 1000;
alpha_0 = 1e-6;
sigma = 1e-6;
source_freq = 1e6;
points_per_wavelength = 3;
wavelength_separation = 15;
pml_size = 80;
pml_alpha = 1.5;
CFL = 0.25;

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
sensor.mask = ones(Nx,1);
x_px = wavelength_separation * points_per_wavelength;
sensor.mask(source_pos + x_px) = 1;
x = x_px * dx;

sensor.record = {'p','u'};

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

%% run the simulation
sensor_data = kspaceFirstOrder1D(kgrid, medium, source, sensor, input_args{:});

%% mendousse
%t_axis = (0:(length(sensor_data) - 1)) .* dt; 
%disp(t_axis)
%func_mendousse(x * ones(size(t_axis)), t_axis, Nt, Nx, source_freq, p0, c0, rho0, BonA, alpha_0)

%% reconstruct density from ∂ρ/∂t + ∂(ρ0u)/∂x = - ∂(ρu)/∂x
u = sensor_data.ux; 
p = sensor_data.p;

[Nx, Nt] = size(u);

rho = zeros(Nx, Nt);
for n = 2:Nt-1
    du_dt = (u(:,n+1) - u(:,n-1)) / (2*dt);
    
    dp_dx = zeros(Nx,1);
    dp_dx(2:Nx-1) = (p(3:Nx,n) - p(1:Nx-2,n)) / (2*dx);
    dp_dx(1) = (p(2,n) - p(1,n)) / dx;
    dp_dx(Nx) = (p(Nx,n) - p(Nx-1,n)) / dx;
    
    u2 = u(:,n).^2;
    du2_dx = zeros(Nx,1);
    du2_dx(2:Nx-1) = (u2(3:Nx) - u2(1:Nx-2)) / (2*dx);
    du2_dx(1) = (u2(2) - u2(1)) / dx;
    du2_dx(Nx) = (u2(Nx) - u2(Nx-1)) / dx;
    
    small = 1e-12;
    denom = du_dt;
    denom(abs(denom) < small) = small;
    
    rho(:,n) = ...
        (-rho0 .* du_dt ...
        - dp_dx ...
        - 0.5 * rho0 .* du2_dx) ...
        ./ denom;
end

% boundary
rho(:,1) = rho(:,2);
rho(:,Nt) = rho(:,Nt-1);

sensor_data.rho = rho;

%% save manually

data_dir = 'data';
if ~exist(data_dir, 'dir')
    mkdir(data_dir);
end

filename = sprintf('1d_kWave_Nt_%d_Nx_%d.mat', Nt, Nx);
fullpath = fullfile(data_dir, filename);

save(fullpath, 'sensor_data', 'kgrid', 'medium', 'source', '-v7.3');
disp(['Saved k-Wave results to ', fullpath]);
