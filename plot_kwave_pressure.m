%% Plot pressure from k-Wave data

clear;
close all;
clc;

% Data file
filename = 'data/1d_kWave_BonA_6_Nt_10000_Nx_1520_local_6.mat';

% Load data
data = load(filename);

% Display variables in the MAT file
disp('Variables in the MAT file:');
disp(fieldnames(data));

% Get pressure data
if isfield(data, 'p')
    p = data.p;
elseif isfield(data, 'sensor_data') && isfield(data.sensor_data, 'p')
    p = data.sensor_data.p;
else
    error('Pressure data not found. Check the variable names displayed above.');
end

% Display pressure size
fprintf('Pressure data size: %d x %d\n', size(p,1), size(p,2));

%% Plot pressure

figure;

imagesc(p);
axis xy;
xlabel('Time index');
ylabel('Spatial index');
title('Pressure field');
colorbar;

%% Plot pressure at a specific time

% Select a time index
t_index = 3000;

figure;

plot(p(:, t_index), 'LineWidth', 1.2);

xlabel('Spatial index');
ylabel('Pressure (Pa)');
title(sprintf('Pressure at time index %d', t_index));

grid on;
