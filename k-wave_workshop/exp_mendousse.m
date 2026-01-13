% define the properties used in the simulation
source_freq = 1e6;      % [Hz]
p0 = 5e6;               % [Pa]
c0 = 1500;              % [m/s]
rho0 = 1000;            % [kg/m^3]
BonA = 12;
alpha_0 = 0.5;          % [dB/(MHz^2 cm)]
x = 0:75e-6:40e-3;      % [m]
t = x ./ c0;            % [s]

% compute solution
p_mendousse = mendousse(x, t, source_freq, p0, c0, rho0, BonA, alpha_0);

% plot
figure;
plot(x * 1e3, p_mendousse * 1e-6);
ylabel('Pressure [MPa]');
xlabel('Distance [mm]');
scaleFig(1, 0.65);