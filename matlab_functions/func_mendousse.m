function func_mendousse(x_axis, t_axis, Nx, source_freq, p0, c0, rho0, BonA, alpha_0) 
    p_mendousse = mendousse(x_axis, t_axis, source_freq, p0, c0, rho0, BonA, alpha_0); 
    if isnan(p_mendousse(1,1)) 
        disp('Warning: The Mendousse solution returned NaN values. Please check the input parameters.'); 
    end 
    
    Nt = length(t_axis)/2;
    filename = sprintf('data\\1d_mendousse_BonA_%d_Nt_%d_Nx_%d.mat', round(BonA), Nt, Nx); 
    save(filename, 'p_mendousse', 'x_axis', 't_axis', '-v7.3');
    fprintf('Saved mendousse solution to %s\n', filename); 
end