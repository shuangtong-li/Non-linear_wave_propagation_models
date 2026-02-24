function func_mendousse(x_axis, t_axis, Nx, source_freq, p0, c0, rho0, BonA, alpha_0) 
    p_mendousse = mendousse(x_axis, t_axis, source_freq, p0, c0, rho0, BonA, alpha_0); 
    if isnan(p_mendousse(1,1)) 
        disp('Warning: The Mendousse solution returned NaN values. Please check the input parameters.'); 
    end 

    data_table = array2table(p_mendousse); 
    data_table.Properties.VariableNames = compose('Point_%d', 1:size(p_mendousse, 2)); 
    
    Nt = length(t_axis);
    filename = sprintf('data\\1d_mendousse_BonA_%d_Nt_%d_Nx_%d.xlsx', round(BonA), Nt, Nx); 
    writetable(data_table, filename); 
    fprintf('Saved mendousse solution to %s\n', filename); 
end