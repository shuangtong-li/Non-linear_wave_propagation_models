function func_mendousse(x_array, t_array, Nt, Nx, source_freq, p0, c0, rho0, BonA, alpha_0)
    for i in x_array
    p_mendousse = mendousse(i, t_array, source_freq, p0, c0, rho0, BonA, alpha_0);
    data_table = array2table(p_mendousse);
    data_table.Properties.VariableNames = compose('Point_%d', 1:size(p_mendousse, 2));
    end

    if isnan(p_mendousse(1,1))
    disp('Warning: The Mendousse solution returned NaN values. Please check the input parameters.');
    end
    
    filename = sprintf('data\\1d_mendousse_Nt_%d_Nx_%d.xlsx', Nt, Nx);
    writetable(data_table, filename);
    
    fprintf('Saved mendousse solution to %s\n', filename);
end
