function func_mendousse(x, t, Nt, Nx, source_freq, p0, c0, rho0, BonA, alpha_0)
    p_mendousse = mendousse(x, t, source_freq, p0, c0, rho0, BonA, alpha_0);

    if isnan(p_mendousse(1,1))
    disp('Warning: The Mendousse solution returned NaN values. Please check the input parameters.');
    end

    data_table = array2table(p_mendousse);
    data_table.Properties.VariableNames = compose('Point_%d', 1:size(p_mendousse, 2));
    
    filename = sprintf('data\\1d_mendousse_Nt_%d_Nx_%d.xlsx', Nt, Nx);
    writetable(data_table, filename);
    
    fprintf('Saved mendousse solution to %s\n', filename);
end
