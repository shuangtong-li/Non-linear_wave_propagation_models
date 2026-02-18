function func_mendousse(x_array, t_array, Nt, Nx, source_freq, p0, c0, rho0, BonA, alpha_0)
    % preallocation
    p_all = zeros(length(t_array), length(x_array));

    for ix = 1:length(x_array)
        x = x_array(ix);
        p_all(:, ix) = mendousse(x, t_array, source_freq, p0, c0, rho0, BonA, alpha_0);
    end

    if any(isnan(p_all(:)))
        warning('The Mendousse solution returned NaN values. Please check the input parameters.');
    end

    data_table = array2table(p_all);
    data_table.Properties.VariableNames = compose('Point_%d', 1:length(x_array));

    % Save to Excel
    filename = sprintf('data\\1d_mendousse_Nt_%d_Nx_%d.xlsx', Nt, Nx);
    writetable(data_table, filename);

    fprintf('Saved Mendousse solution to %s\n', filename);
end
