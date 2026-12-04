% plot_bfft_compare.m
% Recreate MATLAB section-6 figure from GPU B-FFT CSV dump.
% Usage (from project dir):
%   matlab -batch "plot_bfft_compare"
% Or with explicit paths:
%   matlab -batch "plot_bfft_compare('bfft_compare_data.csv','bfft-vs-fft-comparison.png')"

function plot_bfft_compare(csvPath, pngPath)
    if nargin < 1 || isempty(csvPath)
        csvPath = 'bfft_compare_data.csv';
    end
    if nargin < 2 || isempty(pngPath)
        pngPath = 'bfft-vs-fft-comparison.png';
    end

    fid = fopen(csvPath, 'r');
    if fid < 0
        error('Cannot open %s', csvPath);
    end
    fgetl(fid);                         % "Fs,N,rel_l2"
    meta = fscanf(fid, '%f,%f,%f', 3);  % numeric meta row
    fgetl(fid);                         % consume rest of meta line
    fgetl(fid);                         % "Y_re,Y_im,Z_re,Z_im"
    data = textscan(fid, '%f%f%f%f', 'Delimiter', ',');
    fclose(fid);
    Fs = meta(1);
    N  = meta(2);
    rel_l2_err = meta(3);

    Y = complex(data{1}, data{2});
    Z = complex(data{3}, data{4});
    if numel(Y) ~= N || numel(Z) ~= N
        error('CSV length mismatch: got %d, expected N=%d', numel(Y), N);
    end

    Nfff = Fs / N * (0:N-1)' / 1e6; % Frequency axis [MHz]
    Z_norm = Z / max(abs(Z));
    Y_norm = Y / max(abs(Y));
    % Positive frequencies; for large N (e.g. 2^20) restrict to display band
    % before plotting so MATLAB is not asked to draw ~N/2 points.
    half_N = 1:floor(N/2);
    % Full IF view: old 300–323 truncated the ~27 MHz plateau past 323.
    % Default ≈ 300 .. carrier(305.1)+27+margin ≈ 335 MHz.
    fMin = 300; fMax = 335.1;
    band = half_N(Nfff(half_N) >= fMin & Nfff(half_N) <= fMax);
    if isempty(band)
        band = half_N;
    end
    fprintf('plot_bfft_compare: N=%d, plotting %d bins in [%.0f, %.0f] MHz\n', ...
        N, numel(band), fMin, fMax);

    fig = figure(6); clf;
    set(fig, 'Color', 'w', 'Position', [100 100 900 700]);

    ae1 = subplot(3,1,1);
    plot(Nfff(band), real(Z_norm(band)), 'r', 'LineWidth', 1.0); hold on; grid on;
    plot(Nfff(band), real(Y_norm(band)) - 0.1, 'b', 'LineWidth', 0.8); hold off;
    ylabel('Normalized Real Part');
    title(sprintf('B-FFT vs. Standard FFT Comparison (Rel L2 Error = %.2e, N = %d)', rel_l2_err, N));
    legend('Standard FFT (Z)', 'B-FFT (Y, offset -0.1)', 'Location', 'northeast');

    ae2 = subplot(3,1,2);
    plot(Nfff(band), imag(Z_norm(band)), 'r', 'LineWidth', 1.0); hold on; grid on;
    plot(Nfff(band), imag(Y_norm(band)) - 0.1, 'b', 'LineWidth', 0.8); hold off;
    ylabel('Normalized Imag Part');
    legend('Standard FFT (Z)', 'B-FFT (Y, offset -0.1)', 'Location', 'northeast');

    ae3 = subplot(3,1,3);
    plot(Nfff(band), 20*log10(abs(Z_norm(band)) + eps), 'r', 'LineWidth', 1.0); hold on; grid on;
    plot(Nfff(band), 20*log10(abs(Y_norm(band)) + eps) - 2, 'b', 'LineWidth', 0.8); hold off;
    ylim([-40 0]);
    ylabel('Magnitude (dB)');
    xlabel('Frequency (MHz)');
    legend('Standard FFT (Z)', 'B-FFT (Y, offset -2 dB)', 'Location', 'northeast');

    linkaxes([ae1 ae2 ae3], 'x');
    xlim([fMin fMax]);

    exportgraphics(fig, pngPath, 'Resolution', 150);
    fprintf('Saved plot: %s\n', pngPath);
end
