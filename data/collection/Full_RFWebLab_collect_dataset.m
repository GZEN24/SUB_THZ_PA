% =========================================================
% Script:  RFWebLab_collect_dataset.m
% Purpose: Collect 4-point power sweep from RFWebLab GaN PA,
%          save OpenDPD-compatible CSVs and full MAT file
% Device:  Cree CGH40006-TB GaN, 6W, fc=2.14 GHz
% Author:  Dr. Georges Zakka El Nashef
% Version: R2023a
% Date:    2026-04-27
% =========================================================
% REQUIRES: RFWebLab_PA_meas_v1_2.m in the same folder
%           Internet connection to dpdcompetition.com
% =========================================================

clear; clc; close all;

%% ── Signal Parameters ─────────────────────────────────────────────────────
fs_Hz   = 200e6;     % Sample rate [Hz] — fixed by RFWebLab platform
bw_Hz   = 100e6;     % Signal bandwidth [Hz] — must stay inside ±80 MHz
N       = 131072;    % Samples: 2^17, even, <1e6 → ~0.655 ms at 200 MHz
Nfft    = 1024;      % OFDM FFT size
Nused   = round(Nfft * bw_Hz / fs_Hz);  % Active subcarriers = 512

%% ── Generate 5G NR-like OFDM Baseband Signal ─────────────────────────────
rng(42);  % Fixed seed — reproducible signal across sessions

symbols = (sign(randn(Nused,1)) + 1j*sign(randn(Nused,1))) / sqrt(2);  % QPSK

X = zeros(Nfft,1);
idx_sc = (Nfft/2 - Nused/2 + 1):(Nfft/2 + Nused/2);
X(idx_sc) = symbols;

x_base = ifft(ifftshift(X)) * sqrt(Nfft);

% Resample from Nfft to N samples
x = resample(real(x_base), N, Nfft) + 1j*resample(imag(x_base), N, Nfft);
x = x / max(abs(x));   % Normalize — API rescales internally, but do it cleanly

% PAPR check — must be < 20 dB (API hard limit)
PAPR_dB = 20*log10(max(abs(x)) * sqrt(N) / norm(x));
fprintf('Signal PAPR         = %.2f dB\n', PAPR_dB);
assert(PAPR_dB < 20, 'PAPR exceeds 20 dB limit — reduce Nused or regenerate signal.');

%% ── Power Sweep Definition ────────────────────────────────────────────────
% API constraint: RMSin ≤ -8 - PAPR×0.77  AND  RMSin + PAPR ≤ -8
% Fourth point uses exact safe maximum with 0.1 dB margin
RMSin_max_dBm  = -8 - PAPR_dB * 0.77;
RMSin_p4_dBm   = -8 - PAPR_dB - 0.1;   % Hard ceiling: peak power limit

fprintf('Max RMSin (formula) = %.2f dBm\n', RMSin_max_dBm);
fprintf('P4 safe ceiling     = %.2f dBm\n\n', RMSin_p4_dBm);

% Four sweep points: back-off → mid → early compression → compression knee
RMSin_sweep_dBm = [
    round((RMSin_max_dBm - 15) * 10) / 10;   % P1: deep back-off
    round((RMSin_max_dBm - 10) * 10) / 10;   % P2: mid back-off
    round((RMSin_max_dBm -  5) * 10) / 10;   % P3: early compression
    round( RMSin_p4_dBm        * 10) / 10;   % P4: compression knee (safe max)
];

fprintf('Power sweep (dBm): ');
fprintf('%.1f  ', RMSin_sweep_dBm);
fprintf('\n\n');

%% ── Measurement Loop ──────────────────────────────────────────────────────
N_points = length(RMSin_sweep_dBm);
results  = struct('RMSin',{}, 'RMSout',{}, 'Idc',{}, 'Vdc',{}, ...
                  'x',{}, 'y',{}, 'delay',{}, 'NMSE_dB',{});

for k = 1:N_points

    RMSin_k = RMSin_sweep_dBm(k);
    fprintf('── Point %d/%d | RMSin = %.1f dBm ─────────────\n', ...
            k, N_points, RMSin_k);

    %% Measure
    [y_raw, RMSout_k, Idc_k, Vdc_k] = RFWebLab_PA_meas_v1_2(x, RMSin_k);

    if isempty(y_raw)
        fprintf('  ⚠ Measurement failed — skipping point %d.\n\n', k);
        continue;
    end

    fprintf('  RMSout = %.2f dBm | Idc = %.3f A | Vdc = %.1f V\n', ...
            RMSout_k, Idc_k, Vdc_k);

    %% Time-align via cross-correlation (server introduces random delay)
    [c_corr, lag_vec] = xcorr(y_raw, x, 200);
    [~, i_max]        = max(abs(c_corr));
    delay_k           = lag_vec(i_max);

    if delay_k >= 0
        x_aligned = x(1 : end - delay_k);
        y_aligned = y_raw(delay_k + 1 : end);
    else
        x_aligned = x(-delay_k + 1 : end);
        y_aligned = y_raw(1 : end + delay_k);
    end

    Nmin      = min(length(x_aligned), length(y_aligned));
    x_aligned = x_aligned(1:Nmin);
    y_aligned = y_aligned(1:Nmin);

    %% Quick NMSE — sanity check only (not a model metric)
    gain_est = mean(conj(x_aligned) .* y_aligned) / mean(abs(x_aligned).^2);
    err      = y_aligned - gain_est * x_aligned;
    NMSE_k   = 10*log10(mean(abs(err).^2) / mean(abs(y_aligned).^2));
    fprintf('  NMSE (linear gain removed) = %.2f dB\n', NMSE_k);
    fprintf('  Delay = %d samples | Usable samples = %d\n\n', delay_k, Nmin);

    %% Store
    results(k).RMSin   = RMSin_k;
    results(k).RMSout  = RMSout_k;
    results(k).Idc     = Idc_k;
    results(k).Vdc     = Vdc_k;
    results(k).x       = x_aligned;
    results(k).y       = y_aligned;
    results(k).delay   = delay_k;
    results(k).NMSE_dB = NMSE_k;

    %% Save OpenDPD-compatible CSV
    % Columns: I_in, Q_in, I_out, Q_out — matches OpenDPD pipeline format
    T_out = table(real(x_aligned), imag(x_aligned), ...
                  real(y_aligned), imag(y_aligned), ...
                  'VariableNames', {'I_in','Q_in','I_out','Q_out'});

    fname_csv = sprintf('RFWebLab_GaN_2p14GHz_RMS%02.0f.csv', abs(RMSin_k));
    writetable(T_out, fname_csv);
    fprintf('  Saved: %s\n\n', fname_csv);

    %% Pause between calls — respect server
    if k < N_points
        pause(5);
    end

end

%% ── Save Full MAT File ────────────────────────────────────────────────────
meta.device   = 'Cree CGH40006-TB GaN 6W';
meta.fc_Hz    = 2.14e9;
meta.fs_Hz    = fs_Hz;
meta.bw_Hz    = bw_Hz;
meta.PAPR_dB  = PAPR_dB;
meta.signal   = '5G NR-like OFDM QPSK rng(42)';
meta.date     = datestr(now, 'yyyy-mm-dd');

save('RFWebLab_GaN_2p14GHz_full.mat', 'results', 'meta');
fprintf('Full dataset saved: RFWebLab_GaN_2p14GHz_full.mat\n\n');

%% ── Print Summary Table ───────────────────────────────────────────────────
fprintf('%-6s %-12s %-12s %-10s %-10s %-14s\n', ...
        'Point','RMSin(dBm)','RMSout(dBm)','Idc(A)','Gain(dB)','NMSE(dB)');
fprintf('%s\n', repmat('-',1,65));
for k = 1:length(results)
    if isempty(results(k).RMSin), continue; end
    gain_dB = results(k).RMSout - results(k).RMSin;
    fprintf('%-6d %-12.1f %-12.2f %-10.3f %-10.2f %-14.2f\n', ...
            k, results(k).RMSin, results(k).RMSout, ...
            results(k).Idc, gain_dB, results(k).NMSE_dB);
end
fprintf('\n');

%% ── AM/AM and AM/PM Plots ─────────────────────────────────────────────────
colors = {'#0072BD','#D95319','#EDB120','#77AC30'};
labels = arrayfun(@(r) sprintf('RMSin=%.0f dBm', r.RMSin), ...
                  results, 'UniformOutput', false);

figure('Name','AM/AM and AM/PM', 'Position',[100 100 1000 420]);

subplot(1,2,1); hold on; box on; grid on;
for k = 1:length(results)
    if isempty(results(k).x), continue; end
    plot(abs(results(k).x), abs(results(k).y), '.', ...
         'MarkerSize', 1, 'Color', colors{k});
end
xlabel('Input amplitude |x|',  'FontSize',11);
ylabel('Output amplitude |y|', 'FontSize',11);
title('AM/AM', 'FontSize',12);
legend(labels, 'Location','northwest', 'FontSize',8);

subplot(1,2,2); hold on; box on; grid on;
for k = 1:length(results)
    if isempty(results(k).x), continue; end
    ph = rad2deg(angle(results(k).y) - angle(results(k).x));
    % Unwrap phase cloud to [-180, 180]
    ph = mod(ph + 180, 360) - 180;
    plot(abs(results(k).x), ph, '.', ...
         'MarkerSize', 1, 'Color', colors{k});
end
xlabel('Input amplitude |x|', 'FontSize',11);
ylabel('Phase shift (°)',      'FontSize',11);
title('AM/PM', 'FontSize',12);
legend(labels, 'Location','northeast', 'FontSize',8);

sgtitle('RFWebLab GaN PA — 2.14 GHz | 4-Point Power Sweep', 'FontSize',13);