# Data

The measurement data are third-party material and are **not redistributed** here. Download them from their original
sources and place them under `data/raw/` with the folder names below (or point `PA_DATA_ROOT` to another location).
`checksums.sha256` lists the SHA-256 hash and size of every file the code reads, so that you can confirm you have the same files:

```bash
cd data/raw && sed -E 's/^([0-9a-f]+)  (.*)  \([0-9]+ bytes\)$/\1  \2/' ../checksums.sha256 | sha256sum -c -
```

| Folder in `data/raw/` | Source | Files the code reads | Used for |
|---|---|---|---|
| `doi-10.18419-darus-5816/` | DaRUS 10.18419/DARUS-5816, S. Haussmann, *THz Power Amplifiers - Measured Wideband Modulated Input-Output Datasets*, version 1.0, 2026 | `Wfrm{A,B,C}{1,2,3}_*_aligned.mat` (9 files) and `WfrmD{1,2,3}_H-Band_InGaAs_TimeDomain_*_1GBd6.mat` (3 files, not the `_aligned` versions) | conditions A-D of the paper |
| `doi-10.18419-darus-5127/` | DaRUS 10.18419/DARUS-5127, S. Haussmann and L. Samara, *H-Band InGaAs Power Amplifier M260-003: AM/AM AM/PM-Characterization and Behavioral Modeling*, version 1.0, 2025 | `HBandMPA_M260-003_AMAM_AMPM.mat` | CW static characterization (Sec. 5) |
| `Brno_dataset/` | https://github.com/romanmarsalekBUT/60GHz_PA_data (repository README is a one-line title) | `sync_OFDM_{100SC,200SC}_QAM16_Pavgin_minus19_long.mat`, `sync_OFDM_320SC_QAM16_Pavgin_minus20_long.mat` | cross-class context only |
| `Chalmers_dataset/` | Chalmers RF WebLab, P. N. Landin et al., IEEE Microw. Mag. 16(1), 2015, doi 10.1109/MMM.2014.2367857 | `RFWebLab_GaN_2p14GHz_full.mat` | cross-class context only |
| `OpenDPD-main/datasets/APA_200MHz/`, `.../APA_200MHz_b/` | OpenDPD, Y. Wu et al., ISCAS 2024, doi 10.1109/ISCAS58744.2024.10558162; code repository https://github.com/lab-emi/OpenDPD (Apache-2.0) | `{train,val,test}_{input,output}.csv` | cross-class context only |

Notes
- Licence and terms of use: the DaRUS landing pages could not be opened from our tooling, so their licence text is **not** reproduced
  here; read it on the DaRUS page of each DOI before redistributing anything. Brno and Chalmers: no licence was found by us.
- Chalmers record provenance: `RFWebLab_GaN_2p14GHz_full.mat` was collected by the first author on 2026-04-27 through the Chalmers RF WebLab
  remote service (Cree CGH40006-TB GaN PA, 2.14 GHz, 200 MHz sampling, 100 MHz-wide QPSK-OFDM, fixed seed `rng(42)`, PAPR 7.97 dB,
  4-point power sweep). The script that produced it is `data/collection/Full_RFWebLab_collect_dataset.m`. It needs the WebLab MATLAB
  client `RFWebLab_PA_meas_v1_2.m` (v. 2024-02-27) from the service itself; that client is third-party and is not redistributed here.
  Re-running the script re-measures the PA, so a new record will not be identical to the one used in the paper.
- The cross-class records (Brno, Chalmers, OpenDPD) are corroborative only in the paper (Appendix A); the paper's four conditions
  A-D need only the two DaRUS datasets.
