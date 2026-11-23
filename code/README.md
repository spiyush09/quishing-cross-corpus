# Quishing cross-corpus study: code and results

Everything needed to reproduce the paper's numbers. URLs are only used as text; none is ever visited.

## Files

| File | What it does |
|---|---|
| `build_data.py` | Samples 3,000 benign + 3,000 phishing URLs from each corpus, removes cross-corpus duplicates, renders QR images (R1, R2, R3). Output: `data/` |
| `run_experiments.py` | E1 cross-corpus, rendering shift, length-matched control, perturbations, URL baselines. Output: `results/*.csv` (about 15 min on 2 CPU cores) |
| `prefix_analysis.py` | URL-prefix baseline, corpus statistics, RF pixel-importance maps |
| `make_figures.py`, `make_tables.py` | Build every figure and table in the paper from the CSV files |
| `data/urls.csv` | The 18,000 sampled URLs with corpus, label, length and QR version |
| `results/` | Raw results for every run (3 seeds) |

## Raw URL sources (download into /tmp/urls/ before running build_data.py)

- PhiUSIIL: `PhiUSIIL_Phishing_URL_Dataset.csv` (UCI dataset 967 / Mendeley 10.17632/shwpxscxy2.2). Label 1 = legitimate.
- Sahingoz et al.: `data_legitimate_36400.json`, `data_phishing_37175.json` from github.com/ebubekirbbr/pdd (folder `input/`)
- ISCX-URL2016 benign list: `1.Benign_list_big_final.csv` (from github.com/shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques, folder `DataFiles/`)
- Phishing.Database: `phishing-links-ACTIVE.txt` from github.com/Phishing-Database/Phishing.Database (retrieved 20 Nov 2026; this list changes daily)

Because the Phishing.Database list changes, rebuilding from a fresh download will give slightly different ISCX+PhDB numbers. Use `data/urls.csv` to reproduce the exact sample.

## Environment

Python 3.13, qrcode 8.2, torch 2.15, scikit-learn 1.9.1, numpy 2.5.3, Pillow 12.3. Seeds 0, 1, 2.

## Published dataset (Trad & Chehab), experiment E4

1. Download `QuishingDataset.zip` from github.com/fouadtrad/Detecting-Quishing-Attacks-with-Machine-Learning-Techniques-Through-QR-Code-Analysis and unzip it into /tmp/trad_data/.
2. Run `python3 prepare_tc.py /tmp/trad_data/`. It uses the restricted loader in `safe_load.py` (a normal pickle load can run arbitrary code) and saves the images and labels as /tmp/trad_data/X.npy and y.npy (0 = black module, 1 = white, no border).
3. `decode.py` decodes every image to URL text offline with OpenCV (about 4 minutes). No URL is visited.
4. `run_tc.py` re-renders the 18,000 URLs in the same format (version 13, level L, box 1, border 0) and runs E4. Output: `results/tc_cross.csv`, `results/tc_matched.csv` (about 17 minutes).
