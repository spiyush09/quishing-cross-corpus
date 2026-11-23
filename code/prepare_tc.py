"""Step 1 of the published-dataset experiment (E4).
Loads the Trad & Chehab pickle files with the restricted loader in safe_load.py
and saves them as plain numpy arrays (X.npy, y.npy) for decode.py and run_tc.py.

Usage: python3 prepare_tc.py /path/to/unzipped/QuishingDataset/
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safe_load import load, globals_in

folder = sys.argv[1] if len(sys.argv) > 1 else "/tmp/trad_data/"
img_path = os.path.join(folder, "qr_codes_29.pickle")
lab_path = os.path.join(folder, "qr_codes_29_labels.pickle")

# Show which Python objects each file would create before loading it
for p in (img_path, lab_path):
    print(p, "creates:", globals_in(p))

X = np.asarray(load(img_path))   # shape (9987, 69, 69); 0 = black module, 1 = white; no border
y = np.asarray(load(lab_path))   # 1 = phishing, 0 = benign
print("images", X.shape, "labels", np.bincount(y.astype(int)))
np.save(os.path.join(folder, "X.npy"), X)
np.save(os.path.join(folder, "y.npy"), y)
print("saved X.npy and y.npy in", folder)
