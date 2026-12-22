# Banknote Authentication

CCS4602 · Binary MLP on four numerical features from [UCI Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication).

## Reproduce from the repository root

Use Python 3.12 with the pinned environment (tested on 3.12.10). In a fresh checkout:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe -m pytest -q
```

Alternatively run notebooks 02, 03 and 04 in order with the project kernel. They invoke the same functions. Running the sequence regenerates local splits, replaces the fitted model and writes results. Notebook 01 describes the original dataset.

- Preparation counts each unique row once, checks labels, and writes unscaled train/test CSVs under ignored data/processed. The original 1,372 rows become 1,348 distinct rows (1,078 train and 270 test).
- Training uses a fresh StandardScaler and MLP per fold. See results/cv_fold_results.csv and training_results.csv for fold scores, means and population SDs. Convergence warnings halt training. The winner and file hashes are recorded in results/selection.json.
- Evaluation verifies selection and split consistency before writing results/test_results.csv and two figures. Reproduction repeats a fixed experiment. Do not use the test scores to adjust settings.

For inference, follow [the input contract](data_specification.md). The Streamlit UI is pending.
