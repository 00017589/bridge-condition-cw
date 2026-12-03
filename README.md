# bridge-condition-cw

Predicting US highway bridge condition (Good / Fair / Poor) from structural, traffic and climate data.

**Module:** 6COSC017C-n Machine Learning and Data Analytics — CW1
**Student ID:** 00017589
**Live app:** https://bridge-condition-cw-3a3vwrkappwbaqfj2u6ze9y.streamlit.app

## Problem

Classify each US highway bridge's condition using the FHWA Good / Fair / Poor rule
(23 CFR 490.409: minimum of NBI Items 58 Deck, 59 Superstructure, 60 Substructure; Item 62 for culverts).
Three-class supervised classification: Good, Fair, Poor.

## Data sources

| Source | Used for | Licence |
|---|---|---|
| [FHWA National Bridge Inventory 2025](https://www.fhwa.dot.gov/bridge/nbi/ascii2025.cfm) — *Delimited → Highway Bridges for all States (in a single file)* | Target and bridge features | U.S. Government work, public domain |
| [NOAA NCEI nClimDiv](https://www.ncei.noaa.gov/pub/data/cirs/climdiv/) — county-level files | Climate exposure features, joined on state + county FIPS | U.S. Government work, public domain |

Raw data is **not** stored in Git (size). Download these files into `data/raw/` and leave them unmodified:

| File | Source |
|---|---|
| `2025hwybronefiledel.zip` (53.3 MB, do not unzip) | https://www.fhwa.dot.gov/bridge/nbi/2025hwybronefiledel.zip |
| `climdiv-tmincy-v1.0.0-20261105.txt` | NOAA climdiv directory above (saved with a `.txt` extension) |
| `climdiv-tmaxcy-v1.0.0-20261105.txt` | 〃 |
| `climdiv-pcpncy-v1.0.0-20261105.txt` | 〃 |
| `county-readme.txt` | 〃 (format documentation and NOAA state codes) |

Data accessed 28 November 2026.

## Repository structure

```
data/raw/            original downloads (never edited, git-ignored)
data/processed/      cleaned outputs written by the notebook (git-ignored)
notebooks/           bridge_condition_ml.ipynb: load → EDA → prepare → train → evaluate
models/              trained pipelines written by the notebook (git-ignored)
app/                 Streamlit multi-page app
  Home.py            entry point: theme, top navigation bar
  views/             home, exploration dashboard, preprocessing, training, evaluation & prediction
  utils.py           shared features, preprocessing and UI helpers
  static/            US state map shapes (served locally; MIT, Natural Earth data)
  data/, models/     app sample, test metrics and final model (exported by notebook Section 5.7)
report/              written report (docx/pdf) and its figures
.streamlit/          app theme and server settings
requirements.in      top-level dependencies (exact versions)
requirements.txt     full dependency lock with hashes (generated from requirements.in)
Dockerfile           containerised environment
```

## Reproducing the results

The environment is pinned in two complementary ways: a **hash-locked `requirements.txt`** (native Python
locking) and a **Dockerfile** (full containerisation). Python **3.12** is required.

### Option A: local virtual environment

```bash
git clone https://github.com/00017589/bridge-condition-cw.git
cd bridge-condition-cw
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install --require-hashes -r requirements.txt
```

1. Download the five raw files listed above into `data/raw/`.
2. Run the notebook top to bottom (Kernel → Restart & Run All), or headless:
   `jupyter nbconvert --to notebook --execute --inplace notebooks/bridge_condition_ml.ipynb --ExecutePreprocessor.timeout=7200`
   A full run takes about 20 minutes on a 2-core machine with 8 GB RAM. All randomness is fixed (`RANDOM_STATE = 42`).
3. Start the app: `streamlit run app/Home.py`, then open http://localhost:8501.

The app works without the raw data: the files it needs (`app/data/`, `app/models/`) are committed.

### Option B: Docker

```bash
docker build -t bridge-condition .
docker run -p 8501:8501 bridge-condition                      # web app at http://localhost:8501
# Notebook (mount the raw data folder):
docker run -p 8888:8888 -v "$(pwd)/data:/project/data" bridge-condition \
    jupyter lab --ip=0.0.0.0 --allow-root --no-browser
```

### Updating dependencies

Edit `requirements.in`, then regenerate the lock:
`uv pip compile requirements.in --generate-hashes --universal --python-version 3.12 -o requirements.txt`

## Licence

MIT — see [LICENSE](LICENSE).
