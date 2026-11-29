# bridge-condition-cw

Predicting US highway bridge condition from structural, traffic and climate data.

**Module:** 6COSC017C-n Machine Learning and Data Analytics — CW1
**Student ID:** 00017589

> Status: Week 1 — project setup. Setup and run instructions will be completed as the notebook and app are built.

## Problem

Classify each US highway bridge's condition using the FHWA Good / Fair / Poor rule
(23 CFR 490.409: minimum of NBI Items 58 Deck, 59 Superstructure, 60 Substructure; Item 62 for culverts).
The final class definition (binary Poor vs Not-Poor, or three classes) is decided after EDA.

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
data/raw/         original downloads (never edited, git-ignored)
data/processed/   cleaned outputs (git-ignored)
notebooks/        Jupyter notebook: load → EDA → prepare → train → evaluate
app/              Streamlit multi-page app (app/pages/)
report/figures/   figures exported for the written report
```

## Licence

MIT — see [LICENSE](LICENSE).
