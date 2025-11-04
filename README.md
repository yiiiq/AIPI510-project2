# AIPI510 Project 2 Yi Qian

This repository contains the Student Performance datasets (two Portuguese schools) and supporting code and notebooks for analysis and modeling.

Dataset
- Files:
  - `data/student-mat.csv` — student performance in Mathematics
  - `data/student-por.csv` — student performance in Portuguese language
  - `data/student.txt` — data description

Description
The data were collected by Cortez and Silva (2008) using school reports and questionnaires. They include student grades (G1, G2, G3), demographic, social and school-related features. The final grade `G3` is the target variable for regression and classification tasks in many experiments.

Repository layout
- `data/` — raw CSVs
- `notebook/` — Jupyter notebooks (e.g., `power_analysis.ipynb`)
- `src/` — Python source (e.g., `main.py`)
- `results/` — outputs like `descriptive_stats.csv`, `regression_summary.txt`

Quickstart
1. Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Open the analysis notebook:

```bash
jupyter notebook notebook/power_analysis.ipynb
```

4. Run the main script:

```bash
python src/main.py
```
