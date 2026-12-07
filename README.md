# Clinical AI Bias Audit
**Project Owner:** Valentina Palama

A Streamlit research prototype for exploring how binary prediction scores perform across demographic groups. It validates an uploaded patient-style CSV, calculates overall and subgroup metrics, compares fairness gaps, displays charts and findings, and creates a downloadable PDF report for the completed audit.

## Project Timeline

The initial research prototype was developed on November 3, 2026. This repository represents a subsequent public release of the existing prototype. The repository publication date does not reflect the original development date.

> **Research demonstration only.** The bundled example data is synthetic; uploaded files are analyzed as provided. This application is not a clinical tool, does not provide diagnoses, and is not a validated fairness assessment. Results are not clinical evidence and make no HIPAA, FDA, or other regulatory compliance claim.

## What the application does

The app has three tabs:

1. **Data Overview** — upload a CSV, inspect its columns and records, see validation and data-quality checks, and review how many records are eligible for a selected comparison.
2. **Bias Audit** — select a comparison (group, sex, or age bands), set a prediction threshold, and run the audit. The app shows overall performance, subgroup metrics, classification counts, fairness gaps, charts, and findings. Changing settings makes the previous results stale until the audit is run again.
3. **Audit Report** — review the latest completed audit and download its PDF report, including the audit ID and dataset SHA-256 fingerprint.

The app starts with no dataset loaded. Upload the included `data/simulated_patients.csv` to try the synthetic example.

### CSV format

Required columns:

| Column | Expected values |
| --- | --- |
| `label` | Actual outcome, numeric `0` or `1` |
| `score` | Prediction score from `0` to `1` |
| `age` | Numeric age from `0` to `120` |
| `sex` | A non-empty category. `F`/`female` and `M`/`male` are combined; other categories are retained as recorded. |
| `group` | Any non-empty category; group labels are discovered from the uploaded data. |

Optional columns are `patient_id` and `severity`. The app reports missing or invalid values and excludes records only from analyses that require the affected value. For example, a missing age does not by itself exclude a record from a sex comparison.

## Metrics and interpretation

- A prediction is positive when `score >= threshold`.
- Metrics with a zero denominator are reported as **Not estimable**.
- Demographic parity gap is the difference between the highest and lowest group selection rates.
- Equal opportunity gap is the difference between the highest and lowest group sensitivities.
- Equalized odds gap is the larger of the sensitivity gap and false-positive-rate gap.
- Fairness gaps are reported in percentage points (pp), not percent change.
- A gap is reported only when its rate is estimable for every comparison group; missing group rates are not silently omitted.
- Group comparisons use the category values recorded in the uploaded data; the application does not assign demographic meaning to them.

These measures describe different aspects of performance. A gap by itself does not establish bias or fairness.

## Run locally

Python 3 and `pip` are required. From this directory:

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit prints the local address in the terminal; it is usually <http://localhost:8501>. Stop the server with `Ctrl+C`.

To run the automated test suite:

```bash
python -m pytest
```

## Deploy with Streamlit Community Cloud

This project is a standard Streamlit app and includes pinned Python dependencies in `requirements.txt`. For the simplest deployment, make this project directory the root of a GitHub repository so `app.py`, `requirements.txt`, `config.py`, `components/`, `modules/`, and `data/` remain together. Keep the synthetic sample file in the repository if you want users to be able to upload it from the app's project files manually; it is not loaded automatically.

1. Push the project to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account that can access the repository.
3. Choose **Create app**, then select the repository and branch.
4. Set the app's main file path to `app.py` and deploy.
5. Open the deployed URL and upload a CSV on the Data Overview tab.

Community Cloud uses the repository's dependency file to build the environment. See the official [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), and [file organization guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) for current instructions. Changes pushed to the connected repository can be deployed through Community Cloud.

## Project structure

```text
app.py                    Streamlit entry point
config.py                 App labels, constants, and metric definitions
components/               UI tabs, sidebar, styles, and session state
modules/                  Data validation, analysis, charts, and PDF generation
data/simulated_patients.csv
                           Synthetic example dataset
tests/                    Automated tests
requirements.txt          Pinned Python dependencies
```

## Development acknowledgment
This research prototype was developed with technical assistance from an external developer.
