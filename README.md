# 🛡️ Network Intrusion Detection System (NIDS)

Binary classification of network traffic flows using a Random Forest ML pipeline.

## Quick Start

```bash
pip install -r requirements.txt

# Train (put dataset files in DATA/ first)
python main.py --dataset NSL_TXT

# OR launch the Streamlit UI
streamlit run app.py
```

## Dataset Files

| Folder | Dataset | Files |
|--------|---------|-------|
| `DATA/NSL-KDD/` | NSL-KDD | `KDDTrain+.txt`, `KDDTest+.txt`, `*.arff` |
| `DATA/CICIDS2017/` | CICIDS2017 | All `*.csv` daily capture files |
| `DATA/CUSTOM/` | Any other dataset | `*.csv` (same schema) |

## CLI Usage

```bash
python main.py --dataset NSL_TXT            # NSL-KDD text files
python main.py --dataset CICIDS2017         # CICIDS2017 CSVs
python main.py --dataset CUSTOM_CSV \
  --custom-path DATA/CUSTOM/mydata.csv \
  --label-col Label \
  --normal-values normal,benign
python main.py --dataset NSL_TXT --tune    # with GridSearchCV tuning
```

## Project Structure

```
NIDS_Project/
├── main.py               ← Backend: all ML logic
├── app.py                ← Streamlit UI (7 pages)
├── requirements.txt
├── README.md
├── DATA/
│   ├── NSL-KDD/          ← KDDTrain+.txt, KDDTest+.txt, *.arff
│   ├── CICIDS2017/       ← *.csv daily files
│   └── CUSTOM/           ← Drop any CSV dataset here
├── artifacts/            ← Auto-created: trained model + preprocessor
├── reports/
│   ├── NIDS_Project_Report.docx
│   └── NIDS_Project_Presentation.pptx
└── assets/
```

## Outputs

After training, three artifact files are saved to `artifacts/`:
- `nids_random_forest_model.joblib` — trained model
- `nids_preprocessor.joblib` — fitted scaler + encoder
- `nids_selected_features.joblib` — feature names + metadata
