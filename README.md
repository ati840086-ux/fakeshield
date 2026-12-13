# 🛡️ FakeShield - Fake Social Media Account Detection

Prototype for the *Innovation & Design Thinking Lab (BCIDTL158/258)*, Team ID AtriaIDT/CSE&DS/2026-27/A-001.

**HMW:** How might we help users identify fake social media accounts early and report them easily?

A Random Forest classifier + Streamlit app. The user enters profile details and gets
**Real / Fake**, a **risk score**, the **reasons**, and **report / safety tips**.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/generate_dataset.py  # synthetic demo data (replace with a real dataset)
python -m fakeshield.train       # trains model, writes models/metrics.json
streamlit run app.py
pytest                           # run tests
```

## Structure
| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI (3 pages) |
| `fakeshield/features.py` | the 11 model features |
| `fakeshield/train.py` | training, metrics, decision threshold |
| `fakeshield/predict.py` | scoring + explanations |
| `data/generate_dataset.py` | synthetic dataset generator |
| `tests/` | pytest tests |

## Using a real dataset
Download a public labelled dataset (e.g. Kaggle Instagram fake/genuine accounts), map its columns to the
names in `fakeshield/features.py`, save as `data/profiles.csv` with an `is_fake` column (1 = fake), re-run training.
Note: the demo data is synthetic, so its ~98% accuracy is NOT a real-world result.

## Team workflow
`main` is protected. Work on `feature/<name>` branches, open a Pull Request, get one teammate review, then merge.
