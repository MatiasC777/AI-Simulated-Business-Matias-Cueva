# Career Venture Lab — Pathway ROB-2 (Precalculus | Robotics Kit and Repair Studio)

## Stage 1 Setup & Local Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```
3. Run automated Stage 1 tests:
   ```bash
   python -m unittest discover -s tests
   ```
   Or click **Run All 7 Automated Stage 1 Checks** inside **Tab 4 (Ledger & Fixture Tests)** of the dashboard.

## Included Files
- `app.py` — Complete Stage 1 Streamlit dashboard (Inputs, Precalculus Foundation/Applied/Advanced models, Deterministic ROB Ledger, JSON Save/Restore, and Acceptance Suite)
- `requirements.txt` — Python package dependencies
- `sample_data/monthly_fixture.csv` — Official 3-month ROB replay fixture
- `tests/test_rob2.py` — Standalone unit tests verifying ROB accounting and Precalculus equations
- `README.md` — Setup and verification instructions
