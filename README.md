# Transformer Early-Warning System (Challenge 04) - Prototype on the committee dataset

## Run
1. Open a terminal in this folder (the one containing app.py).
2. python -m pip install -r requirements.txt
3. python -m streamlit run app.py   (press Enter if it asks for an email)
4. Browser opens at http://localhost:8501 (first load ~10-20 s).

## Files
- data/Problem4_Complete_Dataset.xlsx : committee dataset (5 sheets)
- pipeline.py : loads data, links records by name, builds features, trains XGBoost, SHAP reasons
- app.py      : Streamlit dashboard (5 tabs)
