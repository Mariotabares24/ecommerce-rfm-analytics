@ECHO OFF
SETLOCAL EnableDelayedExpansion
ECHO ============================================================
ECHO  E-commerce RFM Analytics Pipeline - Full Run
ECHO ============================================================

ECHO.
ECHO Step 1: Creating database schema...
psql -U postgres -d ecommerce_rfm_db -f sql/01_create_schema.sql
IF ERRORLEVEL 1 (ECHO ERROR in schema creation. Stopping. & EXIT /B 1)

ECHO.
ECHO Step 2: Ingesting 8 Olist CSV tables...
python src/ingest.py
IF ERRORLEVEL 1 (ECHO ERROR in ingestion. Stopping. & EXIT /B 1)

ECHO.
ECHO Step 3: Cleaning data ^(10 quality rules^)...
python src/clean.py
IF ERRORLEVEL 1 (ECHO ERROR in cleaning. Stopping. & EXIT /B 1)

ECHO.
ECHO Step 4: Computing RFM scores, CLV, and K-means clusters ^(k=4^)...
python src/rfm_engine.py
IF ERRORLEVEL 1 (ECHO ERROR in RFM engine. Stopping. & EXIT /B 1)

ECHO.
ECHO Step 5: Training XGBoost churn model + SHAP analysis...
python src/churn_model.py
IF ERRORLEVEL 1 (ECHO ERROR in churn model. Stopping. & EXIT /B 1)

ECHO.
ECHO Step 6: Running DistilBERT NLP sentiment analysis on reviews...
python src/sentiment_nlp.py
IF ERRORLEVEL 1 (ECHO ERROR in NLP. Stopping. & EXIT /B 1)

ECHO.
ECHO Step 7: Generating LLM insights via Anthropic API...
python src/llm_insights.py
IF ERRORLEVEL 1 (ECHO ERROR in LLM insights. Stopping. & EXIT /B 1)

ECHO.
ECHO Step 8: Generating EDA charts...
python src/eda.py
IF ERRORLEVEL 1 (ECHO ERROR in EDA. Stopping. & EXIT /B 1)

ECHO.
ECHO Step 9: Generating Excel report...
python src/excel_report.py
IF ERRORLEVEL 1 (ECHO ERROR in Excel report. Stopping. & EXIT /B 1)

ECHO.
ECHO Step 10: Running all tests...
pytest tests/ -v
IF ERRORLEVEL 1 (ECHO TEST FAILURES DETECTED. Review above. & EXIT /B 1)

ECHO.
ECHO ============================================================
ECHO  Pipeline complete.
ECHO  Launching Streamlit dashboard at http://localhost:8501 ...
ECHO ============================================================
streamlit run src/dashboard.py
