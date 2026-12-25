# Customer Review Sentiment Analysis — Implementation Plan

## 1. Project Overview
A beginner-to-intermediate **Data Engineering + Machine Learning** project built around customer reviews. The goal is to practice end-to-end data engineering fundamentals (schema design, idempotent bulk loading, Bronze/Silver layering, SQL indexing, and preventing ML data leakage) alongside classical NLP classification and a lightweight interactive dashboard—without unnecessary infrastructure like Airflow, Docker, or cloud services.

### Core Tech Stack
* **Language:** Python 3.10+
* **Data Processing:** Pandas, NumPy
* **Database & ORM:** PostgreSQL, SQLAlchemy, `psycopg2-binary`
* **Machine Learning:** Scikit-learn (`TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`, `Pipeline`), `joblib`
* **Dashboard:** Streamlit

---

## 2. Dataset Used
* **Name:** Amazon Fine Food Reviews
* **Source:** [Kaggle — Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
* **File:** `Reviews.csv` (~300 MB, ~568,454 rows, 10 columns)
* **Known Dataset Characteristics:**
  * **Duplicate reviews:** The same user often posted identical review text at the exact same timestamp across multiple `ProductId`s (e.g., different flavors or pack sizes of the same product).
  * **HTML artifacts:** Review text contains tags such as `<br />` and HTML entities.
  * **Class imbalance:** Ratings are heavily skewed (~78% 4–5 stars, ~14% 1–2 stars, ~8% 3 stars).
  * **Unix timestamps:** The `Time` column is stored as Unix epoch seconds.

---

## 3. Columns Used vs. Columns Dropped

### Raw Layer (`raw_reviews` — Bronze)
All **10 original columns** from `Reviews.csv` are loaded as-is to preserve an immutable copy of the source data, plus 1 ingestion metadata column (`ingested_at`).

### Cleaned Layer (`cleaned_reviews` — Silver) & ML Layer
| Original Column | Kept or Dropped | Role & Reasoning |
| :--- | :--- | :--- |
| `Id` | **Kept** | Unique row identifier / Primary Key. |
| `ProductId` | **Kept** | Enables product-level aggregations and top-product exploration in Streamlit. |
| `UserId` | **Kept** | Used with `Time` and `Text` to detect and remove duplicate reviews. |
| `ProfileName` | **Dropped** | Contains missing values, adds no analytical or ML value, and is redundant with `UserId` (also good practice to drop display names as PII). |
| `HelpfulnessNumerator` | **Kept** | Used for data quality checks (`numerator <= denominator`) and optional helpfulness filtering in the dashboard. |
| `HelpfulnessDenominator` | **Kept** | Paired with `HelpfulnessNumerator` to measure review helpfulness. |
| `Score` | **Kept (ETL only)** | Integer rating (1–5). Used to derive `sentiment_label` and shown in dashboard charts. **Excluded from ML features** to prevent target leakage. |
| `Time` | **Transformed** | Converted from Unix epoch integer to `review_timestamp` (`TIMESTAMP`). Original raw integer is dropped from `cleaned_reviews`. |
| `Summary` | **Kept** | Short review headline. Displayed in the dashboard and optionally concatenated with `Text` for richer TF-IDF features. |
| `Text` | **Kept** | Primary review body. Cleaned of HTML tags/extra whitespace for storage; vectorized with TF-IDF inside the ML `Pipeline`. |

### Derived Columns Added in `cleaned_reviews`
* `sentiment_label` (`VARCHAR`): Derived from `Score`:
  * `1–2` → `negative`
  * `3` → `neutral`
  * `4–5` → `positive`
* `review_timestamp` (`TIMESTAMP`): UTC timestamp converted from `Time`.
* `review_length` (`INTEGER`): Character count of cleaned `Text` for exploratory analysis.

---

## 4. Architecture

```text
  Reviews.csv
       │
       ▼
[1. Extract & Load Raw (Bronze)]
  - Read CSV with explicit dtypes
  - Add ingested_at metadata
  - Idempotent Bulk Load: TRUNCATE + COPY inside a single transaction
       │
       ▼
  PostgreSQL: raw_reviews
       │
       ▼
[2. Transform & Load Cleaned (Silver)]
  - Deduplicate on (UserId, Time, Text)
  - Drop ProfileName; validate HelpfulnessNumerator <= HelpfulnessDenominator
  - Strip HTML artifacts (<br />), convert Time -> review_timestamp
  - Derive sentiment_label & review_length
  - Idempotent load into cleaned_reviews + create SQL indexes
       │
       ▼
  PostgreSQL: cleaned_reviews
       │
       ├──────────────────────────────────────┐
       ▼                                      ▼
[3. ML Training Pipeline]             [4. Streamlit Dashboard]
  - Stratified train/test split         - Cached SQL aggregations
  - Pipeline: TfidfVectorizer           - Sentiment & rating charts
    (1-2 ngrams) + Classifier           - Review search/explorer
  - Compare MultinomialNB vs            - Loads saved .joblib model
    LogisticRegression                    for live review prediction
  - Evaluate with Macro-F1 &
    Confusion Matrix
  - Save best Pipeline (.joblib)
```

### Key Engineering Decisions
1. **Idempotent Bulk Load (Truncate & Reload):** Wrapping `TRUNCATE TABLE` and PostgreSQL `COPY` inside a single transaction ensures re-running the pipeline never creates duplicate rows or leaves a half-loaded table on failure.
2. **Bronze / Silver Separation:** `raw_reviews` preserves the exact source data; `cleaned_reviews` holds typed, deduplicated, indexed data for analytics and ML.
3. **No Data Leakage:** Train/test splitting happens *before* `TfidfVectorizer` is fit, enforced by wrapping vectorization and classification in a single `sklearn.pipeline.Pipeline`.
4. **Read-Only Dashboard:** Streamlit queries indexed PostgreSQL tables (using SQL `GROUP BY` aggregations) and loads the pre-trained `.joblib` model—never running ETL or training on page load.

---

## 5. Folder Structure

```text
sentiment-analysis/
│
├── data/
│   └── raw/
│       └── Reviews.csv             # Kaggle dataset (gitignored)
│
├── models/
│   └── sentiment_pipeline.joblib   # Saved best sklearn Pipeline (gitignored)
│
├── sql/
│   └── schema.sql                  # DDL for raw_reviews, cleaned_reviews, and indexes
│
├── src/
│   ├── __init__.py
│   ├── config.py                   # DB connection settings & file paths (reads .env)
│   ├── db.py                       # SQLAlchemy engine & session/connection helpers
│   ├── extract_load_raw.py         # Step 1: CSV -> raw_reviews (transactional truncate + COPY)
│   ├── transform_load_clean.py     # Step 2: raw_reviews -> cleaned_reviews + indexes
│   └── train_model.py              # Step 3: TF-IDF + NB/LogReg training, evaluation & save
│
├── app/
│   └── streamlit_app.py            # Step 4: Interactive analytics & live prediction UI
│
├── .env.example                    # Template for PostgreSQL credentials
├── .gitignore
├── requirements.txt
└── implementation_plan.md
```

---

## 6. Incremental Implementation Phases
1. **Phase 1 — Setup & Database Schema:** Create the project structure, virtual environment, `.env`, and PostgreSQL tables (`raw_reviews`, `cleaned_reviews`).
2. **Phase 2 — Extract & Load Raw (Bronze):** Build `extract_load_raw.py` using transactional `TRUNCATE` + `COPY` and verify row counts in Postgres.
3. **Phase 3 — Transform & Load Cleaned (Silver):** Build `transform_load_clean.py` to deduplicate, clean text, derive `sentiment_label`, and add indexes.
4. **Phase 4 — ML Training & Evaluation:** Build `train_model.py` to compare `MultinomialNB` and `LogisticRegression` (with `class_weight="balanced"`), inspect Macro-F1 / confusion matrices, and save the winning `Pipeline`.
5. **Phase 5 — Streamlit Dashboard:** Build `streamlit_app.py` for dataset overview, sentiment/time-series exploration, and live review sentiment prediction.
