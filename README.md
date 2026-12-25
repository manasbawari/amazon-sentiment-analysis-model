# Customer Review Sentiment Analysis

## About the Project
An end-to-end **Data Engineering & Machine Learning** project that ingests, cleans, stores, and classifies customer product reviews—built with a focus on practical engineering fundamentals while avoiding unnecessary infrastructure overhead (no Airflow, Docker, or cloud orchestration).

### Tech Stack
* **Data Processing:** Python, Pandas, NumPy
* **Database & ORM:** PostgreSQL 18, SQLAlchemy, `psycopg2-binary`
* **Machine Learning:** Scikit-learn (`TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`, `Pipeline`), `joblib`
* **Visualization & UI:** Matplotlib, Seaborn, Streamlit

---

## Results

### Data Pipeline Outcomes
* **Raw Ingestion (Bronze):** **568,454** reviews bulk-loaded into `raw_reviews`.
* **Data Cleaning (Silver):** **393,890** unique, validated reviews loaded into `cleaned_reviews` after removing **2** rows failing quality checks and **174,562** cross-product duplicate reviews.

### Model Evaluation (Held-Out 20% Test Set)
Because ~78% of reviews are positive, **Macro F1** is used as the primary selection metric instead of raw Accuracy so minority classes (`negative` and `neutral`) are weighted equally.

| Model | Accuracy | Macro F1 | Train Time (s) |
| :--- | :---: | :---: | :---: |
| **`LogisticRegression_Balanced`** *(Selected)* | 0.8550 | **0.7133** | 80.29 |
| `LogisticRegression` | **0.8957** | 0.7071 | 91.73 |
| `MultinomialNB` | 0.8669 | 0.6275 | 108.27 |

* **Key Takeaway:** Standard `LogisticRegression` achieves the highest overall accuracy (89.57%) by favoring the majority `positive` class, whereas `LogisticRegression_Balanced` (`class_weight="balanced"`) achieves the highest **Macro F1 (0.7133)** by substantially improving detection of `neutral` and `negative` reviews.

---

## Dataset & Characteristics
* **Dataset:** [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (Stanford SNAP / Kaggle)
* **File:** `data/raw/Reviews.csv` (~300 MB, 568,454 rows, 10 columns)
* **Observed Characteristics:**
  * **Cross-Product Duplicates:** Users frequently posted identical review text at the exact same timestamp across multiple `ProductId` variants (e.g., different flavors or pack sizes), accounting for **174,562** duplicate rows.
  * **Severe Class Imbalance:** ~77.95% `positive` (4–5 stars), ~14.50% `negative` (1–2 stars), and ~7.56% `neutral` (3 stars).
  * **HTML & Formatting Noise:** Review text contains `<br />` tags and HTML entities.
  * **Data Quality Anomalies:** 2 rows had `HelpfulnessNumerator > HelpfulnessDenominator`.
  * **Review Length Patterns:** `neutral` reviews have the longest median character length (customers explaining both pros and cons), followed by `negative` reviews, while `positive` reviews tend to be shortest.

---

## Database (`sentiment_db` in PostgreSQL)
The database follows a **Bronze / Silver** layered design:

### 1. `raw_reviews` (Bronze Layer)
Preserves an immutable copy of all 10 original CSV columns plus an ingestion timestamp:
* `id` (`PRIMARY KEY`), `product_id`, `user_id`, `profile_name`, `helpfulness_numerator`, `helpfulness_denominator`, `score`, `review_time_epoch`, `summary`, `text`, `ingested_at`.

### 2. `cleaned_reviews` (Silver Layer)
Stores validated, deduplicated, typed, and enriched data for analytics and ML:
* **Kept & Transformed:** `id`, `product_id`, `user_id`, `helpfulness_numerator`, `helpfulness_denominator`, `score` (`CHECK (score BETWEEN 1 AND 5)`), `review_timestamp` (UTC `TIMESTAMP` from `review_time_epoch`), `summary`, `text` (HTML-cleaned).
* **Derived Columns:** `sentiment_label` (`negative` for 1–2, `neutral` for 3, `positive` for 4–5), `review_length`, `cleaned_at`.
* **Dropped Columns:** `profile_name` (redundant with `user_id`, contains nulls, PII hygiene) and raw `review_time_epoch` (replaced by `review_timestamp`).
* **Constraints & Indexes:** Enforces `helpfulness_numerator >= 0 AND helpfulness_denominator >= helpfulness_numerator`, plus B-tree indexes on `sentiment_label`, `score`, `review_timestamp`, and `product_id` for fast dashboard queries.

---

## Methods & Engineering Decisions

1. **Idempotent Bulk Loading (Transactional `TRUNCATE` + `COPY`):**
   * CSV chunks (50,000 rows) are streamed into PostgreSQL using `COPY ... FROM STDIN WITH (FORMAT CSV)` wrapped in a single transaction with `TRUNCATE TABLE`. Re-running the pipeline never creates duplicate rows or leaves partial loads on failure.
2. **Analytics Cleaning vs. ML Preprocessing:**
   * HTML artifacts (`<br />`, entities) and extra whitespace are cleaned in ETL so stored reviews are readable. Negation words (e.g., `"not"`, `"never"`) are preserved for ML rather than stripped by aggressive stop-word lists.
3. **Preventing Data & Target Leakage:**
   * `score` is strictly excluded from ML input features (`X` uses only `summary + text`).
   * Stratified 80/20 `train_test_split` is executed *before* fitting `TfidfVectorizer`.
   * Vectorization (`ngram_range=(1, 2)`, `max_features=50_000`, `min_df=3`, `sublinear_tf=True`) and classification are bundled in a `sklearn.pipeline.Pipeline` saved via `joblib`.
4. **Read-Only Dashboard Layer:**
   * Streamlit queries pre-aggregated SQL (`GROUP BY`) from indexed PostgreSQL tables and loads the pre-trained `.joblib` model using `@st.cache_resource`.

---

## Project Structure

```text
sentiment-analysis/
├── app/
│   └── streamlit_app.py                      # Interactive analytics & live prediction UI
├── data/
│   └── raw/Reviews.csv                       # Kaggle dataset (gitignored)
├── models/
│   ├── metrics.json                          # Held-out test evaluation summary
│   └── sentiment_pipeline.joblib             # Saved best sklearn Pipeline (gitignored)
├── notebooks/
│   ├── 01_setup_and_schema.ipynb             # Phase 1: .env & PostgreSQL schema
│   ├── 02_extract_load_raw.ipynb             # Phase 2: CSV -> raw_reviews (Bronze)
│   ├── 03_transform_eda.ipynb                # Phase 3: Clean -> cleaned_reviews (Silver) + EDA
│   └── 04_ml_training_and_evaluation.ipynb   # Phase 4: TF-IDF + NB/LogReg training & plots
├── .env                                      # Local PostgreSQL credentials (gitignored)
├── .gitignore
├── implementation_plan.md
├── README.md
└── requirements.txt
```

## How to Run
1. **Configure `.env`:** Set your PostgreSQL `DB_PASSWORD` for `sentiment_db`.
2. **Install dependencies:**
   ```powershell
   & "C:\Users\User1\AppData\Local\Python\bin\python.exe" -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Run Notebooks 01 → 04** in order using the `.venv` kernel.
4. **Launch the Streamlit Dashboard:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run app\streamlit_app.py
   ```
