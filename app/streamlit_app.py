"""Phase 5: Self-contained Streamlit Dashboard (run after completing Phases 1-4 in the notebook)."""

import json
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "sentiment_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def get_engine():
    url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", ""),
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("DB_NAME", "sentiment_db"),
    )
    return create_engine(url, pool_pre_ping=True)


st.set_page_config(
    page_title="Customer Review Sentiment Analysis",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=300)
def load_kpis() -> dict:
    engine = get_engine()
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT
                        COUNT(*) AS total_reviews,
                        COUNT(DISTINCT product_id) AS unique_products,
                        COUNT(DISTINCT user_id) AS unique_users,
                        ROUND(AVG(score)::numeric, 2) AS avg_score
                    FROM cleaned_reviews;
                    """
                )
            ).mappings().one()
            return dict(row)
    finally:
        engine.dispose()


@st.cache_data(ttl=300)
def load_distributions() -> tuple[pd.DataFrame, pd.DataFrame]:
    engine = get_engine()
    try:
        sentiment_df = pd.read_sql_query(
            """
            SELECT sentiment_label, COUNT(*) AS review_count
            FROM cleaned_reviews
            GROUP BY sentiment_label
            ORDER BY review_count DESC;
            """,
            engine,
        )
        score_df = pd.read_sql_query(
            """
            SELECT score, COUNT(*) AS review_count
            FROM cleaned_reviews
            GROUP BY score
            ORDER BY score;
            """,
            engine,
        )
        return sentiment_df, score_df
    finally:
        engine.dispose()


@st.cache_data(ttl=300)
def load_monthly_trends() -> pd.DataFrame:
    engine = get_engine()
    try:
        return pd.read_sql_query(
            """
            SELECT
                DATE_TRUNC('month', review_timestamp)::date AS month,
                COUNT(*) AS review_count
            FROM cleaned_reviews
            GROUP BY 1
            ORDER BY 1;
            """,
            engine,
        )
    finally:
        engine.dispose()


@st.cache_data(ttl=60)
def search_reviews(sentiment: str, score_filter: str, keyword: str, limit: int) -> pd.DataFrame:
    clauses = []
    params: dict = {"limit": limit}

    if sentiment != "All":
        clauses.append("sentiment_label = :sentiment")
        params["sentiment"] = sentiment

    if score_filter != "All":
        clauses.append("score = :score")
        params["score"] = int(score_filter)

    if keyword.strip():
        clauses.append("(text ILIKE :kw OR summary ILIKE :kw)")
        params["kw"] = f"%{keyword.strip()}%"

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT
            id,
            product_id,
            score,
            sentiment_label,
            review_timestamp::date AS review_date,
            helpfulness_numerator AS helpful_yes,
            helpfulness_denominator AS helpful_total,
            summary,
            text
        FROM cleaned_reviews
        {where_sql}
        ORDER BY review_timestamp DESC
        LIMIT :limit;
    """

    engine = get_engine()
    try:
        return pd.read_sql_query(text(sql), engine, params=params)
    finally:
        engine.dispose()


def main() -> None:
    st.title("📊 Customer Review Sentiment Analysis")
    st.caption("Amazon Fine Food Reviews • PostgreSQL (Bronze/Silver) + TF-IDF & Scikit-learn")

    tab_overview, tab_explore, tab_predict, tab_models = st.tabs(
        ["Overview & Trends", "Review Explorer", "Live Sentiment Predictor", "Model Comparison"]
    )

    with tab_overview:
        kpis = load_kpis()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cleaned Reviews", f"{kpis['total_reviews']:,}")
        c2.metric("Unique Products", f"{kpis['unique_products']:,}")
        c3.metric("Unique Users", f"{kpis['unique_users']:,}")
        c4.metric("Average Rating", f"{kpis['avg_score']} / 5.0")

        sentiment_df, score_df = load_distributions()
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Sentiment Distribution")
            st.bar_chart(sentiment_df.set_index("sentiment_label")["review_count"])
        with col_right:
            st.subheader("Star Rating Distribution")
            st.bar_chart(score_df.set_index("score")["review_count"])

        st.subheader("Monthly Review Volume Over Time")
        trends_df = load_monthly_trends()
        st.line_chart(trends_df.set_index("month")["review_count"])

    with tab_explore:
        st.subheader("Explore Cleaned Reviews in PostgreSQL")
        f1, f2, f3, f4 = st.columns([1, 1, 2, 1])
        sentiment_opt = f1.selectbox("Sentiment", ["All", "positive", "neutral", "negative"])
        score_opt = f2.selectbox("Star Rating", ["All", "5", "4", "3", "2", "1"])
        keyword_opt = f3.text_input("Keyword search (Summary or Text)", placeholder="e.g. delicious, stale, coffee")
        limit_opt = f4.selectbox("Max rows", [25, 50, 100, 250], index=1)

        results_df = search_reviews(sentiment_opt, score_opt, keyword_opt, limit_opt)
        st.write(f"Showing **{len(results_df)}** matching reviews (sorted by most recent):")
        st.dataframe(results_df, use_container_width=True, hide_index=True)

    with tab_predict:
        st.subheader("Predict Sentiment for a New Review")
        pipeline = load_model()

        if pipeline is None:
            st.error("Trained model not found. Run Phase 4 in the notebook first.")
        else:
            st.write("Try an example or type your own review:")
            ex1, ex2, ex3 = st.columns(3)
            if ex1.button("Positive Example"):
                st.session_state["pred_summary"] = "Best coffee I have ever bought"
                st.session_state["pred_text"] = "Rich aroma, smooth taste, and arrived fresh. Will definitely buy again!"
            if ex2.button("Neutral Example"):
                st.session_state["pred_summary"] = "It is okay, nothing special"
                st.session_state["pred_text"] = "The flavor is decent for the price, though the packaging was a bit crushed."
            if ex3.button("Negative Example"):
                st.session_state["pred_summary"] = "Stale and not worth it"
                st.session_state["pred_text"] = "Tasted completely stale out of the box. Never buying this brand again."

            summary_input = st.text_input("Review Summary (optional)", key="pred_summary", placeholder="Short headline...")
            text_input = st.text_area("Review Text", key="pred_text", height=140, placeholder="Write a customer review here...")

            if st.button("Predict Sentiment", type="primary"):
                combined = f"{summary_input} {text_input}".strip()
                if not combined:
                    st.warning("Please enter review text before predicting.")
                else:
                    pred_label = pipeline.predict([combined])[0]
                    probs = pipeline.predict_proba([combined])[0]
                    emoji_map = {"positive": "🟢", "neutral": "🟡", "negative": "🔴"}
                    st.markdown(f"### Prediction: {emoji_map.get(pred_label, '')} **{pred_label.upper()}**")

                    prob_df = pd.DataFrame({"Sentiment": pipeline.classes_, "Confidence": probs}).sort_values(
                        "Confidence", ascending=False
                    )
                    st.bar_chart(prob_df.set_index("Sentiment")["Confidence"])

    with tab_models:
        st.subheader("Model Evaluation Summary (Held-Out 20% Test Set)")
        if not METRICS_PATH.exists():
            st.info("Run Phase 4 in the notebook to generate model evaluation metrics.")
        else:
            metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            st.success(
                f"Selected Best Model: **{metrics_data['best_model']}** "
                f"(Macro F1 = **{metrics_data['best_macro_f1']}**)"
            )
            rows = [
                {
                    "Model": name,
                    "Accuracy": vals["accuracy"],
                    "Macro F1": vals["macro_f1"],
                    "Train Time (s)": vals["train_seconds"],
                }
                for name, vals in metrics_data["models"].items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("Note: Macro F1 is prioritized over raw Accuracy because ~78% of reviews are positive.")


if __name__ == "__main__":
    main()
