# app.py — Free Version (No OpenAI)
import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import datetime
import plotly.express as px
from transformers import pipeline
import time

st.set_page_config(layout="wide", page_title="AI Workflow Automation Assistant - Free Version")

# ===================== Configuration =====================
DEFAULT_LABELS = ["Finance", "HR", "IT", "Operations", "Customer Support", "Network", "Security", "Admin"]

# ----------------- Helper Functions -----------------
@st.cache_data(show_spinner=False)
def load_default_data(path="workflow_data.csv"):
    try:
        df = pd.read_csv(path, dtype=str)
        return df
    except FileNotFoundError:
        return None

@st.cache_resource(show_spinner=False)
def load_pipelines():
    st.info("Loading Hugging Face pipelines... (downloads first time)")
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    sentiment = pipeline("sentiment-analysis")
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    reply_generator = pipeline("text2text-generation", model="google/flan-t5-base")
    return classifier, sentiment, summarizer, reply_generator

# ===================== UI =====================
st.title("🤖 AI Workflow Automation Assistant (Free Version - No OpenAI)")

left, right = st.columns([1,2])
with left:
    st.header("Data")
    uploaded = st.file_uploader("Upload workflow CSV (must contain 'message' column)", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded, dtype=str)
    else:
        df = load_default_data("workflow_data.csv")
        if df is None:
            st.info("No default dataset found. Upload a CSV or run prepare_data.py to generate 'workflow_data.csv'.")
            st.stop()

    st.write("Rows:", len(df))

    # label selection
    st.subheader("Zero-shot labels")
    labels = st.text_input("Comma-separated labels for classification", value=",".join(DEFAULT_LABELS))
    labels = [l.strip() for l in labels.split(",") if l.strip()]

    # sample size
    sample_n = st.number_input("Number of rows to analyze (for demo)", min_value=1, max_value=len(df), value=min(200, len(df)), step=1)

    if st.button("Run analysis on sample"):
        sample_df = df.sample(n=sample_n, random_state=42).reset_index(drop=True)

        # load models
        classifier, sentiment, summarizer, reply_generator = load_pipelines()
        st.success("Models loaded successfully!")

        # prepare columns
        sample_df["predicted_department"] = ""
        sample_df["predicted_department_score"] = 0.0
        sample_df["sentiment_label"] = ""
        sample_df["sentiment_score"] = 0.0
        sample_df["ai_summary_per_msg"] = ""
        sample_df["ai_reply"] = ""

        progress_bar = st.progress(0)
        total = len(sample_df)

        # run processing
        for i, row in sample_df.iterrows():
            text = str(row.get("message", ""))
            if not text.strip():
                continue

            # Zero-shot classification
            try:
                res = classifier(text, labels, multi_label=False)
                sample_df.at[i, "predicted_department"] = res['labels'][0]
                sample_df.at[i, "predicted_department_score"] = float(res['scores'][0])
            except Exception as e:
                sample_df.at[i, "predicted_department"] = f"(error: {e})"

            # Sentiment
            try:
                sres = sentiment(text)[0]
                sample_df.at[i, "sentiment_label"] = sres.get("label", "")
                sample_df.at[i, "sentiment_score"] = float(sres.get("score", 0.0))
            except Exception as e:
                sample_df.at[i, "sentiment_label"] = f"(error: {e})"

            # Generate short summary
            try:
                summ = summarizer(text, max_length=50, min_length=15, do_sample=False)[0]['summary_text']
                sample_df.at[i, "ai_summary_per_msg"] = summ
            except Exception:
                sample_df.at[i, "ai_summary_per_msg"] = "(summary skipped - text too short)"

            progress_bar.progress((i+1)/total)

        st.success("Classification, sentiment, and summarization complete!")

        # Generate simple reply for top negative messages
        st.subheader("✉️ Auto-Generated Replies (Free Model)")
        negative_subset = sample_df[sample_df['sentiment_label'].str.upper().str.contains("NEG")].head(10)
        for idx, r in negative_subset.iterrows():
            msg = r['message']
            dept = r['predicted_department']
            sent = r['sentiment_label']
            try:
                prompt = f"Write a short professional reply to a {dept} support ticket with {sent} sentiment: {msg}"
                reply = reply_generator(prompt, max_length=100)[0]['generated_text']
                sample_df.at[idx, "ai_reply"] = reply
            except Exception as e:
                reply = f"(reply error: {e})"
                sample_df.at[idx, "ai_reply"] = reply
            st.markdown(f"**Ticket:** {msg[:150]}...")
            st.markdown(f"**Reply:** {reply}")
            st.write("---")

        # Summarize overall dataset
        st.subheader("📄 Executive Summary (Generated Locally)")
        counts_dept = sample_df['predicted_department'].value_counts().to_dict()
        counts_sent = sample_df['sentiment_label'].value_counts().to_dict()
        summary_text = (
            f"The dataset contains {len(sample_df)} workflow messages. "
            f"Department distribution: {counts_dept}. "
            f"Sentiment distribution: {counts_sent}. "
            "Most negative messages should be prioritized for faster support resolution."
        )
        st.write(summary_text)

        # Visualizations
        st.header("📊 Dashboard Visuals")
        col1, col2 = st.columns(2)
        with col1:
            fig1 = px.histogram(sample_df, x="predicted_department", title="Predicted Department Distribution")
            st.plotly_chart(fig1, use_container_width=True)
        with col2:
            fig2 = px.pie(sample_df, names="sentiment_label", title="Sentiment Distribution")
            st.plotly_chart(fig2, use_container_width=True)

        # Download results
        csv = sample_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download analyzed sample CSV", data=csv, file_name="workflow_analyzed_sample_free.csv", mime='text/csv')
        st.success("Done!")

# Right panel
with right:
    st.header("How to Use (Free Version)")
    st.markdown("""
    1. Upload a CSV with a **message** column (e.g., IT Support tickets).
    2. Choose departments for zero-shot classification.
    3. Click **Run analysis** to process tickets.
    4. View sentiment, auto summaries, and AI-generated replies.
    5. Download results or visualize trends.

    **Notes**
    - Uses free Hugging Face models:
        - `facebook/bart-large-mnli` (classification)
        - `distilbert-base-uncased-finetuned-sst-2-english` (sentiment)
        - `facebook/bart-large-cnn` (summarization)
        - `google/flan-t5-base` (reply generation)
    - Runs locally, no API key or payment required.
    """)
