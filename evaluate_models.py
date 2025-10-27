# evaluate_models.py
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import evaluate
from nltk.translate.bleu_score import corpus_bleu

# -----------------------------
# STEP 1: Load Dataset
# -----------------------------
# Make sure you export your ticket predictions to a CSV file before running this
# (like the one you showed me earlier)
df = pd.read_csv("ticket_predictions.csv")

# Check what columns are available
print("Columns:", df.columns.tolist())

# -----------------------------
# STEP 2: Department Accuracy
# -----------------------------
if 'department' in df.columns and 'predicted_department' in df.columns:
    dept_true = df['department']
    dept_pred = df['predicted_department']

    dept_acc = accuracy_score(dept_true, dept_pred)
    print("\n📂 Department Classification Accuracy:", round(dept_acc * 100, 2), "%")
    print(classification_report(dept_true, dept_pred))
else:
    print("\n⚠️ Department columns missing in dataset!")

# -----------------------------
# STEP 3: Sentiment Accuracy
# -----------------------------
if 'sentiment_label' in df.columns:
    # If you have actual sentiment labels, compare
    if 'true_sentiment' in df.columns:
        sent_true = df['true_sentiment']
        sent_pred = df['sentiment_label']
        sent_acc = accuracy_score(sent_true, sent_pred)
        print("\n💬 Sentiment Analysis Accuracy:", round(sent_acc * 100, 2), "%")
        print(classification_report(sent_true, sent_pred))
    else:
        print("\n⚠️ No true sentiment labels found — only predictions available.")
else:
    print("\n⚠️ Sentiment column missing in dataset!")

# -----------------------------
# STEP 4: Summarization Quality (ROUGE)
# -----------------------------
if 'ai_summary_per_msg' in df.columns:
    try:
        rouge = evaluate.load("rouge")


        # You need a reference summary column to compare
        if 'true_summary' in df.columns:
            results = rouge.compute(
                predictions=df['ai_summary_per_msg'].astype(str).tolist(),
                references=df['true_summary'].astype(str).tolist()
            )
            print("\n📝 Summarization Quality Metrics:")
            for k, v in results.items():
                print(f"{k}: {v.mid.fmeasure:.3f}")
        else:
            print("\n⚠️ No 'true_summary' found, skipping ROUGE evaluation.")
    except Exception as e:
        print("❌ ROUGE metric evaluation failed:", e)
else:
    print("\n⚠️ No summary column found in dataset!")

# -----------------------------
# STEP 5: Auto Reply Quality (BLEU)
# -----------------------------
if 'ai_reply' in df.columns:
    if 'true_reply' in df.columns:
        references = [[r.split()] for r in df['true_reply'].fillna("").tolist()]
        candidates = [r.split() for r in df['ai_reply'].fillna("").tolist()]

        bleu = corpus_bleu(references, candidates)
        print("\n🤖 Auto Reply BLEU Score:", round(bleu, 3))
    else:
        print("\n⚠️ No 'true_reply' found, skipping BLEU evaluation.")
else:
    print("\n⚠️ No 'ai_reply' column found in dataset!")

# -----------------------------
# STEP 6: Summary Report
# -----------------------------
print(y_train.value_counts())
print(y_test.value_counts())

print("\n✅ Evaluation completed successfully.")
print("You can add 'true_' columns (e.g. true_summary, true_reply, true_sentiment) for deeper evaluation.")
