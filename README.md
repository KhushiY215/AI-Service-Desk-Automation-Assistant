
---

# 🤖 AI Service Desk Automation Assistant

An AI-powered workflow automation dashboard built using **Streamlit** and **pre-trained Hugging Face transformer models**.  
The application analyzes operational messages (such as IT tickets or support requests) using **inference-only NLP pipelines**, without relying on OpenAI or any paid APIs.

---

## 🚀 Features

- Upload CSV files containing workflow or support messages
- Zero-shot department classification (no training required)
- Sentiment analysis (Positive / Negative)
- Automatic text summarization
- AI-generated professional replies for negative messages
- Interactive dashboards and visual analytics
- Download enriched dataset as CSV
- Fully local execution (CPU-only)

---

## 🧠 Models Used

This project uses the following **pre-trained transformer models**:

| Task | Model |
|----|----|
| Zero-shot Classification | `facebook/bart-large-mnli` |
| Sentiment Analysis | `distilbert-base-uncased-finetuned-sst-2-english` |
| Text Summarization | `facebook/bart-large-cnn` |
| Reply Generation | `google/flan-t5-base` |

> No models are trained or fine-tuned in this project.

---

## 🏗 Architecture Overview

CSV Input │ ▼ Message Sampling │ ▼ Multi-Stage NLP Pipeline ├─ Zero-shot Classification ├─ Sentiment Analysis ├─ Summarization └─ Reply Generation │ ▼ Data Enrichment │ ▼ Dashboards & CSV Export

---

## 📁 Project Structure

. ├── app.py                  # Streamlit application ├── workflow_data.csv       # Optional default dataset ├── prepare_data.py         # Optional data generation script ├── requirements.txt        # Python dependencies └── README.md               # Project documentation

---

## 📊 Input Data Format

The uploaded CSV must contain a column named **`message`**:

```csv
message
"My laptop is not connecting to the VPN"
"Salary credited incorrectly this month"

Additional columns (if present) are preserved.
```

---

## 🧪 Output Columns

The processed dataset includes:
```

predicted_department

predicted_department_score

sentiment_label

sentiment_score

ai_summary_per_msg

ai_reply

```

---

⚙️ Installation

1. Clone the repository

```
git clone <repository-url>
cd ai-workflow-automation
```
2. Create a virtual environment (recommended)
```
python -m venv venv
source venv/bin/activate      # macOS / Linux
venv\Scripts\activate         # Windows
```
3. Install dependencies
```
pip install -r requirements.txt
```
> First run will download large transformer models (1–2 GB).




---

## ▶️ Running the Application
```

streamlit run app.py
```

Open your browser at:

http://localhost:8501


---

## 🧩 How It Works

1. User uploads a CSV file or loads a default dataset


2. Messages are randomly sampled for processing


3. Each message passes through multiple NLP models


4. Negative messages receive AI-generated replies


5. Results are visualized and made downloadable




---

## 🎯 Design Constraints

No OpenAI or paid APIs

Fully local inference

CPU-only execution

Modular and replaceable NLP components

Focus on system integration rather than model training



---

 
