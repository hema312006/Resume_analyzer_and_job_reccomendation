# Smart Resume Analyzer and Job Recommendation System

A machine learning system that analyzes resumes, extracts skills, and recommends best-fit jobs using NLP and similarity matching.

## Features

- **PDF Resume Parsing** — Extracts text from uploaded PDF resumes
- **Skill Extraction** — Identifies 80+ technical and soft skills using NLP
- **Job Matching** — Recommends top jobs using TF-IDF + Cosine Similarity
- **Role Classification** — Predicts job category using Logistic Regression
- **Skill Gap Analysis** — Shows missing skills for your top job match
- **K-Means Clustering** — Visualizes resume position among job clusters
- **Evaluation Metrics** — Accuracy, Precision@K, Confusion Matrix

## Tech Stack

- Python, Streamlit, scikit-learn, pandas, NLTK, Plotly, pdfplumber

## How to Run

```bash
# 1. Setup (one time)
chmod +x setup.sh
./setup.sh

# 2. Activate environment
source venv/bin/activate

# 3. Run the app
streamlit run app.py
```

Then open http://localhost:8501 and upload a PDF resume.

## ML Pipeline

1. **Text Extraction** — pdfplumber reads PDF content
2. **Preprocessing** — Tokenization, stopword removal, lemmatization (NLTK)
3. **TF-IDF Vectorization** — Converts text to numerical feature vectors
4. **Cosine Similarity** — Measures similarity between resume and job descriptions
5. **Logistic Regression** — Classifies resume into job categories
6. **K-Means Clustering** — Groups similar jobs, visualized with PCA

## Dataset

- 23,425 real job postings across 5 categories
- Categories: HR, Finance, IT, Sales, Business Development
- Source: Kaggle Job Postings Dataset

## Evaluation

- **Accuracy**: Logistic Regression classifier on 80/20 train/test split
- **Precision@K**: Relevance of top K job recommendations
- **Confusion Matrix**: Classification error analysis
