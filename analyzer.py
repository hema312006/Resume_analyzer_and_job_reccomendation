# analyzer.py
# Core ML pipeline for resume analysis
# Handles: PDF extraction, text preprocessing, skill matching,
#           job recommendation, classification, and skill gap analysis

import re
import os
import ast
import time
import pandas as pd
import numpy as np
import requests as http_requests
import pdfplumber
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from skills_db import ALL_SKILLS, SKILLS_BY_CATEGORY
from dotenv import load_dotenv

load_dotenv()


#  PDF TEXT EXTRACTION 

def extract_text_from_pdf(uploaded_file):
    """Extract all text from an uploaded PDF file."""
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
    return text.strip()


#  TEXT PREPROCESSING 

def preprocess_text(text):
    """
    Clean and preprocess text for ML models.
    Steps: lowercase -> remove special chars -> tokenize ->
           remove stopwords -> lemmatize
    """
    # Step 1: Convert to lowercase
    text = text.lower()

    # Step 2: Remove special characters (keep letters, numbers, spaces)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)

    # Step 3: Tokenize - split text into individual words
    tokens = word_tokenize(text)

    # Step 4: Remove stopwords (common words like "the", "is", "at")
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]

    # Step 5: Lemmatize - reduce words to their base form
    # Example: "running" -> "run", "better" -> "good"
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Join tokens back into a single string
    return ' '.join(tokens)


#  SKILL EXTRACTION 

def extract_skills(raw_text):
    """
    Find skills in resume text by matching against our skills database.
    Returns a flat list and a categorized dictionary.
    """
    text_lower = raw_text.lower()
    found_skills = []

    # Check each skill in our database
    for skill in ALL_SKILLS:
        # Use word boundary regex to avoid partial matches
        # e.g., "java" shouldn't match inside "javascript"
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found_skills.append(skill)

    # Remove duplicates
    found_skills = list(set(found_skills))

    # Group found skills by category for nice display
    categorized = {}
    for category, skills_list in SKILLS_BY_CATEGORY.items():
        matched = [s for s in found_skills if s in skills_list]
        if matched:
            categorized[category] = matched

    return found_skills, categorized


#  LOAD DATASET 

def load_jobs(sample_size=500):
    """
    Load job postings from CSV.
    We sample 500 jobs (100 per category) to keep things fast.
    """
    # Get path relative to this file's location
    data_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'all_job_post.csv'
    )
    df = pd.read_csv(data_path)

    # Drop rows with missing descriptions
    df = df.dropna(subset=['job_description', 'category'])

    # Sample evenly from each category so our model sees all types
    samples = []
    for cat in df['category'].unique():
        cat_df = df[df['category'] == cat]
        samples.append(cat_df.sample(n=min(100, len(cat_df)), random_state=42))
    sampled = pd.concat(samples)

    return sampled.reset_index(drop=True)


#  JOB RECOMMENDATION 

def get_job_recommendations(resume_text, jobs_df, top_k=10):
    """
    Recommend jobs using TF-IDF and Cosine Similarity.

    How it works:
    1. TF-IDF converts text into numerical vectors
       (words that appear often in one doc but rarely in others get higher scores)
    2. Cosine similarity measures how similar two vectors are
       (1.0 = identical, 0.0 = completely different)
    """
    # Preprocess the resume and all job descriptions
    processed_resume = preprocess_text(resume_text)
    processed_jobs = jobs_df['job_description'].apply(preprocess_text).tolist()

    # Combine resume + all jobs into one list for TF-IDF
    all_documents = [processed_resume] + processed_jobs

    # Create TF-IDF vectors
    # TF-IDF = Term Frequency * Inverse Document Frequency
    vectorizer = TfidfVectorizer(
        stop_words='english',
        max_features=5000  # use top 5000 most important words
    )
    tfidf_matrix = vectorizer.fit_transform(all_documents)

    # Calculate cosine similarity between resume (index 0) and all jobs
    resume_vector = tfidf_matrix[0:1]  # first row = resume
    job_vectors = tfidf_matrix[1:]     # rest = job descriptions
    similarity_scores = cosine_similarity(resume_vector, job_vectors).flatten()

    # Add scores to dataframe
    jobs_df = jobs_df.copy()
    jobs_df['similarity_score'] = similarity_scores
    jobs_df['similarity_pct'] = (similarity_scores * 100).round(2)

    # Sort by similarity and get top K
    top_jobs = jobs_df.sort_values('similarity_score', ascending=False).head(top_k)

    return top_jobs, vectorizer, tfidf_matrix


#  JOB ROLE CLASSIFICATION 

def classify_resume(resume_text, jobs_df, vectorizer):
    """
    Predict which job category the resume belongs to
    using Logistic Regression.

    Categories: HR, FINANCE, IT, SALES, BUSINESS-DEVELOPMENT
    """
    # Preprocess job descriptions
    processed_jobs = jobs_df['job_description'].apply(preprocess_text).tolist()
    categories = jobs_df['category'].tolist()

    # Transform job descriptions using the same TF-IDF vectorizer
    job_vectors = vectorizer.transform(processed_jobs)

    # Train a Logistic Regression classifier
    # This model learns which words are associated with which job category
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(job_vectors, categories)

    # Predict category for the resume
    processed_resume = preprocess_text(resume_text)
    resume_vector = vectorizer.transform([processed_resume])
    predicted_category = classifier.predict(resume_vector)[0]

    # Get probability for each category
    probabilities = classifier.predict_proba(resume_vector)[0]
    category_names = classifier.classes_
    prob_dict = {name: round(prob * 100, 2) for name, prob in zip(category_names, probabilities)}

    return predicted_category, prob_dict


#  SKILL GAP ANALYSIS 

def get_skill_gap(my_skills, job_skill_set_str):
    """
    Compare your skills with what the job requires.
    Returns matching skills and missing skills.
    """
    # Parse the job's skill set (stored as string list in CSV)
    try:
        job_skills = ast.literal_eval(job_skill_set_str)
        job_skills = [s.strip().lower() for s in job_skills]
    except:
        job_skills = []

    my_skills_lower = [s.lower() for s in my_skills]

    # Find what you have and what you're missing
    matching = [s for s in job_skills if s in my_skills_lower]
    missing = [s for s in job_skills if s not in my_skills_lower]

    return matching, missing


#  CLUSTERING 

def cluster_jobs(tfidf_matrix, labels, n_clusters=5):
    """
    Group similar jobs together using K-Means clustering.
    Uses PCA to reduce dimensions for 2D visualization.
    """
    # K-Means groups data points into clusters based on similarity
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(tfidf_matrix.toarray())

    # PCA reduces high-dimensional TF-IDF vectors to 2D for plotting
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(tfidf_matrix.toarray())

    return coords_2d, cluster_labels


#  EVALUATION 

def evaluate_classifier(jobs_df, vectorizer):
    """
    Evaluate how good our classifier is using train/test split.
    Returns accuracy and confusion matrix.
    """
    processed_jobs = jobs_df['job_description'].apply(preprocess_text).tolist()
    categories = jobs_df['category'].tolist()

    job_vectors = vectorizer.transform(processed_jobs)

    # Split data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        job_vectors, categories, test_size=0.2, random_state=42, stratify=categories
    )

    # Train and predict
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_names = sorted(list(set(categories)))

    return accuracy, conf_matrix, class_names


def precision_at_k(recommended_jobs_df, predicted_category, k):
    """
    Precision@K: Of the top K recommended jobs,
    how many belong to the predicted category?

    Higher is better (max = 1.0)
    """
    top_k = recommended_jobs_df.head(k)
    relevant = top_k[top_k['category'] == predicted_category]
    return len(relevant) / k


#  JOB SEARCH CHATBOT (Groq API — LLaMA 3.3 70B) 

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.3-70b-versatile"


def chat_job_search(messages):
    """
    Send chat messages to LLaMA 3.3 70B via Groq.
    Groq provides ultra-fast inference (~0.5s response time).
    """
    headers = {
        "Authorization": f"Bearer {GROQ_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.7
    }

    try:
        resp = http_requests.post(GROQ_URL, headers=headers, json=payload, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            if "choices" in data and data["choices"]:
                return data["choices"][0]["message"]["content"]
        return f"API error ({resp.status_code}). Please try again."
    except Exception as e:
        return f"Connection error. Please try again."
    

# shows live jobs
def get_live_jobs(role):
    APP_ID = "YOUR_APP_ID"
    APP_KEY = "YOUR_APP_KEY"

    url = f"https://api.adzuna.com/v1/api/jobs/in/search/1"

    params = {
        "app_id": os.getenv("ADZUNA_APP_ID"),
        "app_key": os.getenv("ADZUNA_APP_KEY"),
        "results_per_page": 5,
        "what": role,
        "where": "India"
    }

    response = http_requests.get(url, params=params)
    data = response.json()

    jobs = []
    for job in data.get("results", []):
        jobs.append({
            "title": job.get("title"),
            "company": job.get("company", {}).get("display_name"),
            "location": job.get("location", {}).get("display_name"),
            "url": job.get("redirect_url")
        })

    return jobs
