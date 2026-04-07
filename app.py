# app.py
# Smart Resume Analyzer - Streamlit UI
# Senior UI/UX design — clean, high-contrast, polished

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from analyzer import (
    extract_text_from_pdf,
    extract_skills,
    load_jobs,
    get_job_recommendations,
    classify_resume,
    get_skill_gap,
    cluster_jobs,
    evaluate_classifier,
    precision_at_k,
    chat_job_search,
    get_live_jobs
)


# PAGE CONFIG 

st.set_page_config(
    page_title="Resume Analyzer",
    page_icon="",
    layout="centered"
)


# CUSTOM CSS

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* ── Reset & Global ─────────────────────────── */
    #MainMenu, footer, header {visibility: hidden;}

    .stApp {
        background: #f8f9fb;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    h1, h2, h3, h4 {
        font-family: 'Inter', sans-serif !important;
        color: #0f172a !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em;
    }

    /* ── Hero Header ────────────────────────────── */
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
        border-radius: 16px;
        padding: 48px 32px;
        text-align: center;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute;
        top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: radial-gradient(circle at 30% 70%, rgba(99,102,241,0.15) 0%, transparent 50%),
                    radial-gradient(circle at 70% 30%, rgba(59,130,246,0.1) 0%, transparent 50%);
        pointer-events: none;
    }
    .hero h1 {
        color: #ffffff !important;
        font-size: 2.1rem;
        font-weight: 800 !important;
        margin-bottom: 10px;
        position: relative;
    }
    .hero p {
        color: #94a3b8;
        font-size: 1.05rem;
        position: relative;
        margin: 0;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(99,102,241,0.2);
        color: #a5b4fc;
        font-size: 11px;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 20px;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 16px;
        border: 1px solid rgba(99,102,241,0.3);
        position: relative;
    }

    /* ── Upload Area ────────────────────────────── */
    .upload-box {
        background: #ffffff;
        border: 2px dashed #cbd5e1;
        border-radius: 12px;
        padding: 32px;
        text-align: center;
        margin-bottom: 24px;
        transition: border-color 0.2s;
    }
    .upload-box:hover {
        border-color: #6366f1;
    }

    /* ── Section Cards ──────────────────────────── */
    .card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 28px;
        margin-bottom: 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }

    /* ── Metric Cards ───────────────────────────── */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 24px 16px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .metric-card-dark {
        background: #0f172a;
        border: none;
        border-radius: 12px;
        padding: 24px 16px;
        text-align: center;
    }
    .metric-card-accent {
        background: linear-gradient(135deg, #6366f1, #4f46e5);
        border: none;
        border-radius: 12px;
        padding: 24px 16px;
        text-align: center;
        box-shadow: 0 4px 14px rgba(99,102,241,0.3);
    }
    .metric-value {
        font-family: 'Inter', sans-serif;
        font-size: 30px;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
    }
    .metric-value-light {
        font-family: 'Inter', sans-serif;
        font-size: 30px;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 13px;
        font-weight: 500;
        color: #64748b;
        margin-top: 6px;
    }
    .metric-label-light {
        font-size: 13px;
        font-weight: 500;
        color: #94a3b8;
        margin-top: 6px;
    }

    /* ── Skill Pills ────────────────────────────── */
    .skill-pill {
        display: inline-block;
        padding: 6px 16px;
        margin: 4px;
        border-radius: 8px;
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .skill-found {
        background: #ecfdf5;
        color: #065f46;
        border: 1.5px solid #6ee7b7;
    }
    .skill-missing {
        background: #fef2f2;
        color: #991b1b;
        border: 1.5px solid #fca5a5;
    }
    .skill-neutral {
        background: #eef2ff;
        color: #3730a3;
        border: 1.5px solid #a5b4fc;
    }

    /* ── Category Labels ────────────────────────── */
    .category-label {
        font-size: 11px;
        font-weight: 700;
        color: #6366f1;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 10px;
        margin-top: 20px;
    }

    /* ── Section Title ──────────────────────────── */
    .section-title {
        font-size: 20px;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 4px;
    }
    .section-subtitle {
        font-size: 14px;
        color: #64748b;
        margin-bottom: 20px;
    }

    /* ── Divider ────────────────────────────────── */
    .divider {
        border: none;
        border-top: 1px solid #e2e8f0;
        margin: 28px 0;
    }

    /* ── Job Cards ──────────────────────────────── */
    .job-card {
        background: #ffffff;
        padding: 18px 22px;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        margin-bottom: 10px;
        transition: border-color 0.2s, box-shadow 0.2s;
    }
    .job-card:hover {
        border-color: #c7d2fe;
        box-shadow: 0 2px 8px rgba(99,102,241,0.08);
    }
    .job-card-best {
        background: #fefce8;
        border: 2px solid #facc15;
        box-shadow: 0 2px 12px rgba(250,204,21,0.15);
    }
    .job-title-text {
        font-weight: 700;
        color: #0f172a;
        font-size: 15px;
    }
    .job-category-badge {
        display: inline-block;
        font-size: 11px;
        font-weight: 600;
        color: #6366f1;
        background: #eef2ff;
        padding: 2px 10px;
        border-radius: 6px;
        margin-top: 4px;
    }
    .job-score-text {
        font-size: 18px;
        font-weight: 800;
        color: #4f46e5;
    }
    .best-badge {
        display: inline-block;
        background: #facc15;
        color: #713f12;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        margin-left: 8px;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }

    /* ── Landing Feature Cards ──────────────────── */
    .feature-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 28px 20px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        height: 100%;
    }
    .feature-icon-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 40px;
        height: 40px;
        background: linear-gradient(135deg, #6366f1, #4f46e5);
        color: #ffffff;
        font-size: 14px;
        font-weight: 800;
        border-radius: 10px;
        margin-bottom: 14px;
        letter-spacing: 0.02em;
    }
    .feature-title {
        font-size: 15px;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 6px;
    }
    .feature-desc {
        font-size: 13px;
        color: #64748b;
        line-height: 1.5;
    }

    /* ── Steps ──────────────────────────────────── */
    .step-row {
        display: flex;
        align-items: flex-start;
        margin-bottom: 16px;
    }
    .step-num {
        background: #6366f1;
        color: #ffffff;
        min-width: 28px;
        height: 28px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 13px;
        font-weight: 700;
        margin-right: 14px;
        flex-shrink: 0;
    }
    .step-text {
        font-size: 14px;
        color: #334155;
        line-height: 1.6;
        padding-top: 3px;
    }

    /* ── Tabs ───────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: #f1f5f9;
        border-radius: 10px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        font-size: 14px;
        color: #64748b;
        border: none;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #0f172a;
        background: rgba(255,255,255,0.5);
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff !important;
        color: #0f172a !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08) !important;
        border: none !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }
    .stTabs [data-baseweb="tab-border"] {
        display: none;
    }

    /* ── Predicted Category Badge ───────────────── */
    .predicted-badge {
        display: inline-block;
        background: linear-gradient(135deg, #6366f1, #4f46e5);
        color: #ffffff;
        padding: 12px 32px;
        border-radius: 12px;
        font-size: 20px;
        font-weight: 700;
        letter-spacing: -0.01em;
        box-shadow: 0 4px 14px rgba(99,102,241,0.3);
    }

    /* ── Info Box ───────────────────────────────── */
    .info-box {
        padding: 18px 22px;
        background: #f8fafc;
        border-left: 4px solid #6366f1;
        border-radius: 0 10px 10px 0;
        margin-top: 12px;
    }
    .info-box p {
        color: #334155;
        font-size: 13px;
        line-height: 1.8;
        margin: 0;
    }

    /* ── Match Bar ─────────────────────────────── */
    .match-bar-bg {
        background: #f1f5f9;
        border-radius: 6px;
        height: 8px;
        width: 100%;
        margin-top: 8px;
    }
    .match-bar-fill {
        background: linear-gradient(90deg, #6366f1, #818cf8);
        border-radius: 6px;
        height: 8px;
        transition: width 0.3s;
    }


    /* ── Streamlit overrides ─────────────────────── */
    .stFileUploader > div > div {
        border-radius: 12px;
    }
    .stSpinner > div {
        border-color: #6366f1 !important;
    }

    /* ── Chat Messages ─────────────────────────── */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        font-family: 'Inter', sans-serif;
    }

    /* User messages */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #eef2ff;
        border: 1px solid #c7d2fe;
    }

    /* Assistant messages */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }

    /* Chat text color — force dark readable text */
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] div {
        color: #0f172a !important;
    }

    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] b {
        color: #1e293b !important;
        font-weight: 700;
    }

    /* Chat input styling */
    [data-testid="stChatInput"] {
        border-color: #e2e8f0;
    }
    [data-testid="stChatInput"] textarea {
        font-family: 'Inter', sans-serif;
        color: #0f172a;
    }
</style>
""", unsafe_allow_html=True)


# header

st.markdown("""
<div class="hero">
    <span class="hero-badge">ML-Powered Analysis</span>
    <h1>Resume Analyzer</h1>
    <p>Upload your resume to discover matching jobs, extract skills, and identify gaps</p>
</div>
""", unsafe_allow_html=True)


# FILE UPLOAD 

uploaded_file = st.file_uploader(
    "Upload your resume (PDF)",
    type=["pdf"],
    help="We'll analyze your resume and match it with 23,000+ job postings"
)



# LANDING PAGE (no file uploaded) ─

if not uploaded_file:
    st.markdown('<div style="height: 12px"></div>', unsafe_allow_html=True)

    # Stats row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card-accent">
            <div class="metric-value-light">23K+</div>
            <div class="metric-label-light">Job Postings</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card-dark">
            <div class="metric-value-light">5</div>
            <div class="metric-label-light">Job Categories</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card-dark">
            <div class="metric-value-light">80+</div>
            <div class="metric-label-light">Skills Tracked</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Features
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon-num">01</div>
            <div class="feature-title">Skill Extraction</div>
            <div class="feature-desc">NLP-powered identification of 80+ technical and soft skills</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon-num">02</div>
            <div class="feature-title">Job Matching</div>
            <div class="feature-desc">TF-IDF + Cosine Similarity finds your best-fit jobs</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon-num">03</div>
            <div class="feature-title">Gap Analysis</div>
            <div class="feature-desc">See which skills you need to land your dream role</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # How it works
    st.markdown("""
    <div class="card">
        <p class="category-label">How it works</p>
        <div class="step-row">
            <div class="step-num">1</div>
            <div class="step-text">Upload your resume as a PDF</div>
        </div>
        <div class="step-row">
            <div class="step-num">2</div>
            <div class="step-text">We extract text and identify your skills using NLP preprocessing</div>
        </div>
        <div class="step-row">
            <div class="step-num">3</div>
            <div class="step-text">TF-IDF vectorization converts your resume into numerical features</div>
        </div>
        <div class="step-row">
            <div class="step-num">4</div>
            <div class="step-text">Cosine similarity ranks 500 jobs by relevance to your profile</div>
        </div>
        <div class="step-row">
            <div class="step-num">5</div>
            <div class="step-text">Logistic Regression predicts your ideal job category</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.stop()


# ANALYSIS PIPELINE 

if "last_file" not in st.session_state or st.session_state.last_file != uploaded_file.name:
    with st.spinner("Analyzing your resume..."):
        # Step 1: Extract text from PDF
        resume_text = extract_text_from_pdf(uploaded_file)

        if len(resume_text) < 50:
            st.error("Could not extract enough text from the PDF. Please try a different file.")
            st.stop()

        # Step 2: Extract skills
        skills_list, skills_by_category = extract_skills(resume_text)

        # Step 3: Load job dataset
        jobs_df = load_jobs()

        # Step 4: Get job recommendations using TF-IDF + Cosine Similarity
        top_jobs, vectorizer, tfidf_matrix = get_job_recommendations(resume_text, jobs_df)

        # Step 5: Classify resume into job category
        predicted_category, probabilities = classify_resume(resume_text, jobs_df, vectorizer)

        # Step 6: Skill gap for top job
        top_job = top_jobs.iloc[0]
        matching_skills, missing_skills = get_skill_gap(
            skills_list,
            str(top_job.get('job_skill_set', '[]'))
        )

        # Step 7: Clustering
        coords_2d, cluster_labels = cluster_jobs(tfidf_matrix, jobs_df['job_title'].tolist())

        # Step 8: Evaluation
        accuracy, conf_matrix, class_names = evaluate_classifier(jobs_df, vectorizer)
        p_at_1 = precision_at_k(top_jobs, predicted_category, 1)
        p_at_3 = precision_at_k(top_jobs, predicted_category, 3)
        p_at_5 = precision_at_k(top_jobs, predicted_category, 5)

        # Save everything in session state
        st.session_state.last_file = uploaded_file.name
        st.session_state.resume_text = resume_text
        st.session_state.skills_list = skills_list
        st.session_state.skills_by_category = skills_by_category
        st.session_state.top_jobs = top_jobs
        st.session_state.predicted_category = predicted_category
        st.session_state.probabilities = probabilities
        st.session_state.matching_skills = matching_skills
        st.session_state.missing_skills = missing_skills
        st.session_state.coords_2d = coords_2d
        st.session_state.cluster_labels = cluster_labels
        st.session_state.accuracy = accuracy
        st.session_state.conf_matrix = conf_matrix
        st.session_state.class_names = class_names
        st.session_state.p_at_1 = p_at_1
        st.session_state.p_at_3 = p_at_3
        st.session_state.p_at_5 = p_at_5
        st.session_state.top_job = top_job
        st.session_state.jobs_df = jobs_df
        st.session_state.vectorizer = vectorizer
        st.session_state.tfidf_matrix = tfidf_matrix

# Load from session state
skills_list = st.session_state.skills_list
skills_by_category = st.session_state.skills_by_category
top_jobs = st.session_state.top_jobs
predicted_category = st.session_state.predicted_category
probabilities = st.session_state.probabilities
matching_skills = st.session_state.matching_skills
missing_skills = st.session_state.missing_skills
coords_2d = st.session_state.coords_2d
cluster_labels = st.session_state.cluster_labels
accuracy = st.session_state.accuracy
conf_matrix = st.session_state.conf_matrix
class_names = st.session_state.class_names
top_job = st.session_state.top_job
jobs_df = st.session_state.jobs_df
tfidf_matrix = st.session_state.tfidf_matrix


# RESULTS HEADER 

st.markdown(f"""
<div style="display:flex; gap:12px; margin-bottom:24px; flex-wrap:wrap;">
    <div style="flex:1; min-width:140px;">
        <div class="metric-card-accent">
            <div class="metric-value-light">{len(skills_list)}</div>
            <div class="metric-label-light">Skills Found</div>
        </div>
    </div>
    <div style="flex:1; min-width:140px;">
        <div class="metric-card-dark">
            <div class="metric-value-light">{top_jobs.iloc[0]['similarity_pct']}%</div>
            <div class="metric-label-light">Best Match</div>
        </div>
    </div>
    <div style="flex:1; min-width:140px;">
        <div class="metric-card">
            <div class="metric-value">{predicted_category.replace('-',' ').title()}</div>
            <div class="metric-label">Predicted Role</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# TABS

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "Skills", "Job Matches", "Skill Gap", "Classification", "Evaluation", "Career Insights","Live Jobs", "Job Search Chat", "How It Works"
])


# TAB 1: EXTRACTED SKILLS 

with tab1:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">Extracted Skills</p>
    <p class="section-subtitle">Skills identified from your resume using NLP pattern matching</p>
    """, unsafe_allow_html=True)

    if skills_by_category:
        for category, skills in skills_by_category.items():
            st.markdown(f'<p class="category-label">{category}</p>', unsafe_allow_html=True)
            pills_html = ""
            for skill in skills:
                pills_html += f'<span class="skill-pill skill-neutral">{skill}</span>'
            st.markdown(pills_html, unsafe_allow_html=True)
    else:
        st.warning("No recognizable skills found. Try a more detailed resume.")


# TAB 2: JOB RECOMMENDATIONS 

with tab2:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">Top Job Matches</p>
    <p class="section-subtitle">Ranked by cosine similarity between your resume and job descriptions</p>
    """, unsafe_allow_html=True)

    # Bar chart
    chart_data = top_jobs.head(10).iloc[::-1]
    fig = px.bar(
        chart_data,
        x='similarity_pct',
        y='job_title',
        orientation='h',
        color_discrete_sequence=['#6366f1'],
        labels={'similarity_pct': 'Match %', 'job_title': ''}
    )
    fig.update_layout(
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(family="Inter, system-ui, sans-serif", size=13, color="#0f172a"),
        xaxis=dict(gridcolor='#e2e8f0', title='Similarity %', zeroline=False,
                   title_font=dict(color="#0f172a", size=13, family="Inter"),
                   tickfont=dict(color="#0f172a", size=12)),
        yaxis=dict(gridcolor='#e2e8f0',
                   tickfont=dict(color="#0f172a", size=12, family="Inter")),
        margin=dict(l=10, r=20, t=10, b=40),
        height=420,
        bargap=0.3
    )
    fig.update_traces(marker_line_width=0, marker_cornerradius=4)
    st.plotly_chart(fig, use_container_width=True)

    # Job cards
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    for i, (_, job) in enumerate(top_jobs.head(5).iterrows()):
        if i == 0:
            st.markdown(f"""
            <div class="job-card job-card-best">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span class="job-title-text">{job['job_title']}</span>
                        <span class="best-badge">Best Match</span><br>
                        <span class="job-category-badge">{job['category']}</span>
                    </div>
                    <span class="job-score-text">{job['similarity_pct']}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="job-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span class="job-title-text">{job['job_title']}</span><br>
                        <span class="job-category-badge">{job['category']}</span>
                    </div>
                    <span class="job-score-text">{job['similarity_pct']}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)


#  TAB 3: SKILL GAP 

with tab3:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <p class="section-title">Skill Gap Analysis</p>
    <p class="section-subtitle">Compared against: {top_job['job_title']}</p>
    """, unsafe_allow_html=True)

    total = len(matching_skills) + len(missing_skills)
    match_pct = round(len(matching_skills) / total * 100, 1) if total > 0 else 0

    # Match rate with visual bar
    st.markdown(f"""
    <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
            <span style="font-size:14px; font-weight:600; color:#0f172a;">Skill Match Rate</span>
            <span style="font-size:24px; font-weight:800; color:#4f46e5;">{match_pct}%</span>
        </div>
        <div class="match-bar-bg">
            <div class="match-bar-fill" style="width:{match_pct}%;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; margin-top:8px;">
            <span style="font-size:12px; color:#10b981; font-weight:600;">{len(matching_skills)} matched</span>
            <span style="font-size:12px; color:#ef4444; font-weight:600;">{len(missing_skills)} missing</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<p class="category-label">Skills You Have</p>', unsafe_allow_html=True)
        if matching_skills:
            pills = ""
            for s in matching_skills:
                pills += f'<span class="skill-pill skill-found">{s}</span>'
            st.markdown(pills, unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:#94a3b8; font-size:14px;">No matching skills found</p>', unsafe_allow_html=True)

    with col2:
        st.markdown('<p class="category-label">Skills to Learn</p>', unsafe_allow_html=True)
        if missing_skills:
            pills = ""
            for s in missing_skills:
                pills += f'<span class="skill-pill skill-missing">{s}</span>'
            st.markdown(pills, unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:#10b981; font-weight:600; font-size:14px;">No gaps — great job!</p>', unsafe_allow_html=True)


#  TAB 4: CLASSIFICATION & CLUSTERING 

with tab4:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">Resume Classification</p>
    <p class="section-subtitle">Logistic Regression predicts your best-fit job category</p>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="text-align:center; padding: 24px 0;">
        <span class="predicted-badge">{predicted_category}</span>
    </div>
    """, unsafe_allow_html=True)

    # Probability bar chart
    st.markdown('<p class="category-label">Category Probabilities</p>', unsafe_allow_html=True)

    prob_df = pd.DataFrame({
        'Category': list(probabilities.keys()),
        'Probability (%)': list(probabilities.values())
    }).sort_values('Probability (%)', ascending=True)

    # Color the predicted category differently
    colors = ['#c7d2fe' if cat != predicted_category else '#6366f1'
              for cat in prob_df['Category']]

    fig = go.Figure(go.Bar(
        x=prob_df['Probability (%)'],
        y=prob_df['Category'],
        orientation='h',
        marker_color=colors,
        marker_cornerradius=4,
        text=[f"{v:.1f}%" for v in prob_df['Probability (%)']],
        textposition='outside',
        textfont=dict(size=12, color='#0f172a', family='Inter')
    ))
    fig.update_layout(
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(family="Inter, system-ui, sans-serif", size=13, color="#0f172a"),
        xaxis=dict(gridcolor='#e2e8f0', zeroline=False, title='',
                   tickfont=dict(color="#0f172a", size=12)),
        yaxis=dict(gridcolor='#e2e8f0',
                   tickfont=dict(color="#0f172a", size=12, family="Inter")),
        margin=dict(l=10, r=60, t=10, b=20),
        height=280,
        bargap=0.35
    )
    st.plotly_chart(fig, use_container_width=True)

    # Clustering
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">Job Clusters</p>
    <p class="section-subtitle">K-Means clustering with PCA dimensionality reduction — your resume is the star</p>
    """, unsafe_allow_html=True)

    labels_list = ["Your Resume"] + jobs_df['job_title'].tolist()
    categories_list = ["YOUR RESUME"] + jobs_df['category'].tolist()

    scatter_df = pd.DataFrame({
        'x': coords_2d[:, 0],
        'y': coords_2d[:, 1],
        'label': labels_list[:len(coords_2d)],
        'category': categories_list[:len(coords_2d)],
        'cluster': cluster_labels[:len(coords_2d)]
    })

    color_map = {
        'BUSINESS-DEVELOPMENT': '#f59e0b',
        'FINANCE': '#3b82f6',
        'HR': '#10b981',
        'INFORMATION-TECHNOLOGY': '#8b5cf6',
        'SALES': '#ef4444',
        'YOUR RESUME': '#0f172a'
    }

    fig = px.scatter(
        scatter_df,
        x='x', y='y',
        color='category',
        hover_name='label',
        color_discrete_map=color_map,
        labels={'x': 'PCA Component 1', 'y': 'PCA Component 2'},
        opacity=0.6
    )
    # Resume star marker
    resume_point = scatter_df[scatter_df['category'] == 'YOUR RESUME']
    if not resume_point.empty:
        fig.add_trace(go.Scatter(
            x=resume_point['x'],
            y=resume_point['y'],
            mode='markers',
            marker=dict(size=18, symbol='star', color='#6366f1',
                        line=dict(width=2, color='#ffffff')),
            name='Your Resume',
            showlegend=True
        ))
    fig.update_layout(
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#0f172a"),
        xaxis=dict(gridcolor='#e2e8f0', zeroline=False,
                   tickfont=dict(color="#0f172a", size=11)),
        yaxis=dict(gridcolor='#e2e8f0', zeroline=False,
                   tickfont=dict(color="#0f172a", size=11)),
        margin=dict(l=10, r=10, t=10, b=40),
        height=480,
        legend=dict(font=dict(size=12, color="#0f172a"), bgcolor='rgba(255,255,255,0.9)',
                    bordercolor='#e2e8f0', borderwidth=1)
    )
    st.plotly_chart(fig, use_container_width=True)


#  TAB 5: EVALUATION METRICS 

with tab5:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">Model Evaluation</p>
    <p class="section-subtitle">Performance metrics for classification and recommendation quality</p>
    """, unsafe_allow_html=True)

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card-accent">
            <div class="metric-value-light">{round(accuracy * 100, 1)}%</div>
            <div class="metric-label-light">Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card-dark">
            <div class="metric-value-light">{round(st.session_state.p_at_1 * 100)}%</div>
            <div class="metric-label-light">P@1</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card-dark">
            <div class="metric-value-light">{round(st.session_state.p_at_3 * 100)}%</div>
            <div class="metric-label-light">P@3</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card-dark">
            <div class="metric-value-light">{round(st.session_state.p_at_5 * 100)}%</div>
            <div class="metric-label-light">P@5</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Confusion Matrix
    st.markdown('<p class="category-label">Confusion Matrix (Logistic Regression)</p>', unsafe_allow_html=True)

    fig = px.imshow(
        conf_matrix,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=class_names,
        y=class_names,
        color_continuous_scale=[[0, '#eef2ff'], [0.5, '#a5b4fc'], [1, '#4f46e5']],
        text_auto=True
    )
    fig.update_layout(
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#0f172a"),
        xaxis=dict(tickfont=dict(color="#0f172a", size=11, family="Inter"),
                   title_font=dict(color="#0f172a", size=13)),
        yaxis=dict(tickfont=dict(color="#0f172a", size=11, family="Inter"),
                   title_font=dict(color="#0f172a", size=13)),
        margin=dict(l=10, r=10, t=10, b=10),
        height=420
    )
    fig.update_traces(textfont=dict(size=14, color='#0f172a'))
    st.plotly_chart(fig, use_container_width=True)

    # Explanation
    st.markdown("""
    <div class="info-box">
        <p>
            <strong>Accuracy</strong> — % of correct category predictions on held-out test data (80/20 split)<br>
            <strong>Precision@K</strong> — of the top K recommended jobs, how many share the predicted category<br>
            <strong>Confusion Matrix</strong> — diagonal = correct predictions; off-diagonal = misclassifications
        </p>
    </div>
    """, unsafe_allow_html=True)


#  TAB 6: CAREER INSIGHTS (100% Local — No API Needed) 

with tab6:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">Career Insights</p>
    <p class="section-subtitle">Personalized career analysis generated from your ML pipeline results — instant, no API needed</p>
    """, unsafe_allow_html=True)

    # ── Resume Strength Score ──
    total_possible_skills = sum(len(v) for v in skills_by_category.values()) + 20
    skill_count = len(skills_list)
    match_pct = top_jobs.iloc[0]['similarity_pct'] if len(top_jobs) > 0 else 0
    top_prob = max(probabilities.values()) if probabilities else 0

    # Score based on: skills found, match quality, classification confidence
    resume_score = min(10, round(
        (min(skill_count, 15) / 15) * 3.5 +    # up to 3.5 pts for skills
        (match_pct / 100) * 3.5 +               # up to 3.5 pts for job match
        (top_prob / 100) * 3.0                   # up to 3.0 pts for classification confidence
    , 1))

    score_color = "#10b981" if resume_score >= 7 else "#f59e0b" if resume_score >= 5 else "#ef4444"

    st.markdown(f"""
    <div class="card" style="text-align:center; padding:30px;">
        <div style="font-size:48px; font-weight:800; color:{score_color};">{resume_score}/10</div>
        <div style="font-size:16px; font-weight:600; color:#0f172a; margin-top:8px;">Resume Strength Score</div>
        <div style="font-size:13px; color:#64748b; margin-top:4px;">
            Based on skills found ({skill_count}), job match ({match_pct}%), and classification confidence ({top_prob}%)
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)

    #  Strengths & Weaknesses 
    col_str, col_weak = st.columns(2)

    with col_str:
        st.markdown("""
        <div class="card" style="padding:20px;">
            <p style="font-size:15px; font-weight:700; color:#10b981; margin-bottom:12px;">Your Strengths</p>
        """, unsafe_allow_html=True)

        strengths = []
        if skill_count >= 8:
            strengths.append(f"Strong skill profile — {skill_count} skills detected across multiple domains")
        elif skill_count >= 4:
            strengths.append(f"Good skill coverage — {skill_count} relevant skills found")

        if match_pct >= 30:
            strengths.append(f"Excellent job alignment — {match_pct}% match with top role")
        elif match_pct >= 15:
            strengths.append(f"Solid job relevance — {match_pct}% similarity to best match")

        if top_prob >= 60:
            strengths.append(f"Clear career direction — {top_prob}% confidence in {predicted_category}")

        # Check strongest skill categories
        for cat, cat_skills in sorted(skills_by_category.items(), key=lambda x: -len(x[1])):
            if len(cat_skills) >= 2:
                strengths.append(f"Strong in {cat} — {', '.join(cat_skills[:3])}")
                break

        if matching_skills:
            strengths.append(f"{len(matching_skills)} skills already match your top job's requirements")

        if not strengths:
            strengths.append("Resume uploaded and analyzed successfully")

        for s in strengths[:5]:
            st.markdown(f'<p style="font-size:13px; color:#334155; margin:6px 0; padding-left:12px; border-left:3px solid #10b981;">{s}</p>', unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with col_weak:
        st.markdown("""
        <div class="card" style="padding:20px;">
            <p style="font-size:15px; font-weight:700; color:#ef4444; margin-bottom:12px;">Areas to Improve</p>
        """, unsafe_allow_html=True)

        weaknesses = []
        if skill_count < 5:
            weaknesses.append("Low skill count — consider adding more technical and soft skills to your resume")

        if match_pct < 20:
            weaknesses.append(f"Low job match ({match_pct}%) — tailor your resume keywords to target roles")

        if missing_skills:
            top_missing = ', '.join(missing_skills[:4])
            weaknesses.append(f"Missing key skills for top job: {top_missing}")

        if top_prob < 50:
            weaknesses.append(f"Unclear specialization — classifier is only {top_prob}% confident in your category")

        # Check for missing categories
        all_categories = {"Programming Languages", "Web & Frameworks", "Data Science & ML",
                         "Databases", "Cloud & DevOps", "Soft Skills"}
        found_categories = set(skills_by_category.keys())
        missing_cats = all_categories - found_categories
        if missing_cats and len(missing_cats) <= 4:
            weaknesses.append(f"No skills detected in: {', '.join(list(missing_cats)[:3])}")

        if not weaknesses:
            weaknesses.append("Great profile! Focus on increasing match percentage with targeted keywords")

        for w in weaknesses[:5]:
            st.markdown(f'<p style="font-size:13px; color:#334155; margin:6px 0; padding-left:12px; border-left:3px solid #ef4444;">{w}</p>', unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)

    # ── Top Recommended Skills to Learn ──
    st.markdown("""
    <div class="card" style="padding:20px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:12px;">Recommended Skills to Learn</p>
        <p style="font-size:13px; color:#64748b; margin-bottom:16px;">Based on your top job match and skill gap analysis</p>
    """, unsafe_allow_html=True)

    if missing_skills:
        rec_cols = st.columns(min(len(missing_skills[:6]), 3))
        for i, skill in enumerate(missing_skills[:6]):
            with rec_cols[i % 3]:
                st.markdown(f"""
                <div style="background:#fef2f2; border:1px solid #fecaca; border-radius:8px; padding:10px 14px; margin-bottom:8px; text-align:center;">
                    <span style="font-size:13px; font-weight:600; color:#dc2626;">{skill}</span>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.markdown('<p style="font-size:13px; color:#10b981;">You already have all the key skills for your top match!</p>', unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)

    #  Career Path Summary 
    sorted_probs = sorted(probabilities.items(), key=lambda x: -x[1])

    st.markdown("""
    <div class="card" style="padding:20px;">
        <p style="font-size:15px; font-weight:700; color:#0f172a; margin-bottom:12px;">Career Path Summary</p>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <table style="width:100%; border-collapse:collapse; font-size:13px;">
        <tr style="border-bottom:1px solid #e2e8f0;">
            <td style="padding:10px 0; font-weight:600; color:#64748b;">Best Fit Category</td>
            <td style="padding:10px 0; font-weight:700; color:#6366f1;">{predicted_category} ({sorted_probs[0][1]}%)</td>
        </tr>
        <tr style="border-bottom:1px solid #e2e8f0;">
            <td style="padding:10px 0; font-weight:600; color:#64748b;">2nd Best Category</td>
            <td style="padding:10px 0; color:#334155;">{sorted_probs[1][0]} ({sorted_probs[1][1]}%)</td>
        </tr>
        <tr style="border-bottom:1px solid #e2e8f0;">
            <td style="padding:10px 0; font-weight:600; color:#64748b;">Top Matching Job</td>
            <td style="padding:10px 0; color:#334155;">{top_job['job_title']} ({match_pct}% match)</td>
        </tr>
        <tr style="border-bottom:1px solid #e2e8f0;">
            <td style="padding:10px 0; font-weight:600; color:#64748b;">Skills Found</td>
            <td style="padding:10px 0; color:#334155;">{skill_count} across {len(skills_by_category)} categories</td>
        </tr>
        <tr style="border-bottom:1px solid #e2e8f0;">
            <td style="padding:10px 0; font-weight:600; color:#64748b;">Skill Match Rate</td>
            <td style="padding:10px 0; color:#334155;">{len(matching_skills)} of {len(matching_skills) + len(missing_skills)} required skills ({round(len(matching_skills) / max(1, len(matching_skills) + len(missing_skills)) * 100)}%)</td>
        </tr>
        <tr>
            <td style="padding:10px 0; font-weight:600; color:#64748b;">Resume Score</td>
            <td style="padding:10px 0; font-weight:700; color:{score_color};">{resume_score}/10</td>
        </tr>
    </table>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Action Plan ──
    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="card" style="padding:20px;">
        <p style="font-size:15px; font-weight:700; color:#0f172a; margin-bottom:12px;">Action Plan</p>
    """, unsafe_allow_html=True)

    actions = []
    if missing_skills:
        actions.append(f"Learn these priority skills: **{', '.join(missing_skills[:3])}**")
    if match_pct < 25:
        actions.append("Add more industry-specific keywords from job descriptions to your resume")
    if skill_count < 8:
        actions.append("Expand your skill set — aim for 10+ relevant skills on your resume")
    if len(skills_by_category) < 3:
        actions.append("Diversify your profile — add skills from adjacent domains (e.g., Cloud, Databases)")
    if top_prob < 50:
        actions.append(f"Sharpen your focus — tailor your resume more toward **{predicted_category}** roles")
    actions.append(f"Apply to **{predicted_category}** and **{sorted_probs[1][0]}** roles for best results")
    actions.append(f"Use your top matching job title (**{top_job['job_title']}**) as a keyword target")

    for i, action in enumerate(actions[:6], 1):
        st.markdown(f"**{i}.** {action}")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box" style="margin-top:20px;">
        <p>
            <strong>100% Local Analysis</strong> — all insights are generated instantly from your ML pipeline results.
            No API calls, no external services, no waiting.
        </p>
    </div>
    """, unsafe_allow_html=True)


#  TAB: LIVE JOBS 

with tab7:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">Live Job Openings</p>
    <p class="section-subtitle">Real-time jobs from Adzuna based on your predicted role</p>
    """, unsafe_allow_html=True)

    role = predicted_category
    jobs = get_live_jobs(role)

    if jobs:
        for job in jobs:
            st.markdown(f"""
            <div class="job-card">
                <div class="job-title-text">{job['title']}</div>
                <div style="font-size:13px;color:#64748b;">{job['company']} — {job['location']}</div>
                <a href="{job['url']}" target="_blank">Apply</a>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("No live jobs found.")


#  TAB 8: JOB SEARCH CHATBOT 

with tab8:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">Job Search Assistant</p>
    <p class="section-subtitle">Ask about recent job postings, career advice, or skill recommendations based on your resume</p>
    """, unsafe_allow_html=True)

    # Initialize chat history with system context
    if "chat_messages" not in st.session_state:
        system_prompt = f"""You are a professional job search assistant. The user has uploaded their resume and here is their profile:

SKILLS FOUND: {', '.join(st.session_state.skills_list)}
PREDICTED JOB CATEGORY: {st.session_state.predicted_category}
TOP MATCHING JOB: {st.session_state.top_job['job_title']}
SKILL CATEGORIES: {', '.join(st.session_state.skills_by_category.keys())}
MISSING SKILLS: {', '.join(st.session_state.missing_skills[:10]) if st.session_state.missing_skills else 'None'}

Your job is to:
1. Suggest RECENT and RELEVANT job postings based on their skills (use realistic job titles, companies, and approximate salary ranges)
2. Recommend specific companies hiring for their skill set
3. Give career advice tailored to their profile
4. Suggest skills to learn for better opportunities

Always format job listings clearly with: Job Title, Company Type, Location, Salary Range, Key Requirements, and Why It Matches.
Keep responses concise and actionable. Do not use emojis."""

        st.session_state.chat_messages = [
            {"role": "system", "content": system_prompt}
        ]
        st.session_state.chat_display = []

    # Display chat history
    for msg in st.session_state.chat_display:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Show starter prompts if chat is empty
    if not st.session_state.chat_display:
        st.markdown("""
        <div class="card" style="padding:20px;">
            <p style="font-size:14px; font-weight:600; color:#0f172a; margin-bottom:12px;">Try asking:</p>
            <p style="font-size:13px; color:#334155; margin:8px 0; padding:8px 12px; background:#f8fafc; border-radius:6px; border-left:3px solid #6366f1;">
                "Show me recent job postings that match my skills"</p>
            <p style="font-size:13px; color:#334155; margin:8px 0; padding:8px 12px; background:#f8fafc; border-radius:6px; border-left:3px solid #6366f1;">
                "What companies are hiring for my skill set?"</p>
            <p style="font-size:13px; color:#334155; margin:8px 0; padding:8px 12px; background:#f8fafc; border-radius:6px; border-left:3px solid #6366f1;">
                "What skills should I learn to get a higher salary?"</p>
            <p style="font-size:13px; color:#334155; margin:8px 0; padding:8px 12px; background:#f8fafc; border-radius:6px; border-left:3px solid #6366f1;">
                "Find me remote Python developer jobs"</p>
        </div>
        """, unsafe_allow_html=True)

    # Chat input
    user_input = st.chat_input("Ask about job postings, career advice, or skills...")

    if user_input:
        # Show user message
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.chat_display.append({"role": "user", "content": user_input})

        # Add to API messages
        st.session_state.chat_messages.append({"role": "user", "content": user_input})

        # Get AI response with spinner
        with st.chat_message("assistant"):
            with st.spinner("Searching for jobs..."):
                response = chat_job_search(st.session_state.chat_messages)
            st.markdown(response)

        # Save to history
        st.session_state.chat_display.append({"role": "assistant", "content": response})
        st.session_state.chat_messages.append({"role": "assistant", "content": response})

    st.markdown("""
    <div class="info-box" style="margin-top:20px;">
        <p>
            <strong>Powered by LLaMA 3.3 70B via Groq</strong> — ultra-fast job recommendations generated
            based on your resume analysis. Your data stays in this session only.
        </p>
    </div>
    """, unsafe_allow_html=True)


#  TAB 9: HOW IT WORKS 

with tab9:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown("""
    <p class="section-title">How It Works</p>
    <p class="section-subtitle">Complete technical breakdown of every model and algorithm used in this project</p>
    """, unsafe_allow_html=True)

    # ── Pipeline Overview ──
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:16px; font-weight:700; color:#0f172a; margin-bottom:8px;">End-to-End Pipeline</p>
        <p style="font-size:13px; color:#64748b; margin-bottom:16px;">
            When you upload a PDF resume, it goes through 6 processing stages before results are displayed.
            Each stage feeds into the next one. Here is what happens at every step:
        </p>
        <div style="background:#f8fafc; border-radius:8px; padding:16px; font-family:monospace; font-size:12px; color:#334155; line-height:1.8; overflow-x:auto;">
            PDF Upload<br>
            &nbsp;&nbsp;&nbsp;&nbsp;|<br>
            [Stage 1] Text Extraction (pdfplumber)<br>
            &nbsp;&nbsp;&nbsp;&nbsp;|<br>
            [Stage 2] Text Preprocessing (NLTK: lowercase > remove special chars > tokenize > stopwords > lemmatize)<br>
            &nbsp;&nbsp;&nbsp;&nbsp;|<br>
            [Stage 3] Skill Extraction (regex word-boundary matching against 141-skill database)<br>
            &nbsp;&nbsp;&nbsp;&nbsp;|<br>
            [Stage 4] TF-IDF Vectorization (convert text to numerical vectors, top 5000 features)<br>
            &nbsp;&nbsp;&nbsp;&nbsp;|<br>
            &nbsp;&nbsp;&nbsp;&nbsp;+------+------+------+------+<br>
            &nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|<br>
            [Stage 5a] [Stage 5b] [Stage 5c] [Stage 5d] [Stage 5e]<br>
            Cosine&nbsp;&nbsp;&nbsp;&nbsp; Logistic&nbsp;&nbsp; Skill&nbsp;&nbsp;&nbsp;&nbsp; K-Means&nbsp;&nbsp; Model<br>
            Similarity Regression Gap&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Clustering Evaluation<br>
            (Top 10&nbsp;&nbsp;&nbsp; (Category&nbsp; Analysis&nbsp;&nbsp; (5 clusters (Accuracy,<br>
            &nbsp;Jobs)&nbsp;&nbsp;&nbsp;&nbsp; Predict)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; + PCA 2D)&nbsp; P@K, CM)<br>
            &nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|<br>
            &nbsp;&nbsp;&nbsp;&nbsp;+------+------+------+------+<br>
            &nbsp;&nbsp;&nbsp;&nbsp;|<br>
            Display in Streamlit UI (8 tabs)
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)

    #  Stage 1: PDF Text Extraction 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Stage 1: PDF Text Extraction</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Library: pdfplumber &nbsp;|&nbsp; Function: extract_text_from_pdf()</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            The first step is getting raw text out of the uploaded PDF. We use <strong>pdfplumber</strong> because
            it handles complex PDF layouts better than alternatives like PyPDF2. It iterates through every page,
            extracts the text content, and concatenates everything into a single string.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Why pdfplumber over PyPDF2?</strong> pdfplumber is more accurate with tables, multi-column layouts,
            and special formatting that resumes often have. PyPDF2 sometimes merges columns or drops text.
        </p>
        <div style="background:#f8fafc; border-radius:6px; padding:12px; margin-top:12px; font-family:monospace; font-size:12px; color:#334155;">
            Input: PDF file (uploaded via Streamlit)<br>
            Output: Raw text string (all pages concatenated)<br>
            Example: "John Doe Software Engineer Python Java..."
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Stage 2: Text Preprocessing 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Stage 2: Text Preprocessing (NLP Pipeline)</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Library: NLTK &nbsp;|&nbsp; Function: preprocess_text()</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            Raw text has noise -- uppercase letters, punctuation, common words like "the" or "is" that
            do not help with matching. We clean it through 5 steps in a specific order (each step depends
            on the previous one):
        </p>
        <table style="width:100%; border-collapse:collapse; font-size:13px; margin-top:12px;">
            <tr style="border-bottom:1px solid #e2e8f0; background:#f8fafc;">
                <td style="padding:10px; font-weight:700; color:#0f172a; width:30%;">Step</td>
                <td style="padding:10px; font-weight:700; color:#0f172a; width:35%;">What It Does</td>
                <td style="padding:10px; font-weight:700; color:#0f172a; width:35%;">Example</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">1. Lowercase</td>
                <td style="padding:10px; color:#334155;">Converts all text to lowercase so "Python" and "python" are treated the same</td>
                <td style="padding:10px; font-family:monospace; color:#6366f1; font-size:12px;">"Python Developer" -> "python developer"</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">2. Remove Special Chars</td>
                <td style="padding:10px; color:#334155;">Strips punctuation, bullets, symbols. Keeps letters, numbers, spaces</td>
                <td style="padding:10px; font-family:monospace; color:#6366f1; font-size:12px;">"skills: python, java!" -> "skills python java"</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">3. Tokenization</td>
                <td style="padding:10px; color:#334155;">Splits text into individual words (tokens) using NLTK's Punkt tokenizer</td>
                <td style="padding:10px; font-family:monospace; color:#6366f1; font-size:12px;">"python developer" -> ["python", "developer"]</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">4. Stopword Removal</td>
                <td style="padding:10px; color:#334155;">Removes 179 common English words ("the", "is", "at") that carry no meaning for matching</td>
                <td style="padding:10px; font-family:monospace; color:#6366f1; font-size:12px;">["is", "a", "python", "developer"] -> ["python", "developer"]</td>
            </tr>
            <tr>
                <td style="padding:10px; color:#334155;">5. Lemmatization</td>
                <td style="padding:10px; color:#334155;">Reduces words to base form so "running" and "runs" become "run". Uses WordNet dictionary</td>
                <td style="padding:10px; font-family:monospace; color:#6366f1; font-size:12px;">["running", "analyses"] -> ["run", "analysis"]</td>
            </tr>
        </table>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:12px;">
            <strong>Why lemmatization instead of stemming?</strong> Stemming just chops word endings
            (e.g., "studies" becomes "studi") which produces non-words. Lemmatization uses a dictionary
            to return actual words (e.g., "studies" becomes "study"), which gives better TF-IDF matching.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Why NLTK over spaCy?</strong> NLTK needs only ~5MB of data downloads. spaCy requires 50MB+
            language models. For basic tokenization and lemmatization, both give similar results, so we went with
            the lighter option.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Stage 3: Skill Extraction 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Stage 3: Skill Extraction</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Technique: Regex Word-Boundary Matching &nbsp;|&nbsp; Function: extract_skills()</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            We maintain a database of <strong>141 skills across 9 categories</strong> (Programming Languages,
            Data Science, Web Frameworks, Databases, Cloud, Soft Skills, etc.). The function searches for each
            skill in the resume text using regex word boundaries.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>The word boundary problem:</strong> Without word boundaries, searching for "java" would match
            inside "javascript" -- giving a false positive. The regex pattern <code style="background:#eef2ff; padding:2px 6px; border-radius:3px; font-size:12px;">\\bjava\\b</code>
            ensures we only match "java" as a standalone word.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Why raw text, not preprocessed text?</strong> Skills like "machine learning", "vue.js", "c++",
            and "ci/cd" contain spaces and special characters that preprocessing would destroy. So skill extraction
            runs on the original lowercased text, while TF-IDF runs on the preprocessed text.
        </p>
        <div style="background:#f8fafc; border-radius:6px; padding:12px; margin-top:12px; font-family:monospace; font-size:12px; color:#334155;">
            Database: 141 skills in 9 categories (skills_db.py)<br>
            Method: regex \\b{skill}\\b for each skill in database<br>
            Output: flat list + categorized dictionary of found skills
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Stage 4: TF-IDF Vectorization 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Stage 4: TF-IDF Vectorization</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Library: scikit-learn &nbsp;|&nbsp; Class: TfidfVectorizer(max_features=5000)</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            ML models cannot work with raw text -- they need numbers. TF-IDF (Term Frequency-Inverse Document Frequency)
            converts text documents into numerical vectors. Each document becomes a vector of 5,000 numbers,
            where each number represents how important a specific word is.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>How TF-IDF scoring works:</strong>
        </p>
        <table style="width:100%; border-collapse:collapse; font-size:13px; margin-top:8px;">
            <tr style="border-bottom:1px solid #e2e8f0; background:#f8fafc;">
                <td style="padding:10px; font-weight:700; color:#0f172a;">Component</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">Formula</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">What It Captures</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">TF (Term Frequency)</td>
                <td style="padding:10px; font-family:monospace; color:#6366f1; font-size:12px;">count(word) / total_words</td>
                <td style="padding:10px; color:#334155;">How often a word appears in this document</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">IDF (Inverse Doc Freq)</td>
                <td style="padding:10px; font-family:monospace; color:#6366f1; font-size:12px;">log(total_docs / docs_with_word)</td>
                <td style="padding:10px; color:#334155;">How rare the word is across all documents</td>
            </tr>
            <tr>
                <td style="padding:10px; color:#334155;">TF-IDF Score</td>
                <td style="padding:10px; font-family:monospace; color:#6366f1; font-size:12px;">TF x IDF</td>
                <td style="padding:10px; color:#334155;">Words frequent in one doc but rare overall get high scores</td>
            </tr>
        </table>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:12px;">
            <strong>Example:</strong> The word "experience" appears in almost every job posting, so its IDF is low
            and it gets a near-zero TF-IDF score. But "kubernetes" appears in only a few IT postings, so it gets a
            high IDF and a high TF-IDF score -- making it a strong discriminator.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Why max_features=5000?</strong> The 500 job descriptions produce ~15,000-25,000 unique words.
            We keep only the top 5,000 most informative ones to prevent overfitting (500 samples with 25,000 features
            would give the model too many dimensions to learn noise instead of patterns).
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Why not Word2Vec or BERT?</strong> Word2Vec needs a pre-trained model (~1.5GB), BERT needs a GPU
            and 400MB+ model download. TF-IDF learns directly from our data, needs no extra downloads, and is fast
            enough for real-time use. For 500 documents, the accuracy difference is minimal.
        </p>
        <div style="background:#f8fafc; border-radius:6px; padding:12px; margin-top:12px; font-family:monospace; font-size:12px; color:#334155;">
            Input: 501 preprocessed documents (1 resume + 500 jobs)<br>
            Output: 501 x 5000 sparse matrix (each row = one document's vector)<br>
            Resume vector = row 0, Job vectors = rows 1-500
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Stage 5a: Cosine Similarity 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Stage 5a: Job Recommendation (Cosine Similarity)</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Library: scikit-learn &nbsp;|&nbsp; Function: get_job_recommendations()</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            Once we have TF-IDF vectors for the resume and all 500 jobs, we need to measure how similar they are.
            <strong>Cosine similarity</strong> measures the angle between two vectors:
        </p>
        <div style="background:#eef2ff; border-radius:8px; padding:16px; margin:12px 0; text-align:center;">
            <p style="font-size:14px; font-weight:600; color:#4f46e5; margin:0;">
                Cosine Similarity = cos(angle) = (A . B) / (|A| x |B|)
            </p>
            <p style="font-size:12px; color:#64748b; margin-top:6px;">
                1.0 = identical direction (perfect match) &nbsp;&nbsp;|&nbsp;&nbsp; 0.0 = perpendicular (no overlap)
            </p>
        </div>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            <strong>Why cosine over Euclidean distance?</strong> Cosine measures direction, not magnitude.
            A short 1-page resume and a long 3-page job description can still have high similarity if they
            talk about the same topics. Euclidean distance would penalize different document lengths unfairly.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            We compute cosine similarity between the resume vector (row 0) and all 500 job vectors,
            sort by score, and return the top 10 matches. The score is displayed as a percentage
            (e.g., 45.2% match).
        </p>
        <div style="background:#f8fafc; border-radius:6px; padding:12px; margin-top:12px; font-family:monospace; font-size:12px; color:#334155;">
            Input: resume vector (1x5000), job vectors (500x5000)<br>
            Output: 500 similarity scores, sorted descending, top 10 returned<br>
            Displayed as: horizontal bar chart + job cards with match %
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Stage 5b: Logistic Regression 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Stage 5b: Resume Classification (Logistic Regression)</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Library: scikit-learn &nbsp;|&nbsp; Function: classify_resume()</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            While cosine similarity finds similar jobs, <strong>Logistic Regression</strong> predicts which job
            category the resume belongs to. It is a supervised classification algorithm -- it learns from labeled
            training data (500 job descriptions with known categories) and then predicts the category for the resume.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>How it works:</strong>
        </p>
        <table style="width:100%; border-collapse:collapse; font-size:13px; margin-top:8px;">
            <tr style="border-bottom:1px solid #e2e8f0; background:#f8fafc;">
                <td style="padding:10px; font-weight:700; color:#0f172a;">Step</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">Description</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">Training</td>
                <td style="padding:10px; color:#334155;">The model learns which TF-IDF features (words) are associated with each of the 5 categories. For example, it learns that "payroll" and "recruitment" correlate with HR, while "kubernetes" and "api" correlate with IT.</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">Prediction</td>
                <td style="padding:10px; color:#334155;">The resume's TF-IDF vector is fed through the trained model. It outputs a probability for each of the 5 categories.</td>
            </tr>
            <tr>
                <td style="padding:10px; color:#334155; font-weight:600;">Output</td>
                <td style="padding:10px; color:#334155;">The category with the highest probability is the prediction. All 5 probabilities are displayed as a bar chart.</td>
            </tr>
        </table>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:12px;">
            <strong>5 job categories:</strong> HR, FINANCE, INFORMATION-TECHNOLOGY, SALES, BUSINESS-DEVELOPMENT
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Why Logistic Regression over Random Forest, SVM, or Neural Networks?</strong>
        </p>
        <ul style="font-size:13px; color:#334155; line-height:1.7; padding-left:20px; margin-top:4px;">
            <li>It gives <strong>calibrated probabilities</strong> directly (predict_proba) -- the bar chart shows actual confidence levels. SVM does not naturally produce probabilities.</li>
            <li>With only 500 training samples and 5 classes, a neural network would <strong>overfit badly</strong>. Logistic Regression has built-in L2 regularization that prevents this.</li>
            <li>It trains in <strong>milliseconds</strong> on this data size. No GPU needed.</li>
            <li>Feature coefficients are <strong>interpretable</strong> -- you can see exactly which words drive each category prediction.</li>
        </ul>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>max_iter=1000:</strong> Increased from the default 100 because high-dimensional TF-IDF features
            sometimes need more iterations for the optimization algorithm to converge to a solution.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Stage 5c: Skill Gap 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Stage 5c: Skill Gap Analysis</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Technique: Set Comparison &nbsp;|&nbsp; Function: get_skill_gap()</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            This is a straightforward comparison between two sets:
        </p>
        <ul style="font-size:13px; color:#334155; line-height:1.7; padding-left:20px;">
            <li><strong>Your skills</strong> -- extracted from the resume in Stage 3</li>
            <li><strong>Job's required skills</strong> -- from the job_skill_set column in the CSV dataset</li>
        </ul>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            The job's skill set is stored as a string representation of a Python list in the CSV file
            (e.g., <code style="background:#eef2ff; padding:2px 6px; border-radius:3px; font-size:12px;">["python", "sql", "aws"]</code>).
            We parse it using <code style="background:#eef2ff; padding:2px 6px; border-radius:3px; font-size:12px;">ast.literal_eval()</code>
            which safely converts the string back into an actual list.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Matching skills</strong> are shown in green -- these are skills you already have.
            <strong>Missing skills</strong> are shown in red -- these are what you need to learn.
            The match percentage tells you how close you are to the job's requirements.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Stage 5d: K-Means Clustering + PCA 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Stage 5d: K-Means Clustering + PCA Visualization</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Library: scikit-learn &nbsp;|&nbsp; Function: cluster_jobs()</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            <strong>K-Means</strong> is an unsupervised algorithm that groups similar data points into clusters.
            We use it to group the 500 jobs into 5 clusters based on their TF-IDF vectors.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>How K-Means works:</strong>
        </p>
        <ol style="font-size:13px; color:#334155; line-height:1.7; padding-left:20px; margin-top:4px;">
            <li>Randomly place 5 cluster centers (centroids) in the feature space</li>
            <li>Assign each job to the nearest centroid</li>
            <li>Move each centroid to the average position of its assigned jobs</li>
            <li>Repeat steps 2-3 until centroids stop moving (convergence)</li>
        </ol>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>n_init=10:</strong> We run K-Means 10 times with different random starting positions and keep the
            best result. This reduces the chance of a bad initialization leading to poor clusters.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Why K=5?</strong> We have 5 job categories in the dataset. Setting K=5 lets us visually check
            whether the unsupervised clusters align with the actual categories -- if they do, it confirms that the
            TF-IDF features capture real structure in the data.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:12px;">
            <strong>PCA (Principal Component Analysis)</strong> reduces the 5,000-dimensional TF-IDF vectors down to
            just 2 dimensions so we can plot them on a scatter chart. It finds the two directions in the data that
            capture the most variation (spread).
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Why PCA over t-SNE?</strong> PCA is deterministic (same input always gives same output),
            faster, and the axes represent meaningful linear combinations of the original features.
            t-SNE is non-deterministic and the axes have no interpretable meaning.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            In the scatter plot, the resume is shown as a star marker. Its position relative to the colored
            job clusters visually answers "where do I fit in the job market?"
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Stage 5e: Evaluation 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Stage 5e: Model Evaluation</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Library: scikit-learn &nbsp;|&nbsp; Functions: evaluate_classifier(), precision_at_k()</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            We evaluate the classification model using a standard <strong>80/20 train-test split</strong>:
            400 jobs for training (80 per category), 100 for testing (20 per category). The split is
            <strong>stratified</strong> so each category has equal representation in both sets.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Three evaluation metrics:</strong>
        </p>
        <table style="width:100%; border-collapse:collapse; font-size:13px; margin-top:8px;">
            <tr style="border-bottom:1px solid #e2e8f0; background:#f8fafc;">
                <td style="padding:10px; font-weight:700; color:#0f172a;">Metric</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">What It Measures</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">Why It Matters</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">Accuracy</td>
                <td style="padding:10px; color:#334155;">% of correct predictions on the test set. With balanced classes (20 each), random guessing = 20%</td>
                <td style="padding:10px; color:#334155;">Overall classifier performance. Fair metric because classes are balanced</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">Precision@K</td>
                <td style="padding:10px; color:#334155;">Of the top K recommended jobs, how many are in the predicted category? (P@1, P@3, P@5)</td>
                <td style="padding:10px; color:#334155;">Recommendation quality. Users only look at top results -- if those are wrong, the system fails</td>
            </tr>
            <tr>
                <td style="padding:10px; color:#334155; font-weight:600;">Confusion Matrix</td>
                <td style="padding:10px; color:#334155;">5x5 grid showing which categories get confused with which. Diagonal = correct, off-diagonal = errors</td>
                <td style="padding:10px; color:#334155;">Reveals patterns like SALES and BUSINESS-DEVELOPMENT being confused (they share vocabulary)</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    # ── Dataset Details ──
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Dataset Details</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Source: Kaggle Job Postings Dataset &nbsp;|&nbsp; File: all_job_post.csv</p>
        <table style="width:100%; border-collapse:collapse; font-size:13px; margin-top:8px;">
            <tr style="border-bottom:1px solid #e2e8f0; background:#f8fafc;">
                <td style="padding:10px; font-weight:700; color:#0f172a;">Property</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">Value</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">Total Records</td>
                <td style="padding:10px; color:#334155;">23,425 job postings</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">Sampled Records</td>
                <td style="padding:10px; color:#334155;">500 (100 per category, stratified random sampling with random_state=42)</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">Categories</td>
                <td style="padding:10px; color:#334155;">HR, FINANCE, INFORMATION-TECHNOLOGY, SALES, BUSINESS-DEVELOPMENT</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155;">Key Columns</td>
                <td style="padding:10px; color:#334155;">job_title, job_description (primary feature), category (label), job_skill_set</td>
            </tr>
            <tr>
                <td style="padding:10px; color:#334155;">Why 500 samples?</td>
                <td style="padding:10px; color:#334155;">Real-time performance (2-3 seconds per analysis). Balanced classes make accuracy fair. K-Means needs dense matrix conversion -- 500x5000 is ~20MB vs ~900MB for full dataset</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Chatbot Architecture 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Job Search Chatbot Architecture</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Model: LLaMA 3.3 70B &nbsp;|&nbsp; API: Groq (LPU inference)</p>
        <p style="font-size:13px; color:#334155; line-height:1.7;">
            The chatbot provides interactive, conversational job recommendations. It is powered by
            <strong>Meta's LLaMA 3.3 70B</strong> (an open-source large language model with 70 billion parameters)
            served through <strong>Groq's LPU hardware</strong> for ultra-fast inference (~0.5 second response time).
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>How it connects to the ML pipeline:</strong> The chatbot's system prompt includes all results from
            the ML analysis -- extracted skills, predicted category, top matching job, and missing skills. This means
            the LLM's responses are grounded in actual data, not generic advice.
        </p>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            <strong>Why Groq + LLaMA over other options:</strong>
        </p>
        <ul style="font-size:13px; color:#334155; line-height:1.7; padding-left:20px; margin-top:4px;">
            <li><strong>Open-source model</strong> -- LLaMA 3.3 is open-source (Meta), making the project fully transparent</li>
            <li><strong>Ultra-fast</strong> -- Groq's custom LPU hardware delivers responses 10x faster than GPU-based inference</li>
            <li><strong>No heavy SDK</strong> -- Works with a simple HTTP POST using the requests library (OpenAI-compatible API format)</li>
            <li><strong>Free tier</strong> -- No cost barrier for a hackathon project</li>
        </ul>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:8px;">
            The chat uses Streamlit's native <code style="background:#eef2ff; padding:2px 6px; border-radius:3px; font-size:12px;">st.chat_input</code>
            and <code style="background:#eef2ff; padding:2px 6px; border-radius:3px; font-size:12px;">st.chat_message</code> components with
            session state for message history, enabling multi-turn conversations without page reloads.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  Technology Stack Summary 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Technology Stack</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">All libraries and their roles in the project</p>
        <table style="width:100%; border-collapse:collapse; font-size:13px; margin-top:8px;">
            <tr style="border-bottom:1px solid #e2e8f0; background:#f8fafc;">
                <td style="padding:10px; font-weight:700; color:#0f172a;">Library</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">Role</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">Why This One</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">Streamlit</td>
                <td style="padding:10px; color:#334155;">Web application framework</td>
                <td style="padding:10px; color:#334155;">Pure Python to interactive web app. Built-in file upload, tabs, charts, session state</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">pdfplumber</td>
                <td style="padding:10px; color:#334155;">PDF text extraction</td>
                <td style="padding:10px; color:#334155;">Better accuracy than PyPDF2 for structured PDFs with tables and columns</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">NLTK</td>
                <td style="padding:10px; color:#334155;">Tokenization, stopwords, lemmatization</td>
                <td style="padding:10px; color:#334155;">Lighter than spaCy (~5MB vs 50MB+). Sufficient for our preprocessing needs</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">scikit-learn</td>
                <td style="padding:10px; color:#334155;">TF-IDF, Logistic Regression, K-Means, PCA, metrics</td>
                <td style="padding:10px; color:#334155;">Industry standard for classical ML. No GPU needed. Fast on 500 samples</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">pandas / numpy</td>
                <td style="padding:10px; color:#334155;">Data manipulation and numerical operations</td>
                <td style="padding:10px; color:#334155;">Standard for tabular data and array operations</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">Plotly</td>
                <td style="padding:10px; color:#334155;">Interactive charts (bar, scatter, heatmap)</td>
                <td style="padding:10px; color:#334155;">Hover tooltips, zoom, native Streamlit support. Better than static matplotlib</td>
            </tr>
            <tr>
                <td style="padding:10px; color:#334155; font-weight:600;">requests</td>
                <td style="padding:10px; color:#334155;">HTTP calls to Groq API</td>
                <td style="padding:10px; color:#334155;">Lightweight, no extra SDK needed. OpenAI-compatible API format</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

    #  File Structure 
    st.markdown("""
    <div class="card" style="padding:24px;">
        <p style="font-size:15px; font-weight:700; color:#6366f1; margin-bottom:4px;">Project File Structure</p>
        <p style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:12px;">Three-file separation of concerns</p>
        <table style="width:100%; border-collapse:collapse; font-size:13px; margin-top:8px;">
            <tr style="border-bottom:1px solid #e2e8f0; background:#f8fafc;">
                <td style="padding:10px; font-weight:700; color:#0f172a;">File</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">Responsibility</td>
                <td style="padding:10px; font-weight:700; color:#0f172a;">Key Functions</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">analyzer.py</td>
                <td style="padding:10px; color:#334155;">All ML logic -- independent of UI</td>
                <td style="padding:10px; color:#334155; font-size:12px;">extract_text_from_pdf, preprocess_text, extract_skills, load_jobs, get_job_recommendations, classify_resume, get_skill_gap, cluster_jobs, evaluate_classifier, precision_at_k, chat_job_search</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">app.py</td>
                <td style="padding:10px; color:#334155;">Streamlit UI, charts, CSS styling, 8 tabs</td>
                <td style="padding:10px; color:#334155; font-size:12px;">Imports all functions from analyzer.py. Handles layout, user interaction, visualization, session state caching</td>
            </tr>
            <tr style="border-bottom:1px solid #e2e8f0;">
                <td style="padding:10px; color:#334155; font-weight:600;">skills_db.py</td>
                <td style="padding:10px; color:#334155;">Skill database (141 skills, 9 categories)</td>
                <td style="padding:10px; color:#334155; font-size:12px;">ALL_SKILLS (flat list), SKILLS_BY_CATEGORY (categorized dict)</td>
            </tr>
            <tr>
                <td style="padding:10px; color:#334155; font-weight:600;">all_job_post.csv</td>
                <td style="padding:10px; color:#334155;">Job postings dataset (23,425 records)</td>
                <td style="padding:10px; color:#334155; font-size:12px;">job_title, job_description, category, job_skill_set columns</td>
            </tr>
        </table>
        <p style="font-size:13px; color:#334155; line-height:1.7; margin-top:12px;">
            <strong>Why this structure?</strong> The ML pipeline in analyzer.py is completely independent of the UI.
            You could import it into a Jupyter notebook or a Flask app without any changes. Dependencies flow in one
            direction: app.py imports from analyzer.py, which imports from skills_db.py. No circular imports.
        </p>
    </div>
    """, unsafe_allow_html=True)


# FOOTER 

st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; padding:20px 0;">
    <p style="color:#94a3b8; font-size:12px; font-weight:500; margin:0;">
        Smart Resume Analyzer  &middot;  ML Hackathon Project  &middot;  Built with Streamlit + scikit-learn
    </p>
</div>
""", unsafe_allow_html=True)
