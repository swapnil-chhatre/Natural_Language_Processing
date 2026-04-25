from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .preprocessing import clean_text

SKILLS_KEYWORDS = [
    "python", "javascript", "react", "angular", "fastapi", "sql", "postgresql", 
    "docker", "kubernetes", "aws", "azure", "machine learning", "data science",
    "nlp", "pytorch", "tensorflow", "git", "ci/cd", "rest api", "java", "c++",
    "typescript", "node.js", "express", "mongodb", "html", "css", "linux"
]

def extract_skills(text: str) -> list:
    cleaned = clean_text(text)
    found_skills = [skill for skill in SKILLS_KEYWORDS if skill in cleaned]
    return found_skills

def calculate_skill_match_score(job_skills, resume_skills):
    if not job_skills:
        return 0.0
    matches = set(job_skills).intersection(set(resume_skills))
    return len(matches) / len(job_skills)

def get_tfidf_similarity(job_desc, resume_text):
    vectorizer = TfidfVectorizer()
    try:
        tfidf_matrix = vectorizer.fit_transform([job_desc, resume_text])
        return cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    except:
        return 0.0

def calculate_final_score(semantic_sim, tfidf_sim, skill_score):
    # 70% weighted similarity (avg of semantic and tfidf) + 30% skill match
    text_similarity = (semantic_sim + tfidf_sim) / 2
    final_score = (0.7 * text_similarity) + (0.3 * skill_score)
    return round(final_score, 4)
