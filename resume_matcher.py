import os
import re
import numpy as np
from typing import List, Dict
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

class ResumeMatcher:
    def __init__(self, skill_keywords: List[str] = None):
        """
        Initialize the matcher with an optional list of skill keywords.
        """
        self.skill_keywords = skill_keywords or [
            "python", "java", "sql", "machine learning", "data analysis", 
            "nlp", "aws", "docker", "kubernetes", "react", "pytorch", "tensorflow"
        ]
        # Load the sentence transformer model once during initialization
        print("Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extracts text from a PDF file."""
        try:
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            return text
        except Exception as e:
            print(f"Error reading PDF {pdf_path}: {e}")
            return ""

    def preprocess_text(self, text: str) -> str:
        """Cleans and normalizes text."""
        # Lowercase
        text = text.lower()
        # Remove noise (special characters, extra whitespace)
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def extract_skills(self, text: str) -> List[str]:
        """Identifies skills from the predefined list present in the text."""
        found_skills = []
        # Use word boundaries for precise matching
        for skill in self.skill_keywords:
            if re.search(rf'\b{re.escape(skill.lower())}\b', text.lower()):
                found_skills.append(skill)
        return found_skills

    def get_tfidf_similarity(self, job_desc: str, resumes: List[str]) -> np.ndarray:
        """Computes TF-IDF cosine similarity."""
        vectorizer = TfidfVectorizer(stop_words='english')
        all_texts = [job_desc] + resumes
        tfidf_matrix = vectorizer.fit_transform(all_texts)
        # Compare JD (index 0) with all resumes (index 1 onwards)
        similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])
        return similarities.flatten()

    def get_embedding_similarity(self, job_desc: str, resumes: List[str]) -> np.ndarray:
        """Computes similarity using sentence embeddings."""
        # Encode JD and resumes
        jd_embedding = self.model.encode([job_desc])
        resume_embeddings = self.model.encode(resumes)
        # Compute cosine similarity
        similarities = cosine_similarity(jd_embedding, resume_embeddings)
        return similarities.flatten()

    def rank_candidates(self, job_desc: str, resumes_data: List[Dict]) -> List[Dict]:
        """
        Ranks candidates based on a combined score:
        - 70% Semantic Similarity (avg of TF-IDF and Embeddings)
        - 30% Skill Match Score
        """
        # Preprocess all
        clean_jd = self.preprocess_text(job_desc)
        clean_resumes = [self.preprocess_text(r['text']) for r in resumes_data]
        jd_skills = set(self.extract_skills(clean_jd))

        # 1. Similarity Scores
        tfidf_scores = self.get_tfidf_similarity(clean_jd, clean_resumes)
        emb_scores = self.get_embedding_similarity(clean_jd, clean_resumes)
        
        # Combined Semantic Score (Average of both methods)
        semantic_scores = (tfidf_scores + emb_scores) / 2

        results = []
        for i, resume in enumerate(resumes_data):
            # 2. Skill Match Score
            candidate_skills = self.extract_skills(resume['text'])
            matched_skills = list(set(candidate_skills) & jd_skills)
            
            # Skill score: ratio of JD skills matched by candidate
            skill_score = len(matched_skills) / len(jd_skills) if jd_skills else 1.0
            
            # 3. Final Weighted Score
            final_score = (0.7 * semantic_scores[i]) + (0.3 * skill_score)
            
            results.append({
                "name": resume.get("name", f"Candidate {i+1}"),
                "final_score": round(float(final_score), 4),
                "semantic_sim": round(float(semantic_scores[i]), 4),
                "skill_match_pct": round(skill_score * 100, 2),
                "matched_skills": matched_skills
            })

        # Sort by final score descending
        return sorted(results, key=lambda x: x['final_score'], reverse=True)

def main():
    # Example Usage
    jd = """
    We are looking for a Senior Python Developer with experience in Machine Learning and NLP. 
    The ideal candidate should be proficient in SQL and AWS. 
    Experience with PyTorch or TensorFlow is a plus.
    """

    # Mock resumes (normally you'd load from files/PDFs)
    resumes = [
        {
            "name": "Alice Smith",
            "text": "Experienced Python developer specializing in NLP and Machine Learning. Deep knowledge of PyTorch and SQL. Worked on various AWS cloud projects."
        },
        {
            "name": "Bob Jones",
            "text": "Software Engineer with 5 years of experience in Java and Docker. Familiar with SQL and basic data analysis. Looking to transition into AI."
        },
        {
            "name": "Charlie Brown",
            "text": "Data Scientist focused on Machine Learning, NLP, and SQL. Expert in TensorFlow and Python. Strong cloud background."
        }
    ]

    matcher = ResumeMatcher()
    ranked_candidates = matcher.rank_candidates(jd, resumes)

    print("\n--- Ranked Candidates ---")
    for i, candidate in enumerate(ranked_candidates):
        print(f"{i+1}. {candidate['name']}")
        print(f"   Score: {candidate['final_score']}")
        print(f"   Semantic Similarity: {candidate['semantic_sim']}")
        print(f"   Skill Match: {candidate['skill_match_pct']}%")
        print(f"   Matched Skills: {', '.join(candidate['matched_skills'])}")
        print("-" * 30)

if __name__ == "__main__":
    main()
