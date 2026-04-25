import io
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import PyPDF2

from services.preprocessing import clean_text
from services.embeddings import EmbeddingService
from services.matching import extract_skills, calculate_skill_match_score, get_tfidf_similarity, calculate_final_score
from services.db import save_job, save_match, get_recent_results

app = FastAPI()

# Enable CORS for AngularJS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_service = EmbeddingService()

def extract_text_from_pdf(file_content: bytes) -> str:
    pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

@app.post("/match")
async def match_resumes(
    job_description: str = Form(...),
    resumes: List[UploadFile] = File(...)
):
    try:
        # 1. Preprocess Job Description
        clean_job = clean_text(job_description)
        job_skills = extract_skills(job_description)
        job_embedding = embedding_service.get_embeddings([clean_job])[0]

        # 2. Save Job to DB
        job_id = save_job(job_description)

        results = []

        for resume in resumes:
            content = await resume.read()
            if resume.filename.endswith('.pdf'):
                resume_text = extract_text_from_pdf(content)
            else:
                try:
                    resume_text = content.decode('utf-8')
                except UnicodeDecodeError:
                    # Fallback for common Windows encodings if UTF-8 fails
                    try:
                        resume_text = content.decode('utf-16')
                    except UnicodeDecodeError:
                        resume_text = content.decode('latin-1', errors='replace')
            
            clean_resume = clean_text(resume_text)
            resume_skills = extract_skills(resume_text)
            resume_embedding = embedding_service.get_embeddings([clean_resume])[0]

            # Calculate Scores
            semantic_sim = embedding_service.get_similarity_score(job_embedding, resume_embedding)
            tfidf_sim = get_tfidf_similarity(clean_job, clean_resume)
            skill_score = calculate_skill_match_score(job_skills, resume_skills)
            
            final_score = calculate_final_score(semantic_sim, tfidf_sim, skill_score)

            result = {
                "candidate_name": resume.filename,
                "score": final_score,
                "skills": resume_skills,
                "semantic_sim": round(semantic_sim, 4),
                "tfidf_sim": round(tfidf_sim, 4)
            }
            
            # 3. Save Match to DB
            if job_id:
                save_match(job_id, resume.filename, final_score, resume_skills)
            
            results.append(result)

        # Sort by score descending
        results.sort(key=lambda x: x['score'], reverse=True)
        return results

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/results")
async def fetch_results():
    return get_recent_results()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
