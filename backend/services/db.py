import os
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

url: str = os.environ.get("SUPABASE_URL")
key: str = os.environ.get("SUPABASE_KEY")

supabase: Client = None

if url and key:
    supabase = create_client(url, key)

def save_job(job_description: str):
    if not supabase: return None
    data = {"description": job_description}
    response = supabase.table("jobs").insert(data).execute()
    return response.data[0]['id'] if response.data else None

def save_match(job_id: str, candidate_name: str, score: float, skills: list):
    if not supabase: return None
    data = {
        "job_id": job_id,
        "candidate_name": candidate_name,
        "score": score,
        "skills": skills
    }
    response = supabase.table("matches").insert(data).execute()
    return response.data

def get_recent_results():
    if not supabase: return []
    response = supabase.table("matches").select("*, jobs(description)").order("created_at", desc=True).limit(20).execute()
    return response.data
