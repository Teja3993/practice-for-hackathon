from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
import scipy.sparse # NEW: Import scipy.sparse

# --- Pydantic Models ---
class CandidateProfile(BaseModel):
    skills_text: str

class Recommendation(BaseModel):
    internship_id: int
    title: str
    company: str
    score: float

# --- Global Variables ---
TFIDF_VECTORIZER = None
SENTENCE_MODEL = None
INTERNSHIP_TFIDF_VECTORS = None
INTERNSHIP_EMBEDDINGS = None
INTERNSHIPS_DF = None

# --- Lifespan Manager ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    global TFIDF_VECTORIZER, SENTENCE_MODEL, INTERNSHIP_TFIDF_VECTORS, INTERNSHIP_EMBEDDINGS, INTERNSHIPS_DF
    print("Loading model artifacts...")
    TFIDF_VECTORIZER = joblib.load('tfidf_vectorizer.pkl')
    # NEW: Load the efficient .npz file
    INTERNSHIP_TFIDF_VECTORS = scipy.sparse.load_npz('internship_tfidf_vectors.npz')
    INTERNSHIP_EMBEDDINGS = np.load('internship_embeddings.npy')
    SENTENCE_MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    INTERNSHIPS_DF = pd.read_csv('internships.csv')
    print("Artifacts loaded successfully.")
    yield
    print("Shutting down.")

app = FastAPI(lifespan=lifespan)

# --- CORS middleware ---
origins = ["http://localhost:5173"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- API Endpoints ---
@app.get("/health")
def health_check():
    if TFIDF_VECTORIZER is not None and SENTENCE_MODEL is not None:
        return {"status": "ok", "models_loaded": True}
    return {"status": "error", "models_loaded": False}

@app.post("/recommendations", response_model=list[Recommendation])
def get_recommendations(candidate: CandidateProfile):
    candidate_tfidf = TFIDF_VECTORIZER.transform([candidate.skills_text])
    candidate_embedding = SENTENCE_MODEL.encode([candidate.skills_text])
    
    tfidf_scores = cosine_similarity(candidate_tfidf, INTERNSHIP_TFIDF_VECTORS)[0]
    semantic_scores = cosine_similarity(candidate_embedding, INTERNSHIP_EMBEDDINGS)[0]
    
    combined_scores = (0.5 * tfidf_scores) + (0.5 * semantic_scores)
    
    top_5_indices = combined_scores.argsort()[-5:][::-1]
    
    recommendations = []
    for index in top_5_indices:
        recommendations.append(
            Recommendation(
                internship_id=int(INTERNSHIPS_DF.iloc[index]['internship_id']),
                title=INTERNSHIPS_DF.iloc[index]['title'],
                company=INTERNSHIPS_DF.iloc[index]['company'],
                score=float(combined_scores[index])
            )
        )
    return recommendations