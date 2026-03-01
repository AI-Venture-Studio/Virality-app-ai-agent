from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
import os
from dotenv import load_dotenv
from audio_functions_for_web import AudioFunctions


# Load environment variables
load_dotenv()

ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")
OPENROUTER_KEY = os.getenv("OPENROUTER_KEY")
ASSEMBLYAI_BASE_URL = os.getenv("BASE_URL")
SUPABASE_ANON_KEY=os.getenv("SUPABASE_ANON_KEY")
SUPABASE_URL=os.getenv("SUPABASE_URL")

# -----------------------------
# Validate Environment
if not all([ASSEMBLYAI_API_KEY, OPENROUTER_KEY]):
    raise RuntimeError("Missing required API keys in .env")

# -----------------------------
# Initialize Processor
# -----------------------------
# Force delete old stores
for file in ["music_embeddings.parquet", "speech_embeddings.parquet", "audio_embeddings.parquet"]:
    if os.path.exists(file):
        os.remove(file)
        print(f"🗑️  Deleted {file}")

print("✅ All old stores deleted\n")

app = FastAPI(
    title="Audio Virality Analytics API",
    description="Analyze trending audio on Instagram Reels",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize AudioFunctions
af = AudioFunctions(
    assemblyai_api_key=ASSEMBLYAI_API_KEY,
    openrouter_key=OPENROUTER_KEY,
    base_url=ASSEMBLYAI_BASE_URL,
    supabase_key=SUPABASE_ANON_KEY,
    supabase_url=SUPABASE_URL
)


class AnalyticsRequest(BaseModel):
    """Request model for audio analytics"""
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "category": "fitness",
                    "top_n_clusters": 5,
                    "top_k_posts": 3,
                    "similarity_threshold": 0.50
                }
            ]
        }
    )
    
    category: Optional[str] = Field(
        None, 
        description="Filter by category (optional, requires DB column)"
    )
    top_n_clusters: int = Field(
        5, 
        ge=1, 
        le=20,
        description="Number of top-performing clusters to return"
    )
    top_k_posts: Optional[int] = Field(
        None,
        ge=1,
        le=50,
        description="Number of top posts per audio (null = all posts)"
    )
    similarity_threshold: float = Field(
        0.50,
        ge=0.0,
        le=1.0,
        description="Clustering similarity threshold (lower = more clusters)"
    )


@app.get("/")
def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Audio Virality Analytics API",
        "version": "1.0.0",
        "endpoints": {
            "analyze": "POST /api/v1/analyze",
            "categories": "GET /api/v1/categories",
            "stats": "GET /api/v1/stats"
        }
    }


@app.post("/api/v1/analyze")
def analyze_audio_trends(request: AnalyticsRequest):
    """
    Analyze audio trends with optional category filtering.
    
    Returns top-performing audio clusters with viral content insights.
    
    **Parameters:**
    - `category`: Optional category filter (works once DB column is added)
    - `top_n_clusters`: How many top clusters to return (default: 5)
    - `top_k_posts`: Posts per audio (null = all posts, useful for exploration)
    - `similarity_threshold`: Lower = more clusters, higher = fewer clusters
    
    **Example Request:**
```json
    {
      "category": "fitness",
      "top_n_clusters": 3,
      "top_k_posts": 5,
      "similarity_threshold": 0.45
    }
```
    """
    try:
        results = af.process_all_audio_urls(
            category=request.category,
            top_n_clusters=request.top_n_clusters,
            top_k_posts=request.top_k_posts,
            similarity_threshold=request.similarity_threshold
        )
        
        if "error" in results:
            raise HTTPException(status_code=404, detail=results["error"])
        
        return results
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/categories")
def get_categories():
    """
    Get list of available categories.
    
    Returns empty list if category column doesn't exist yet.
    """
    try:
        response = (
            af.supabase.table("instagram_reels")
            .select("category")
            .limit(1000)
            .execute()
        )
        
        # Extract unique categories (handle case where column doesn't exist)
        categories = set()
        for row in response.data:
            if category := row.get("category"):
                categories.add(category)
        
        return {
            "categories": sorted(list(categories)),
            "count": len(categories),
            "note": "Empty if category column not added to database yet"
        }
        
    except Exception as e:
        # Column probably doesn't exist yet
        return {
            "categories": [],
            "count": 0,
            "note": f"Category column not available: {str(e)}"
        }


@app.get("/api/v1/stats")
def get_stats(category: Optional[str] = Query(None, description="Filter by category")):
    """
    Get statistics about available audio data.
    
    **Query Parameters:**
    - `category`: Optional category filter
    
    **Example:** `/api/v1/stats?category=fitness`
    """
    try:
        query = af.supabase.table("instagram_reels").select("audio_url, category")
        
        if category:
            try:
                query = query.eq("category", category)
            except Exception:
                pass  # Category column doesn't exist yet
        
        response = query.execute()
        
        unique_audios = len(set(
            row["audio_url"] 
            for row in response.data 
            if row.get("audio_url")
        ))
        total_posts = len(response.data)
        
        return {
            "category": category,
            "unique_audios": unique_audios,
            "total_posts": total_posts,
            "avg_posts_per_audio": round(total_posts / unique_audios, 2) if unique_audios > 0 else 0
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)