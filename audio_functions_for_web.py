import os
import time
import json
import hashlib
import requests
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import openl3
from typing import Dict, List, Optional
from collections import defaultdict
from urllib.parse import urlparse
from tempfile import NamedTemporaryFile
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from supabase import create_client
import tensorflow_hub as hub
import traceback


# ✅ Load YAMNet ONCE at module level (like your original code)
print("Loading YAMNet model...")
YAMNET_MODEL = hub.load('https://tfhub.dev/google/yamnet/1')
print("YAMNet loaded!")

class AudioFunctions:
    def __init__(self, assemblyai_api_key: str, openrouter_key: str, base_url: str, supabase_url: str, supabase_key: str,):
        self.ASSEMBLYAI_API_KEY = assemblyai_api_key
        self.OPENROUTER_KEY = openrouter_key
        self.BASE_URL = base_url
        self.supabase = create_client(supabase_url, supabase_key)
    
    # -----------------------------
    # Utilities
    # -----------------------------
    def get_all_audio_urls(self, category: Optional[str] = None) -> list[str]:
        """
        Fetch audio URLs from Supabase, optionally filtered by category.
        
        Works both BEFORE and AFTER category column is added.
        
        Args:
            category: Optional category filter (ignored if column doesn't exist)
            
        Returns:
            List of unique audio URLs
        """
        try:
            query = self.supabase.table("instagram_reels").select("audio_url")
            
            # ✅ Try to add category filter (fails gracefully if column doesn't exist)
            if category:
                try:
                    query = query.eq("category", category)
                except Exception:
                    # Column doesn't exist yet - continue without filter
                    print(f"⚠️ Category filter requested but column doesn't exist yet")
                    pass
            
            response = query.execute()

            if not response.data:
                return []

            return list(set(
                row["audio_url"]
                for row in response.data
                if row.get("audio_url")
            ))
            
        except Exception as e:
            print(f"❌ Error fetching audio URLs: {e}")
            return []
    
    @classmethod
    def download_audio(cls, url: str) -> str:
        parsed = urlparse(url)
        filename = os.path.basename(parsed.path)

        if not filename:
            raise ValueError("Invalid audio URL")

        for attempt in range(3):
            try:
                with requests.get(url, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as f:
                        for chunk in r.iter_content(8192):
                            f.write(chunk)
                        return f.name
            except Exception:
                time.sleep(2)

        raise RuntimeError("Failed to download audio after retries")

    @classmethod
    def compute_audio_id(cls, audio_url: str) -> str:
        return hashlib.sha256(audio_url.encode()).hexdigest()

    # -----------------------------
    # Transcription
    # -----------------------------
    def transcribe_with_assemblyai(self, audio_path: str) -> str:
        headers = {"authorization": self.ASSEMBLYAI_API_KEY}

        with open(audio_path, "rb") as f:
            upload_resp = requests.post(f"{self.BASE_URL}/upload", headers=headers, data=f)
        upload_resp.raise_for_status()
        audio_url = upload_resp.json()["upload_url"]

        transcript_resp = requests.post(f"{self.BASE_URL}/transcript", headers={**headers, "content-type": "application/json"}, json={"audio_url": audio_url})
        transcript_resp.raise_for_status()
        transcript_id = transcript_resp.json()["id"]

        while True:
            r = requests.get(f"{self.BASE_URL}/transcript/{transcript_id}", headers=headers)
            r.raise_for_status()
            data = r.json()

            if data["status"] == "completed":
                return data["text"]

            if data["status"] == "error":
                raise RuntimeError(data["error"])

            time.sleep(2)

    # -----------------------------
    # LLM Content Extraction
    # -----------------------------
    def llm_task_with_deepseek(self, transcript: str) -> Dict:
        """Extract insights with rate limiting"""
        prompt = f"""
        You are a viral short-form content analyst.
        
        Given this transcript:
        {transcript}
        
        Extract trend metrics and return ONLY valid JSON (no markdown, no backticks):
        
        {{
        "hook_text": "first compelling phrase",
        "repeated_phrases": ["phrase1", "phrase2"],
        "caption_templates": ["template1", "template2"],
        "hashtags": ["#tag1", "#tag2"],
        "emotional_triggers": ["humor", "shock"],
        "language_type": "casual"
        }}
        """

        payload = {
            "model": "tngtech/deepseek-r1t2-chimera:free",
            "messages": [{"role": "user", "content": prompt}]
        }

        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Add delay before request
                if attempt > 0:
                    wait_time = 3 ** attempt  # Exponential backoff: 3s, 9s, 27s
                    print(f"      ⏳ Rate limited, waiting {wait_time}s...")
                    time.sleep(wait_time)
                
                r = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.OPENROUTER_KEY}",
                        "Content-Type": "application/json"
                    },
                    json=payload,
                    timeout=30
                )
                
                # Check for rate limit specifically
                if r.status_code == 429:
                    if attempt < max_retries - 1:
                        continue  # Retry with backoff
                    else:
                        print(f"⚠️ LLM rate limit exceeded after {max_retries} attempts")
                        return self._empty_blueprint()
                
                r.raise_for_status()
                
                response_data = r.json()
                
                if 'choices' not in response_data:
                    print(f"⚠️ LLM response missing 'choices': {response_data}")
                    return self._empty_blueprint()
                
                msg_content = response_data["choices"][0]["message"]["content"].strip()
                
                # Remove markdown code fences
                if msg_content.startswith("```"):
                    msg_content = msg_content.split("```")[1]
                    if msg_content.startswith("json"):
                        msg_content = msg_content[4:]
                
                # Add small delay between successful requests
                time.sleep(0.5)  # 500ms between requests
                
                return json.loads(msg_content)
                
            except json.JSONDecodeError as e:
                print(f"⚠️ JSON decode error: {e}")
                return self._empty_blueprint()
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    continue
                print(f"⚠️ LLM request failed after retries: {e}")
                return self._empty_blueprint()
        
        return self._empty_blueprint()

    # Standard empty blueprint
    def _empty_blueprint(self) -> Dict:
        return {
            "hook_text": "",
            "repeated_phrases": [],
            "caption_templates": [],
            "hashtags": [],
            "emotional_triggers": [],
            "language_type": ""
        }

    # -----------------------------
    # Fetch Posts
    # ----------------------------- 
    def fetch_posts_for_audios(self, audio_urls: List[str], category: Optional[str] = None) -> List[Dict]:
        """
        Fetch posts for given audio URLs, optionally filtered by category.
        
        This will work both BEFORE and AFTER the database column is added:
        - If category column exists: filters by category
        - If category column doesn't exist: ignores category parameter
        
        Args:
            audio_urls: List of audio URLs to fetch posts for
            category: Optional category filter (ignored if column doesn't exist)
        """
        posts = []
        for url in audio_urls:
            try:
                query = (
                    self.supabase.table("instagram_reels")
                    .select("caption,reel_url,thumbnail_url,composite_score,avg_views_virality")
                    .eq("audio_url", url)
                )
                
                # ✅ Try to add category filter (fails gracefully if column doesn't exist)
                if category:
                    try:
                        query = query.eq("category", category)
                    except Exception:
                        # Column doesn't exist yet - continue without filter
                        pass
                
                response = query.execute()
                
                if response.data:
                    posts.extend(response.data)
                    
            except Exception as e:
                print(f"⚠️ Error fetching posts for {url[:50]}: {e}")
                continue
        
        return posts

    # -----------------------------
    # Batch Audio Classification
    # -----------------------------
    def classify_all_audios(self, audio_urls: List[str]) -> Dict[str, bool]:
        """
        Classify all audios as music/speech.
        Returns: {audio_url: is_music}
        """
        print("🎵 Classifying audio types...")
        
        classifications = {}
        target_length = 16000 * 3  # 3 seconds at 16kHz
        
        for i, url in enumerate(audio_urls, 1):
            try:
                file_path = self.download_audio(url)
                waveform, _ = librosa.load(file_path, sr=16000, mono=True)
                
                # Normalize length to avoid shape issues
                if len(waveform) < target_length:
                    waveform = np.pad(waveform, (0, target_length - len(waveform)))
                else:
                    waveform = waveform[:target_length]
                
                waveform = waveform.astype(np.float32)
                
                # Use global YAMNET_MODEL to classify
                scores, _, _ = YAMNET_MODEL(waveform)
                scores = scores.numpy()
                
                music_classes = {132, 133}
                top_classes = np.argmax(scores, axis=1)
                music_ratio = np.mean([c in music_classes for c in top_classes])
                
                classifications[url] = music_ratio > 0.4
                
                # Cleanup
                if os.path.exists(file_path):
                    os.remove(file_path)
                    
            except Exception as e:
                print(f"⚠️ Failed to classify {url[:50]}: {e}")
                classifications[url] = False
            
            if i % 5 == 0:
                print(f"  Classified {i}/{len(audio_urls)}")
        
        return classifications

    
    def generate_audio_embedding(self, audio_url: str, is_music: bool) -> np.ndarray:
        """Generate more discriminative audio embedding"""
        file_path = self.download_audio(audio_url)
        
        # Load audio for both OpenL3 and librosa
        audio_sf, sr_sf = sf.read(file_path)
        audio_librosa, sr_librosa = librosa.load(file_path, sr=22050, duration=30)
        
        # 1. OpenL3 embedding
        content_type = "music" if is_music else "env"
        emb, _ = openl3.get_audio_embedding(
            audio_sf,
            sr_sf,
            content_type=content_type,
            embedding_size=512,
            hop_size=0.1,
            center=True,
            verbose=False
        )
        
        openl3_mean = emb.mean(axis=0).astype(np.float32)
        openl3_std = emb.std(axis=0).astype(np.float32)
        
        # 2. Audio features
        chroma = librosa.feature.chroma_cqt(y=audio_librosa, sr=sr_librosa)
        chroma_mean = chroma.mean(axis=1).astype(np.float32)
        
        mfcc = librosa.feature.mfcc(y=audio_librosa, sr=sr_librosa, n_mfcc=20)
        mfcc_mean = mfcc.mean(axis=1).astype(np.float32)
        mfcc_std = mfcc.std(axis=1).astype(np.float32)
        
        # Spectral features
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=audio_librosa, sr=sr_librosa)))
        spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=audio_librosa, sr=sr_librosa)))
        spectral_bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=audio_librosa, sr=sr_librosa)))
        zero_crossing = float(np.mean(librosa.feature.zero_crossing_rate(audio_librosa)))
        tempo, _ = librosa.beat.beat_track(y=audio_librosa, sr=sr_librosa)
        tempo = float(tempo)
        
        spectral_features = np.array([
            spectral_centroid / 10000.0,
            spectral_rolloff / 10000.0,
            spectral_bandwidth / 10000.0,
            zero_crossing,
            tempo / 200.0
        ], dtype=np.float32)
        
        # Combine
        combined = np.concatenate([
            openl3_mean,
            openl3_std,
            chroma_mean,
            mfcc_mean,
            mfcc_std,
            spectral_features
        ])
        
        if os.path.exists(file_path):
            os.remove(file_path)
        
        return combined.astype(np.float32)

    # -----------------------------
    # Parquet Store
    # -----------------------------
    def load_embedding_store(self, path: str) -> pd.DataFrame:
        if os.path.exists(path):
            return pd.read_parquet(path)

        return pd.DataFrame(
            columns=["audio_id", "audio_url", "embedding", "cluster_id"]
        )

    def save_embedding_store(self, df: pd.DataFrame, path: str):
        df.to_parquet(path, index=False)

    # -----------------------------
    # Clustering
    # -----------------------------
    def assign_cluster(self, embedding: np.ndarray, store: pd.DataFrame, similarity_threshold: float = 0.85) -> str:
        """Assign cluster based on centroid similarity"""
        
        embedding = normalize(embedding.reshape(1, -1))[0]
        
        if len(store) == 0:
            print("      → First audio, creating cluster_0")
            return "cluster_0"
        
        # Calculate centroids per cluster
        cluster_centroids = {}
        for cluster_id in store["cluster_id"].unique():
            cluster_rows = store[store["cluster_id"] == cluster_id]
            cluster_embeddings = np.vstack(cluster_rows["embedding"].apply(np.array).values)
            
            cluster_embeddings_normalized = normalize(cluster_embeddings)
            centroid = cluster_embeddings_normalized.mean(axis=0)
            cluster_centroids[cluster_id] = centroid
        
        # Compare against all centroids
        centroid_ids = list(cluster_centroids.keys())
        centroid_embeddings = np.vstack([cluster_centroids[cid] for cid in centroid_ids])
        
        similarities = cosine_similarity([embedding], centroid_embeddings)[0]
        best_idx = np.argmax(similarities)
        best_similarity = similarities[best_idx]
        
        # ✅ ADD DEBUG INFO
        print(f"      → Existing clusters: {centroid_ids}")
        print(f"      → Best match: {centroid_ids[best_idx]} (similarity: {best_similarity:.3f})")
        print(f"      → Threshold: {similarity_threshold}")
        
        if best_similarity >= similarity_threshold:
            print(f"      → Assigned to existing cluster: {centroid_ids[best_idx]}")
            return centroid_ids[best_idx]
        
        # Create new cluster
        existing_ids = store["cluster_id"].str.replace("cluster_", "").astype(int)
        next_id = existing_ids.max() + 1 if len(existing_ids) > 0 else 0
        new_cluster = f"cluster_{next_id}"
        print(f"      → Created new cluster: {new_cluster}")
        return new_cluster

    # -----------------------------
    # Processing Pipeline
    # -----------------------------   
    def _process_music_with_store(self, audio_url: str, store: pd.DataFrame, category: Optional[str] = None, top_k_posts: Optional[int] = None) -> Dict:
        """Process music audio using pre-loaded store"""
        try:
            embedding = self.generate_audio_embedding(audio_url, is_music=True)
            cluster_id = self.assign_cluster(embedding, store)
            
            audio_id = self.compute_audio_id(audio_url)
            if audio_id not in store["audio_id"].values:
                store.loc[len(store)] = {
                    "audio_id": audio_id,
                    "audio_url": audio_url,
                    "embedding": embedding.flatten().tolist(),
                    "cluster_id": cluster_id
                }
            
            # Fetch posts (with category filter if DB supports it)
            posts = self.fetch_posts_for_audios([audio_url], category=category)
            
            # ✅ Sort all posts by score
            sorted_posts = sorted(
                posts, 
                key=lambda x: x.get("composite_score", 0), 
                reverse=True
            )
            
            # ✅ Apply limit only if top_k_posts is specified
            if top_k_posts is not None:
                top_posts = sorted_posts[:top_k_posts]
            else:
                top_posts = sorted_posts  # Return all
            
            return {
                "type": "music",
                "audio_url": audio_url,
                "cluster_id": cluster_id,
                "top_posts": top_posts
            }
            
        except Exception as e:
            return {"audio_url": audio_url, "error": f"Music: {str(e)}"}

    
    def _process_speech_with_store(self, audio_url: str, store: pd.DataFrame, category: Optional[str] = None, top_k_posts: Optional[int] = None) -> Dict:
        """Process speech audio using pre-loaded store"""
        try:
            audio_path = self.download_audio(audio_url)
            transcript = self.transcribe_with_assemblyai(audio_path)
            
            embedding = self.generate_audio_embedding(audio_url, is_music=False)
            cluster_id = self.assign_cluster(embedding, store)
            
            audio_id = self.compute_audio_id(audio_url)
            if audio_id not in store["audio_id"].values:
                store.loc[len(store)] = {
                    "audio_id": audio_id,
                    "audio_url": audio_url,
                    "embedding": embedding.flatten().tolist(),
                    "cluster_id": cluster_id
                }
            
            # Fetch posts (with category filter if DB supports it)
            posts = self.fetch_posts_for_audios([audio_url], category=category)
            
            # ✅ Sort all posts by score
            sorted_posts = sorted(
                posts,
                key=lambda x: x.get("composite_score", 0),
                reverse=True
            )
            
            # ✅ Apply limit only if top_k_posts is specified
            if top_k_posts is not None:
                top_posts = sorted_posts[:top_k_posts]
            else:
                top_posts = sorted_posts  # Return all
            
            return {
                "type": "speech",
                "audio_url": audio_url,
                "cluster_id": cluster_id,
                "transcript": transcript,
                "top_posts": top_posts
            }
            
        except Exception as e:
            return {"audio_url": audio_url, "error": f"Speech: {str(e)}"}

    def _aggregate_clusters(self, results: List[Dict], top_n: int, content_type: str = "music") -> Dict:
        """
        Group results by cluster and call LLM once per cluster.
        
        Args:
            content_type: "music" or "speech" - determines what to extract from
        """
        if not results:
            return {"total_clusters": 0, "clusters": []}
        
        clusters = defaultdict(list)
        for result in results:
            cluster_id = result.get("cluster_id", "unknown")
            clusters[cluster_id].append(result)
        
        cluster_summaries = []
        
        for cluster_id, audios in clusters.items():
            all_scores = []
            content_for_llm = []  # ✅ Collect content to analyze
            
            for audio in audios:
                # Collect scores
                for post in audio.get("top_posts", []):
                    score = post.get("composite_score", 0)
                    if score:
                        all_scores.append(score)
                
                # ✅ Collect content based on type
                if content_type == "music":
                    # For music: use captions from top posts
                    for post in audio.get("top_posts", []):
                        if caption := post.get("caption", ""):
                            content_for_llm.append(caption)
                else:
                    # For speech: use transcripts
                    if transcript := audio.get("transcript", ""):
                        content_for_llm.append(transcript)
            
            avg_score = np.mean(all_scores) if all_scores else 0
            
            # ✅ Call LLM ONCE per cluster with combined content
            print(f"\n   🤖 Calling LLM for {cluster_id} ({len(content_for_llm)} items)...")
            
            if content_for_llm:
                # Take top 5 pieces of content
                combined_content = "\n\n---\n\n".join(content_for_llm[:5])
                
                # Add delay to respect rate limits
                time.sleep(2)  # 2 seconds between cluster-level calls
                
                insights = self.llm_task_with_deepseek(combined_content)
            else:
                insights = self._empty_blueprint()
            
            # Sort audios by performance
            sorted_audios = sorted(
                audios,
                key=lambda a: max(
                    (p.get("composite_score", 0) for p in a.get("top_posts", [])),
                    default=0
                ),
                reverse=True
            )
            
            cluster_summaries.append({
                "cluster_id": cluster_id,
                "audio_count": len(audios),
                "avg_composite_score": round(avg_score, 2),
                "total_posts": sum(len(a.get("top_posts", [])) for a in audios),
                "representative_audios": sorted_audios[:5],
                "aggregated_blueprint": insights  # ✅ LLM insights for the cluster
            })
        
        # Rank clusters
        cluster_summaries.sort(
            key=lambda x: (x["avg_composite_score"], x["audio_count"]),
            reverse=True
        )
        
        return {
            "total_clusters": len(cluster_summaries),
            "clusters": cluster_summaries[:top_n]
        }

    # -----------------------------
    # Implement Pipeline
    # -----------------------------
    def process_all_audio_urls(self, category: Optional[str] = None, top_n_clusters: int = 5, top_k_posts: Optional[int] = None, similarity_threshold: float = 0.50) -> Dict:
        """
        Process audio URLs with optional category filtering and variable outputs.
        
        Args:
            category: Filter posts by category (requires DB column - gracefully ignored if not present)
            top_n_clusters: Number of top clusters to return (default: 5)
            top_k_posts: Number of top posts per audio (None = all posts)
            similarity_threshold: Clustering similarity threshold (0.0-1.0)
            
        Returns:
            Dict with music/speech clusters and metadata
        """
        audio_urls = self.get_all_audio_urls(category=category)
        
        if not audio_urls:
            return {
                "error": f"No audio URLs found" + (f" for category: {category}" if category else "")
            }
        
        print(f"📊 Found {len(audio_urls)} audio URLs" + (f" (category: {category})" if category else ""))
        
        # Classify
        print("\n🎵 Classifying audio types...")
        classifications = self.classify_all_audios(audio_urls)
        music_count = sum(1 for v in classifications.values() if v)
        speech_count = len(classifications) - music_count
        print(f"   Music: {music_count}, Speech: {speech_count}")
        
        # Load stores
        print("\n📂 Loading embedding stores...")
        music_store = self.load_embedding_store("music_embeddings.parquet")
        speech_store = self.load_embedding_store("speech_embeddings.parquet")
        
        # Process
        music_results = []
        speech_results = []
        errors = []
        
        print(f"\n🔄 Processing audios...")
        
        for i, audio_url in enumerate(audio_urls, 1):
            print(f"[{i}/{len(audio_urls)}] {audio_url[:60]}...")
            
            try:
                is_music = classifications.get(audio_url, False)
                
                if is_music:
                    result = self._process_music_with_store(
                        audio_url, 
                        music_store,
                        category=category,
                        top_k_posts=top_k_posts
                    )
                    if "error" in result:
                        errors.append(result)
                    else:
                        music_results.append(result)
                else:
                    result = self._process_speech_with_store(
                        audio_url, 
                        speech_store,
                        category=category,
                        top_k_posts=top_k_posts
                    )
                    if "error" in result:
                        errors.append(result)
                    else:
                        speech_results.append(result)
                        
            except Exception as e:
                errors.append({"audio_url": audio_url, "error": str(e)})
        
        # Save stores
        print("\n💾 Saving embedding stores...")
        self.save_embedding_store(music_store, "music_embeddings.parquet")
        self.save_embedding_store(speech_store, "speech_embeddings.parquet")
        
        # Aggregate
        print("\n📊 Aggregating clusters...")
        music_clusters = self._aggregate_clusters(music_results, top_n_clusters, "music")
        speech_clusters = self._aggregate_clusters(speech_results, top_n_clusters, "speech")
        
        print(f"\n✅ Complete!")
        print(f"   Music: {len(music_results)} audios, {music_clusters['total_clusters']} clusters")
        print(f"   Speech: {len(speech_results)} audios, {speech_clusters['total_clusters']} clusters")
        
        return {
            "summary": {
                "category_filter": category,
                "total_processed": len(audio_urls),
                "music_count": len(music_results),
                "speech_count": len(speech_results),
                "errors_count": len(errors),
                "posts_per_audio": "all" if top_k_posts is None else top_k_posts
            },
            "music": music_clusters,
            "speech": speech_clusters,
            "errors": errors[:10]
        }