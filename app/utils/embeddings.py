"""Semantic relevance scoring & title clustering via Gemini Embeddings + TF-IDF fallback."""

from __future__ import annotations

import concurrent.futures
import logging
import math
import re
from collections import Counter, defaultdict
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import get_settings

logger = logging.getLogger(__name__)


def _cosine_vec(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def _clean_title_key(title: str) -> str:
    cleaned = re.sub(r"\s+", " ", re.sub(r"[|/()\-–]+", " ", title or "")).strip()
    return cleaned[:60] or "Target Role"


def _embed_with_gemini(texts: list[str]) -> list[list[float]] | None:
    """Attempt Gemini embedding batch with bounded timeout and fallback key support."""
    settings = get_settings(require_keys=False)
    if not settings.enable_embeddings or not (settings.google_api_key or settings.google_api_key_fallback):
        return None

    keys = [k for k in [settings.google_api_key, settings.google_api_key_fallback] if k]
    seen_keys: list[str] = []
    for k in keys:
        if k not in seen_keys:
            seen_keys.append(k)

    for api_key in seen_keys:
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            embedder = GoogleGenerativeAIEmbeddings(
                model=settings.gemini_embedding_model,
                google_api_key=api_key,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(embedder.embed_documents, texts)
                vectors = fut.result(timeout=min(12.0, settings.request_timeout_seconds))
            if vectors and len(vectors) == len(texts):
                return vectors
        except Exception as exc:
            logger.info("Gemini embeddings attempt failed, trying next fallback: %s", exc)
    return None


def score_semantic_relevance(
    role: str,
    location: str,
    jobs: list[dict[str, Any]],
    allow_remote_embeddings: bool = True,
) -> dict[str, Any]:
    """Score posting relevance and group title variants semantically.

    Uses Gemini Embeddings when enabled and available, with a fast local scikit-learn
    TF-IDF cosine similarity fallback so offline/rate-limited runs never fail.
    """
    if not jobs:
        return {"method": "none", "scores": {}, "title_clusters": []}

    anchor = f"{role} in {location}".strip()
    docs = [
        f"{job.get('job_title') or ''} — {str(job.get('job_description') or '')[:240]}".strip()
        for job in jobs
    ]

    method = "tfidf-cosine"
    similarities: list[float] = []

    if allow_remote_embeddings:
        vectors = _embed_with_gemini([anchor, *docs])
        if vectors is not None:
            method = "gemini-embeddings"
            anchor_vec = vectors[0]
            similarities = [round(_cosine_vec(anchor_vec, v), 3) for v in vectors[1:]]

    if not similarities:
        try:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
            mat = vec.fit_transform([anchor, *docs])
            sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
            similarities = [round(float(max(0.0, min(1.0, s))), 3) for s in sims]
        except Exception as exc:
            logger.warning("TF-IDF similarity failed, defaulting scores: %s", exc)
            similarities = [0.5] * len(jobs)

    scores: dict[str, float] = {}
    title_counts: Counter[str] = Counter()
    title_sims: defaultdict[str, list[float]] = defaultdict(list)

    for idx, job in enumerate(jobs):
        jid = str(job.get("job_id") or f"idx_{idx}")
        sim = similarities[idx] if idx < len(similarities) else 0.5
        scores[jid] = sim
        tkey = _clean_title_key(str(job.get("job_title") or role))
        title_counts[tkey] += 1
        title_sims[tkey].append(sim)

    clusters = [
        {
            "title": tkey,
            "count": cnt,
            "avg_similarity": round(sum(title_sims[tkey]) / len(title_sims[tkey]), 3),
        }
        for tkey, cnt in title_counts.most_common(6)
    ]

    return {
        "method": method,
        "scores": scores,
        "title_clusters": clusters,
    }
