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
from app.telemetry import record_api_call, record_llm_usage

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
    fb_keys = settings.google_api_fallback_keys or (
        (settings.google_api_key_fallback,) if settings.google_api_key_fallback else ()
    )
    if not settings.enable_embeddings or not (settings.google_api_key or fb_keys):
        return None

    keys = [k for k in [settings.google_api_key, *fb_keys] if k]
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
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                fut = pool.submit(embedder.embed_documents, texts)
                vectors = fut.result(timeout=min(12.0, settings.request_timeout_seconds))
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            if vectors and len(vectors) == len(texts):
                record_api_call("embeddings", cache_hit=False)
                est_tokens = max(1, sum(len(str(t)) for t in texts) // 4)
                record_llm_usage(settings.gemini_embedding_model, est_tokens, 0, is_estimated=True)
                return vectors
        except Exception as exc:
            logger.info("Gemini embeddings attempt failed, trying next fallback: %s", exc)
    return None


def _cluster_titles_semantically(
    title_counts: Counter[str],
    title_sims: defaultdict[str, list[float]],
    title_vectors: dict[str, list[float]] | None = None,
    similarity_threshold: float = 0.80,
) -> list[dict[str, Any]]:
    """Cluster cleaned titles by cosine similarity (embedding vectors or TF-IDF)."""
    unique_titles = [t for t, _ in title_counts.most_common()]
    if not unique_titles:
        return []

    sim_matrix: list[list[float]] | None = None
    if title_vectors and all(t in title_vectors for t in unique_titles):
        sim_matrix = [
            [_cosine_vec(title_vectors[a], title_vectors[b]) for b in unique_titles]
            for a in unique_titles
        ]
    elif len(unique_titles) > 1:
        try:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, use_idf=False)
            mat = vec.fit_transform(unique_titles)
            sim_matrix = cosine_similarity(mat).tolist()
        except Exception:
            sim_matrix = None

    assigned: set[int] = set()
    clusters: list[dict[str, Any]] = []
    for i, rep_title in enumerate(unique_titles):
        if i in assigned:
            continue
        assigned.add(i)
        group_indices = [i]
        if sim_matrix is not None:
            for j in range(i + 1, len(unique_titles)):
                if j in assigned:
                    continue
                if sim_matrix[i][j] >= similarity_threshold:
                    assigned.add(j)
                    group_indices.append(j)

        variants = [unique_titles[idx] for idx in group_indices]
        total_cnt = sum(title_counts[v] for v in variants)
        all_sims = [s for v in variants for s in title_sims[v]]
        clusters.append(
            {
                "title": rep_title,
                "count": total_cnt,
                "avg_similarity": round(sum(all_sims) / max(1, len(all_sims)), 3),
                "variants": variants,
            }
        )

    clusters.sort(key=lambda c: (-c["count"], -c["avg_similarity"]))
    return clusters[:6]


def score_semantic_relevance(
    role: str,
    location: str,
    jobs: list[dict[str, Any]],
    allow_remote_embeddings: bool = True,
) -> dict[str, Any]:
    """Score posting relevance and cluster title variants semantically.

    Uses Gemini Embeddings when enabled and available, with a fast local scikit-learn
    TF-IDF cosine similarity fallback so offline/rate-limited runs never fail.
    """
    if not jobs:
        return {"method": "none", "scores": {}, "title_clusters": [], "fallback_reason": None}

    anchor = f"{role} in {location}".strip()
    docs = [
        f"{job.get('job_title') or ''} — {str(job.get('job_description') or '')[:240]}".strip()
        for job in jobs
    ]

    method = "tfidf-cosine"
    similarities: list[float] = []
    fallback_reason: str | None = None
    title_vectors: dict[str, list[float]] | None = None

    settings = get_settings(require_keys=False)
    if allow_remote_embeddings and settings.enable_embeddings:
        vectors = _embed_with_gemini([anchor, *docs])
        if vectors is not None:
            method = "gemini-embeddings"
            anchor_vec = vectors[0]
            similarities = [round(_cosine_vec(anchor_vec, v), 3) for v in vectors[1:]]
            # Reuse job vectors averaged per cleaned title for true embedding clustering
            grouped_vecs: defaultdict[str, list[list[float]]] = defaultdict(list)
            for idx, job in enumerate(jobs):
                tkey = _clean_title_key(str(job.get("job_title") or role))
                if idx + 1 < len(vectors):
                    grouped_vecs[tkey].append(vectors[idx + 1])
            title_vectors = {
                tkey: [sum(vals) / len(vals) for vals in zip(*vecs)]
                for tkey, vecs in grouped_vecs.items()
                if vecs
            }
        elif settings.google_api_key or settings.google_api_key_fallback:
            fallback_reason = "Gemini embeddings unavailable; fell back to local TF-IDF cosine similarity."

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

    clusters = _cluster_titles_semantically(
        title_counts=title_counts,
        title_sims=title_sims,
        title_vectors=title_vectors,
    )

    return {
        "method": method,
        "scores": scores,
        "title_clusters": clusters,
        "fallback_reason": fallback_reason,
    }
