import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import Incident, InvestigationHypothesis, RemediationPlan

logger = get_logger(__name__)

_REMEDIATION_CATALOG: dict[str, dict[str, Any]] = {
    "embedding_model": {
        "title": "Rollback embedding model & re-index collection",
        "rationale": (
            "Embedding model mismatch caused vector space drift and a sharp drop in cosine "
            "retrieval similarity. Reverting to the baseline embedding model and re-indexing "
            "restores retrieval precision."
        ),
        "affected_components": ["embeddings", "chroma_vectorstore", "ingestion_pipeline"],
        "suggested_config_changes": {
            "GEMINI_EMBEDDING_MODEL": {"from": "experimental", "to": "models/text-embedding-004"},
            "REINDEX_REQUIRED": True,
        },
    },
    "retrieval_config": {
        "title": "Restore retrieval chunk_size and top_k parameters",
        "rationale": (
            "Recent retrieval configuration changes altered chunk boundaries or top_k, "
            "degrading retrieval relevance and/or inflating prompt token counts."
        ),
        "affected_components": ["retrieval", "text_splitter", "rag_pipeline"],
        "suggested_config_changes": {
            "chunk_size": {"from": "modified", "to": 500},
            "chunk_overlap": {"from": "modified", "to": 80},
            "top_k": {"from": "modified", "to": 4},
        },
    },
    "corrupted_chunks": {
        "title": "Purge corrupted index chunks and re-ingest knowledge base",
        "rationale": (
            "Empty or failed retrievals indicate missing or corrupted chunks in Chroma. "
            "Rebuilding the collection from verified source documents restores coverage."
        ),
        "affected_components": ["chroma_vectorstore", "ingestion_pipeline"],
        "suggested_config_changes": {
            "CHROMA_REBUILD_COLLECTION": True,
            "VERIFY_CHUNK_COUNT": True,
        },
    },
    "generation_model": {
        "title": "Enforce LLM timeout/token caps and stabilize generation model",
        "rationale": (
            "Elevated LLM latency, timeouts, or token spikes isolated to the generation stage. "
            "Applying max_output_tokens, request timeouts, and reverting unstable model changes "
            "restores p95 latency."
        ),
        "affected_components": ["llm_provider", "rag_pipeline", "fastapi_middleware"],
        "suggested_config_changes": {
            "GEMINI_LLM_MODEL": {"from": "unstable", "to": "gemini-2.5-flash"},
            "max_output_tokens": 1024,
            "llm_timeout_seconds": 15,
        },
    },
}


def propose_remediation(
    *,
    db: Session,
    incident_id: str,
    use_llm: bool = False,
) -> dict[str, Any]:
    """Generate a remediation recommendation from an incident's root-cause report."""
    inc = db.scalar(select(Incident).where(Incident.incident_id == incident_id))
    if not inc:
        raise ValueError(f"Incident '{incident_id}' not found")

    hyps = db.scalars(
        select(InvestigationHypothesis).where(InvestigationHypothesis.incident_id == incident_id)
    ).all()

    supported = [h for h in hyps if h.status == "supported"]
    inconclusive = [h for h in hyps if h.status == "inconclusive"]
    target = supported[0] if supported else (inconclusive[0] if inconclusive else None)

    category = target.category if target else "generation_model"
    template = _REMEDIATION_CATALOG.get(category, _REMEDIATION_CATALOG["generation_model"])

    rationale = template["rationale"]
    if target and target.evidence_summary:
        rationale = f"{rationale} Evidence: {target.evidence_summary}"

    if use_llm:
        settings = get_settings()
        if settings.effective_llm_api_key:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                llm = ChatGoogleGenerativeAI(
                    model=settings.gemini_llm_model,
                    google_api_key=settings.effective_llm_api_key,
                    temperature=0.0,
                )
                msg = llm.invoke(
                    f"In 2 sentences, explain why this fix resolves the incident: "
                    f"Title={template['title']}; Evidence={target.evidence_summary if target else inc.anomaly_summary}"
                )
                rationale = f"{rationale} [LLM Rationale: {msg.content}]"
            except Exception as exc:
                logger.warning("Optional LLM remediation rationale skipped", extra={"extra_fields": {"error": str(exc)}})

    rem_id = f"rem-{uuid.uuid4().hex[:10]}"
    plan = RemediationPlan(
        remediation_id=rem_id,
        incident_id=incident_id,
        title=template["title"],
        rationale=rationale,
        affected_components=template["affected_components"],
        suggested_config_changes=template["suggested_config_changes"],
        verification_status="unverified",
        approval_status="pending_approval",
    )
    db.add(plan)
    db.commit()

    return {
        "remediation_id": plan.remediation_id,
        "incident_id": plan.incident_id,
        "title": plan.title,
        "rationale": plan.rationale,
        "affected_components": plan.affected_components,
        "suggested_config_changes": plan.suggested_config_changes,
        "verification_status": plan.verification_status,
        "approval_status": plan.approval_status,
    }
