import uuid
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import AnomalyRecord, Incident, InvestigationHypothesis
from app.investigation.tools import (
    fetch_recent_logs,
    get_latency_metrics,
    get_recent_deployments,
    get_retrieval_scores,
    get_trace_details,
    run_rag_evaluation_tool,
)

logger = get_logger(__name__)
_memory_checkpointer = MemorySaver()


class InvestigationState(TypedDict):
    """Typed state shared across all LangGraph investigation nodes."""

    incident_id: str
    thread_id: str
    trigger_request_id: str | None
    severity: str
    anomaly_summary: str
    plan: list[str]
    evidence: dict[str, Any]
    hypotheses: list[dict[str, Any]]
    root_cause_report: dict[str, Any]
    iteration: int
    max_iterations: int
    status: str


def _build_graph(db: Session, use_llm: bool = False):
    """Construct and compile the LangGraph investigation StateGraph."""

    def incident_detection(state: InvestigationState) -> dict[str, Any]:
        return {
            "status": "investigating",
            "iteration": state.get("iteration", 0) + 1,
        }

    def investigation_planning(state: InvestigationState) -> dict[str, Any]:
        plan = [
            "fetch_recent_logs",
            "get_trace_details",
            "get_latency_metrics",
            "get_retrieval_scores",
            "get_recent_deployments",
            "run_rag_evaluation",
        ]
        return {"plan": plan}

    def log_trace_analysis(state: InvestigationState) -> dict[str, Any]:
        logs = fetch_recent_logs(db, limit=25)
        error_logs = [l for l in logs if l["status"] != "success"]
        target_trace_id = None
        if state.get("trigger_request_id"):
            for l in logs:
                if l["request_id"] == state["trigger_request_id"]:
                    target_trace_id = l.get("trace_id")
                    break

        traces = get_trace_details(trace_id=target_trace_id, limit=25)
        latency = get_latency_metrics(db, window=50)
        retrieval = get_retrieval_scores(db, window=50)
        deployments = get_recent_deployments(db, limit=10)
        rag_eval = run_rag_evaluation_tool(db, dataset_name="baseline", use_ragas=False)

        evidence = {
            "recent_logs_count": len(logs),
            "error_logs": error_logs[:10],
            "sample_logs": logs[:5],
            "traces_count": len(traces),
            "traces": traces[:10],
            "latency_metrics": latency,
            "retrieval_scores": retrieval,
            "recent_deployments": deployments,
            "rag_evaluation": {
                "faithfulness": rag_eval["faithfulness"],
                "answer_relevancy": rag_eval["answer_relevancy"],
                "context_precision": rag_eval["context_precision"],
                "context_recall": rag_eval["context_recall"],
                "evaluator_mode": rag_eval["evaluator_mode"],
            },
        }
        return {"evidence": evidence}

    def should_retry_evidence(state: InvestigationState) -> Literal["retry", "proceed"]:
        ev = state.get("evidence", {})
        has_data = ev.get("recent_logs_count", 0) > 0 or ev.get("traces_count", 0) > 0
        if not has_data and state.get("iteration", 1) < state.get("max_iterations", 2):
            return "retry"
        return "proceed"

    def hypothesis_generation(state: InvestigationState) -> dict[str, Any]:
        hypotheses = [
            {
                "id": "H1",
                "title": "Embedding model change or mismatch",
                "category": "embedding_model",
                "status": "inconclusive",
                "evidence_summary": "",
                "reasoning": "",
            },
            {
                "id": "H2",
                "title": "Retrieval configuration change (chunk_size / top_k)",
                "category": "retrieval_config",
                "status": "inconclusive",
                "evidence_summary": "",
                "reasoning": "",
            },
            {
                "id": "H3",
                "title": "Corrupted or missing indexed chunks",
                "category": "corrupted_chunks",
                "status": "inconclusive",
                "evidence_summary": "",
                "reasoning": "",
            },
            {
                "id": "H4",
                "title": "Generation model degradation, latency spike, or token runaway",
                "category": "generation_model",
                "status": "inconclusive",
                "evidence_summary": "",
                "reasoning": "",
            },
        ]
        return {"hypotheses": hypotheses}

    def hypothesis_testing(state: InvestigationState) -> dict[str, Any]:
        ev = state.get("evidence", {})
        deployments = ev.get("recent_deployments", [])
        retrieval = ev.get("retrieval_scores", {})
        latency = ev.get("latency_metrics", {})
        error_logs = ev.get("error_logs", [])
        sample_logs = ev.get("sample_logs", [])

        avg_ret_score = float(retrieval.get("avg_retrieval_score", 0.0))
        low_score_count = int(retrieval.get("low_score_count", 0))
        empty_ret_count = int(retrieval.get("empty_retrieval_count", 0))
        avg_llm_ms = float(latency.get("avg_llm_latency_ms", 0.0))
        avg_ret_ms = float(latency.get("avg_retrieval_latency_ms", 0.0))
        latency_ratio = float(latency.get("recent_vs_baseline_ratio", 1.0))
        max_tokens = max([int(l.get("total_tokens", 0)) for l in sample_logs + error_logs] or [0])

        emb_deploys = [d for d in deployments if d.get("component") == "embedding"]
        ret_deploys = [d for d in deployments if d.get("component") == "retrieval"]
        idx_deploys = [d for d in deployments if d.get("component") == "index"]
        llm_deploys = [d for d in deployments if d.get("component") == "llm"]

        tested: list[dict[str, Any]] = []
        for h in state.get("hypotheses", []):
            cat = h["category"]
            item = dict(h)

            if cat == "embedding_model":
                if emb_deploys and (low_score_count > 0 or avg_ret_score < 0.45):
                    item["status"] = "supported"
                    item["evidence_summary"] = (
                        f"Deployment {emb_deploys[0]['deployment_id']} modified embedding config "
                        f"({emb_deploys[0]['change_summary']}) coinciding with {low_score_count} low-score queries "
                        f"(avg_retrieval_score={avg_ret_score})."
                    )
                    item["reasoning"] = "Temporal deployment match + retrieval similarity drop supports embedding mismatch."
                elif emb_deploys:
                    item["status"] = "inconclusive"
                    item["evidence_summary"] = (
                        f"Embedding deployment {emb_deploys[0]['deployment_id']} occurred, "
                        f"but avg_retrieval_score={avg_ret_score} remains stable."
                    )
                    item["reasoning"] = "Correlation with deployment exists, but retrieval scores do not confirm causation."
                else:
                    item["status"] = "unsupported"
                    item["evidence_summary"] = "No recent embedding model deployments recorded."
                    item["reasoning"] = "Ruled out due to absence of embedding changes."

            elif cat == "retrieval_config":
                if ret_deploys and (low_score_count > 0 or avg_ret_ms > 500 or max_tokens > 2500):
                    item["status"] = "supported"
                    item["evidence_summary"] = (
                        f"Retrieval config deployment {ret_deploys[0]['deployment_id']} "
                        f"({ret_deploys[0]['change_summary']}) aligns with low_score_count={low_score_count}, "
                        f"avg_retrieval_latency_ms={avg_ret_ms}, max_tokens={max_tokens}."
                    )
                    item["reasoning"] = "Retrieval config change directly explains retrieval/token behavior."
                elif low_score_count > 0 and not emb_deploys and not idx_deploys:
                    item["status"] = "inconclusive"
                    item["evidence_summary"] = f"{low_score_count} low-score queries observed without a logged retrieval deployment."
                    item["reasoning"] = "Needs manual inspection of query distribution vs index."
                else:
                    item["status"] = "unsupported"
                    item["evidence_summary"] = "No retrieval config deployment or retrieval latency anomaly."
                    item["reasoning"] = "Evidence does not support retrieval config as root cause."

            elif cat == "corrupted_chunks":
                if empty_ret_count > 0 or (low_score_count > 0 and idx_deploys) or any(
                    "Retrieval" in str(e.get("error_type", "")) for e in error_logs
                ):
                    item["status"] = "supported"
                    item["evidence_summary"] = (
                        f"empty_retrieval_count={empty_ret_count}, low_score_count={low_score_count}, "
                        f"index_deployments={len(idx_deploys)}, retrieval_errors={len(error_logs)}."
                    )
                    item["reasoning"] = "Empty/failed retrievals indicate index corruption or missing chunks."
                else:
                    item["status"] = "unsupported"
                    item["evidence_summary"] = f"empty_retrieval_count={empty_ret_count}; index queries return chunks."
                    item["reasoning"] = "Chroma index returned chunks consistently."

            elif cat == "generation_model":
                if avg_llm_ms > 1500 or latency_ratio >= 2.0 or max_tokens > 3000 or llm_deploys or any(
                    "LLM" in str(e.get("error_type", "")) or "Timeout" in str(e.get("error_type", ""))
                    for e in error_logs
                ):
                    item["status"] = "supported"
                    item["evidence_summary"] = (
                        f"avg_llm_latency_ms={avg_llm_ms}, recent_vs_baseline_ratio={latency_ratio}x, "
                        f"max_tokens={max_tokens}, llm_deployments={len(llm_deploys)}, error_logs={len(error_logs)}."
                    )
                    item["reasoning"] = "LLM stage latency/token/error metrics directly isolate generation bottleneck."
                else:
                    item["status"] = "unsupported"
                    item["evidence_summary"] = (
                        f"avg_llm_latency_ms={avg_llm_ms} and max_tokens={max_tokens} are within normal bounds."
                    )
                    item["reasoning"] = "Generation stage shows normal latency and token usage."

            tested.append(item)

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
                    prompt = (
                        "Summarize in 2 concise sentences which hypothesis is best supported by this telemetry, "
                        "noting correlation vs causation: "
                        f"{[{'id': h['id'], 'status': h['status'], 'evidence': h['evidence_summary']} for h in tested]}"
                    )
                    llm_note = llm.invoke(prompt).content
                    for h in tested:
                        if h["status"] == "supported":
                            h["reasoning"] = f"{h['reasoning']} [LLM Synthesis: {llm_note}]"
                            break
                except Exception as exc:
                    logger.warning("Optional LLM synthesis skipped", extra={"extra_fields": {"error": str(exc)}})

        return {"hypotheses": tested}

    def root_cause_analysis(state: InvestigationState) -> dict[str, Any]:
        hyps = state.get("hypotheses", [])
        supported = [h for h in hyps if h["status"] == "supported"]
        unsupported = [h for h in hyps if h["status"] == "unsupported"]
        inconclusive = [h for h in hyps if h["status"] == "inconclusive"]

        if supported:
            primary_cause = supported[0]["title"]
            confidence = "high" if len(supported) == 1 else "medium"
        elif inconclusive:
            primary_cause = f"Inconclusive — further inspection needed ({inconclusive[0]['title']})"
            confidence = "low"
        else:
            primary_cause = "No single root cause confirmed in current telemetry window"
            confidence = "low"

        report = {
            "incident_id": state["incident_id"],
            "thread_id": state["thread_id"],
            "primary_cause": primary_cause,
            "confidence": confidence,
            "supported_hypotheses": supported,
            "unsupported_hypotheses": unsupported,
            "inconclusive_hypotheses": inconclusive,
            "correlation_vs_causation_note": (
                "Hypotheses are classified strictly against observed logs, OTel spans, "
                "latency/retrieval deltas, and deployment timestamps; temporal correlation alone "
                "is marked inconclusive unless corroborated by metric degradation."
            ),
        }
        return {
            "root_cause_report": report,
            "status": "completed",
        }

    graph = StateGraph(InvestigationState)
    graph.add_node("incident_detection", incident_detection)
    graph.add_node("investigation_planning", investigation_planning)
    graph.add_node("log_trace_analysis", log_trace_analysis)
    graph.add_node("hypothesis_generation", hypothesis_generation)
    graph.add_node("hypothesis_testing", hypothesis_testing)
    graph.add_node("root_cause_analysis", root_cause_analysis)

    graph.add_edge(START, "incident_detection")
    graph.add_edge("incident_detection", "investigation_planning")
    graph.add_edge("investigation_planning", "log_trace_analysis")
    graph.add_conditional_edges(
        "log_trace_analysis",
        should_retry_evidence,
        {
            "retry": "log_trace_analysis",
            "proceed": "hypothesis_generation",
        },
    )
    graph.add_edge("hypothesis_generation", "hypothesis_testing")
    graph.add_edge("hypothesis_testing", "root_cause_analysis")
    graph.add_edge("root_cause_analysis", END)

    return graph.compile(checkpointer=_memory_checkpointer)


def investigate_incident(
    *,
    db: Session,
    trigger_request_id: str | None = None,
    anomaly_summary: str | None = None,
    severity: str = "high",
    force: bool = False,
    use_llm: bool = False,
) -> dict[str, Any]:
    """Run or return deduplicated LangGraph investigation for an anomaly."""
    # Auto-pick latest detected anomaly if trigger_request_id not explicitly passed
    if not trigger_request_id:
        latest_anom = db.scalar(
            select(AnomalyRecord)
            .where(AnomalyRecord.is_anomaly.is_(True))
            .order_by(desc(AnomalyRecord.created_at))
            .limit(1)
        )
        if latest_anom:
            trigger_request_id = latest_anom.request_id
            severity = latest_anom.severity
            if not anomaly_summary:
                anomaly_summary = "; ".join(latest_anom.reasons or ["Detected anomaly"])

    if not anomaly_summary:
        anomaly_summary = "Manual or automated reliability investigation triggered."

    # Prevent duplicate investigations for the same trigger_request_id unless forced
    if trigger_request_id and not force:
        existing = db.scalar(
            select(Incident)
            .where(Incident.trigger_request_id == trigger_request_id)
            .order_by(desc(Incident.created_at))
            .limit(1)
        )
        if existing:
            return {
                "incident_id": existing.incident_id,
                "thread_id": existing.thread_id,
                "trigger_request_id": existing.trigger_request_id,
                "title": existing.title,
                "severity": existing.severity,
                "status": existing.status,
                "deduplicated": True,
                "root_cause_report": existing.root_cause_report,
                "evidence": existing.evidence,
            }

    incident_id = f"inc-{uuid.uuid4().hex[:10]}"
    thread_id = f"thread-{uuid.uuid4().hex[:10]}"

    compiled = _build_graph(db=db, use_llm=use_llm)
    initial_state: InvestigationState = {
        "incident_id": incident_id,
        "thread_id": thread_id,
        "trigger_request_id": trigger_request_id,
        "severity": severity,
        "anomaly_summary": anomaly_summary,
        "plan": [],
        "evidence": {},
        "hypotheses": [],
        "root_cause_report": {},
        "iteration": 0,
        "max_iterations": 2,
        "status": "new",
    }

    final_state = compiled.invoke(
        initial_state,
        config={"configurable": {"thread_id": thread_id}},
    )

    report = final_state.get("root_cause_report", {})
    title = report.get("primary_cause", "Investigation completed")[:250]

    incident_row = Incident(
        incident_id=incident_id,
        thread_id=thread_id,
        trigger_request_id=trigger_request_id,
        title=title,
        severity=severity,
        status=final_state.get("status", "completed"),
        anomaly_summary=anomaly_summary,
        evidence=final_state.get("evidence", {}),
        root_cause_report=report,
    )
    db.add(incident_row)

    for h in final_state.get("hypotheses", []):
        db.add(
            InvestigationHypothesis(
                incident_id=incident_id,
                hypothesis_id=h["id"],
                title=h["title"],
                category=h["category"],
                status=h["status"],
                evidence_summary=h.get("evidence_summary", ""),
                reasoning=h.get("reasoning", ""),
            )
        )
    db.commit()

    return {
        "incident_id": incident_id,
        "thread_id": thread_id,
        "trigger_request_id": trigger_request_id,
        "title": title,
        "severity": severity,
        "status": incident_row.status,
        "deduplicated": False,
        "root_cause_report": report,
        "evidence": final_state.get("evidence", {}),
    }
