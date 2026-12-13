"""In-memory Talent Knowledge Graph builder connecting roles, titles, skills, and employers."""

from __future__ import annotations

from typing import Any


def build_talent_knowledge_graph(
    role: str,
    location: str,
    jobs: list[dict[str, Any]],
    skills_by_job: dict[str, list[str]],
    top_skills: list[dict[str, Any]],
    top_employers: list[dict[str, Any]],
    title_clusters: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a graph of connected entities (`nodes` & `edges`) traced to live postings."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    seen_nodes: set[str] = set()

    def _add_node(node_id: str, label: str, category: str, weight: int) -> None:
        if node_id in seen_nodes:
            return
        seen_nodes.add(node_id)
        nodes.append({"id": node_id, "label": label, "category": category, "weight": weight})

    role_id = "role::center"
    _add_node(role_id, f"{role} ({location})", "role", max(1, len(jobs)))

    # 1. Title cluster variants
    for tc in title_clusters[:4]:
        tlabel = str(tc.get("title") or "").strip()
        if not tlabel:
            continue
        tid = f"title::{tlabel.lower()}"
        _add_node(tid, tlabel, "title", int(tc.get("count") or 1))
        edges.append(
            {
                "source": role_id,
                "target": tid,
                "relation": "title_variant",
                "weight": int(tc.get("count") or 1),
            }
        )

    # 2. Top skills
    top_skill_names = {str(s["name"]) for s in top_skills[:6] if s.get("name")}
    for sk in top_skills[:6]:
        sname = str(sk.get("name") or "").strip()
        if not sname:
            continue
        sid = f"skill::{sname.lower()}"
        _add_node(sid, sname, "skill", int(sk.get("count") or 1))
        edges.append(
            {
                "source": role_id,
                "target": sid,
                "relation": "requires_skill",
                "weight": int(sk.get("count") or 1),
            }
        )

    # 3. Top employers & employer -> skill co-occurrence edges
    emp_names = {str(e["name"]) for e in top_employers[:5] if e.get("name")}
    for emp in top_employers[:5]:
        ename = str(emp.get("name") or "").strip()
        if not ename:
            continue
        eid = f"employer::{ename.lower()}"
        _add_node(eid, ename, "employer", int(emp.get("count") or 1))
        edges.append(
            {
                "source": role_id,
                "target": eid,
                "relation": "hired_by",
                "weight": int(emp.get("count") or 1),
            }
        )

    edge_seen: set[tuple[str, str]] = set()
    for job in jobs:
        ename = str(job.get("employer_name") or "").strip()
        if ename not in emp_names:
            continue
        jid = str(job.get("job_id") or "")
        for sk_name in skills_by_job.get(jid, []):
            if sk_name not in top_skill_names:
                continue
            eid = f"employer::{ename.lower()}"
            sid = f"skill::{sk_name.lower()}"
            pair = (eid, sid)
            if pair not in edge_seen:
                edge_seen.add(pair)
                edges.append(
                    {
                        "source": eid,
                        "target": sid,
                        "relation": "demands_skill",
                        "weight": 1,
                    }
                )

    return {"nodes": nodes, "edges": edges}
