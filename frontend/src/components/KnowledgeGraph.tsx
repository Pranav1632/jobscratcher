"use client";

import { useMemo, useState } from "react";
import type { KnowledgeGraphNode, TalentKnowledgeGraph } from "@/types/brief";

interface KnowledgeGraphProps {
  graph?: TalentKnowledgeGraph;
}

interface PositionedNode extends KnowledgeGraphNode {
  x: number;
  y: number;
}

const CATEGORY_STYLE: Record<
  KnowledgeGraphNode["category"],
  { fill: string; stroke: string; text: string; badge: string; label: string }
> = {
  role: {
    fill: "#0a0a0a",
    stroke: "#0a0a0a",
    text: "#ffffff",
    badge: "bg-neutral-950 text-white",
    label: "Target Role",
  },
  title: {
    fill: "#ffffff",
    stroke: "#0070f3",
    text: "#0a0a0a",
    badge: "bg-sky-50 text-sky-900 border border-sky-200",
    label: "Title Variant",
  },
  skill: {
    fill: "#ffffff",
    stroke: "#10b981",
    text: "#0a0a0a",
    badge: "bg-emerald-50 text-emerald-900 border border-emerald-200",
    label: "Skill",
  },
  employer: {
    fill: "#ffffff",
    stroke: "#f59e0b",
    text: "#0a0a0a",
    badge: "bg-amber-50 text-amber-900 border border-amber-200",
    label: "Employer",
  },
};

function truncateLabel(text: string, max = 18): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export function KnowledgeGraph({ graph }: KnowledgeGraphProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const { positioned, nodeById } = useMemo(() => {
    const rawNodes = graph?.nodes || [];
    const center = rawNodes.find((n) => n.category === "role");
    const titles = rawNodes.filter((n) => n.category === "title");
    const employers = rawNodes.filter((n) => n.category === "employer");
    const skills = rawNodes.filter((n) => n.category === "skill");

    const list: PositionedNode[] = [];
    if (center) {
      list.push({ ...center, x: 460, y: 265 });
    }

    titles.forEach((n, idx) => {
      const startY = 165;
      const span = 225;
      const step = titles.length > 1 ? span / (titles.length - 1) : 0;
      list.push({
        ...n,
        x: 108,
        y: titles.length > 1 ? startY + step * idx : 265,
      });
    });

    employers.forEach((n, idx) => {
      const startX = 110;
      const usableW = 700;
      const step = employers.length > 1 ? usableW / (employers.length - 1) : 0;
      // Stagger alternating employers in two tidy top rows so 5+ employer pills never collide
      const yOffset = employers.length >= 4 && idx % 2 === 1 ? 82 : 34;
      list.push({
        ...n,
        x: employers.length > 1 ? startX + step * idx : 460,
        y: yOffset,
      });
    });

    skills.forEach((n, idx) => {
      const startY = 150;
      const span = 255;
      const step = skills.length > 1 ? span / (skills.length - 1) : 0;
      list.push({
        ...n,
        x: 812,
        y: skills.length > 1 ? startY + step * idx : 265,
      });
    });

    const map = new Map<string, PositionedNode>();
    for (const item of list) {
      map.set(item.id, item);
    }
    return { positioned: list, nodeById: map };
  }, [graph]);

  const edges = graph?.edges || [];

  if (!graph || positioned.length <= 1) {
    return (
      <div className="rounded-lg border border-[#eaeaea] bg-white p-5 text-xs text-neutral-500">
        Not enough connected postings to build the Talent Knowledge Graph.
      </div>
    );
  }

  const activeNode = selectedId ? nodeById.get(selectedId) || null : null;
  const connectedIds = new Set<string>();
  if (selectedId) {
    connectedIds.add(selectedId);
    for (const e of edges) {
      if (e.source === selectedId) connectedIds.add(e.target);
      if (e.target === selectedId) connectedIds.add(e.source);
    }
  }

  return (
    <div className="rounded-lg border border-[#eaeaea] bg-white p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-neutral-950">
            Talent Knowledge Graph (Retrieved Sample)
          </h3>
          <p className="text-xs text-neutral-500">
            Derived from the retrieved posting sample — click or press Enter on any node to isolate connected title variants, employers, and required skills.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          {(["role", "title", "employer", "skill"] as const).map((cat) => (
            <span key={cat} className={`rounded px-2 py-0.5 font-medium ${CATEGORY_STYLE[cat].badge}`}>
              {CATEGORY_STYLE[cat].label}
            </span>
          ))}
        </div>
      </div>

      <figure className="mt-4 overflow-x-auto rounded-lg border border-[#eaeaea] bg-[#fafafa] p-2 vercel-grid-bg">
        <svg
          viewBox="0 0 920 440"
          className="min-w-[780px] w-full"
          role="img"
          aria-label="Interactive Talent Knowledge Graph connecting target role, title variants, employers, and skills"
        >
          {/* Edges */}
          {edges.map((edge, idx) => {
            const src = nodeById.get(edge.source);
            const dst = nodeById.get(edge.target);
            if (!src || !dst) return null;

            const isHighlighted =
              !selectedId || edge.source === selectedId || edge.target === selectedId;
            const isEmployerSkill = edge.relation === "demands_skill";
            const midX = (src.x + dst.x) / 2;
            const midY = (src.y + dst.y) / 2 + (isEmployerSkill ? -18 : 0);
            const d = `M ${src.x} ${src.y} Q ${midX} ${midY} ${dst.x} ${dst.y}`;

            return (
              <path
                key={`${edge.source}-${edge.target}-${idx}`}
                d={d}
                fill="none"
                stroke={isHighlighted ? (isEmployerSkill ? "#0070f3" : "#71717a") : "#e4e4e7"}
                strokeWidth={isHighlighted ? Math.min(3, 1 + edge.weight * 0.25) : 1}
                strokeDasharray={isEmployerSkill ? "4 3" : undefined}
                opacity={isHighlighted ? 0.85 : 0.25}
              />
            );
          })}

          {/* Nodes */}
          {positioned.map((node) => {
            const style = CATEGORY_STYLE[node.category];
            const isDimmed = selectedId !== null && !connectedIds.has(node.id);
            const isSelected = selectedId === node.id;
            const boxW = node.category === "role" ? 196 : 142;
            const boxH = node.category === "role" ? 38 : 28;

            return (
              <g
                key={node.id}
                role="button"
                tabIndex={0}
                aria-pressed={isSelected}
                aria-label={`${CATEGORY_STYLE[node.category].label}: ${node.label} (${node.weight} posting references)`}
                transform={`translate(${node.x}, ${node.y})`}
                onClick={() => setSelectedId(isSelected ? null : node.id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setSelectedId(isSelected ? null : node.id);
                  }
                }}
                className="cursor-pointer focus:outline-none"
                opacity={isDimmed ? 0.3 : 1}
              >
                <rect
                  x={-boxW / 2}
                  y={-boxH / 2}
                  width={boxW}
                  height={boxH}
                  rx={6}
                  fill={style.fill}
                  stroke={isSelected ? "#0070f3" : style.stroke}
                  strokeWidth={isSelected ? 2.5 : 1.5}
                />
                <text
                  x={0}
                  y={4}
                  textAnchor="middle"
                  fill={style.text}
                  className="text-[11px] font-medium select-none"
                >
                  {truncateLabel(node.label, node.category === "role" ? 24 : 18)}
                </text>
              </g>
            );
          })}
        </svg>
        <figcaption className="visually-hidden">
          Graph linking {positioned.length} entities across {edges.length} observed relationships.
        </figcaption>
      </figure>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-neutral-600">
        {activeNode ? (
          <div>
            Selected <strong>{activeNode.label}</strong> ({CATEGORY_STYLE[activeNode.category].label}) ·{" "}
            <span className="font-mono">{activeNode.weight}</span> posting reference(s) ·{" "}
            <span className="font-mono">{connectedIds.size - 1}</span> direct connection(s)
          </div>
        ) : (
          <div>
            Showing <span className="font-mono">{positioned.length}</span> nodes and{" "}
            <span className="font-mono">{edges.length}</span> data-traced edges.
          </div>
        )}
        {selectedId && (
          <button
            type="button"
            onClick={() => setSelectedId(null)}
            className="rounded border border-[#eaeaea] bg-white px-2.5 py-1 text-xs font-medium text-neutral-700 hover:bg-neutral-50"
          >
            Clear selection
          </button>
        )}
      </div>
    </div>
  );
}
