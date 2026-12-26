"""Grounded one-sentence summary and follow-up Q&A over the SQLite index.

Every claim comes straight from real database rows, tracks, alerts, and
BM25 + CLIP semantic frame retrieval—never invented prose.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from typing import Any

from rank_bm25 import BM25Okapi

from src.db import blob_to_vec, query_frames


STOPWORDS = {
    "a", "an", "the", "on", "in", "at", "of", "to", "for", "with", "and", "or", "by",
    "is", "are", "was", "were", "be", "been", "this", "that", "it", "from", "as",
    "show", "me", "find", "give", "any", "all", "there", "did", "does", "what",
    "which", "where", "when", "who", "frame", "frames", "video", "clip", "scene",
}


def _pluralize(word: str, count: int) -> str:
    if count == 1:
        return word
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def _content_tokens(text: str) -> list[str]:
    cleaned = "".join(ch if ch.isalnum() else " " for ch in text.lower())
    return [tok for tok in cleaned.split() if len(tok) >= 2 and tok not in STOPWORDS]


def generate_one_sentence_summary(conn: sqlite3.Connection, scenario_id: str) -> str:
    """Build a crisp, factual one-sentence summary from real indexed tracks & alerts."""
    sc = conn.execute("SELECT * FROM scenarios WHERE id = ?", (scenario_id,)).fetchone()
    if not sc:
        return "No indexed scenario found."

    tracks = conn.execute("SELECT * FROM tracks WHERE scenario_id = ?", (scenario_id,)).fetchall()
    alerts = conn.execute("SELECT * FROM alerts WHERE scenario_id = ? AND is_injected = 0", (scenario_id,)).fetchall()
    duration = sc["duration_sec"] or 0.0
    analyzed = sc["analyzed_frames"] or 0
    sampled = sc["sampled_frames"] or 0
    skip_pct = round((1.0 - analyzed / max(1, sampled)) * 100.0) if sampled else 0

    if not tracks:
        return (
            f"Over {duration:.1f}s of patrol footage ({analyzed}/{sampled} keyframes analyzed, "
            f"{skip_pct}% skipped), the agent detected no tracked security subjects and raised {len(alerts)} alert(s)."
        )

    counts = Counter(t["label"] for t in tracks)
    parts = [f"{n} {_pluralize(lbl, n)}" for lbl, n in counts.most_common()]
    subject_str = ", ".join(parts[:-1]) + f" and {parts[-1]}" if len(parts) > 1 else parts[0]

    high_alerts = [a for a in alerts if a["severity"] in {"CRITICAL", "HIGH"}]
    reentry_cnt = sum(1 for t in tracks if t["re_entry_of"])

    tail_bits = []
    if reentry_cnt:
        tail_bits.append(f"flagged {reentry_cnt} possible re-entr{'ies' if reentry_cnt > 1 else 'y'}")
    if high_alerts:
        tail_bits.append(f"raised {len(high_alerts)} high/critical alert(s) out of {len(alerts)} total")
    elif alerts:
        tail_bits.append(f"raised {len(alerts)} advisory alert(s)")
    else:
        tail_bits.append("raised no security alerts")

    return (
        f"Across {duration:.1f}s ({analyzed}/{sampled} keyframes analyzed, {skip_pct}% static skipped), "
        f"the agent tracked {subject_str} and {' and '.join(tail_bits)}."
    )


def answer_question(
    conn: sqlite3.Connection,
    question: str,
    scenario_id: str | None = None,
    text_encoder: Any | None = None,
) -> dict[str, Any]:
    """Answer follow-up questions strictly from indexed frames, tracks, and alerts."""
    q = (question or "").strip()
    ql = q.lower()
    if not q:
        return {"answer": "Ask about objects, vehicles, people, alerts, timestamps, or zones.", "citations": [], "method": "empty"}

    params: tuple[Any, ...] = (scenario_id,) if scenario_id else ()
    where_sc = "WHERE scenario_id = ?" if scenario_id else ""

    tracks = [dict(r) for r in conn.execute(f"SELECT * FROM tracks {where_sc} ORDER BY first_seen_sec", params).fetchall()]
    alerts = [dict(r) for r in conn.execute(f"SELECT * FROM alerts {where_sc} ORDER BY timestamp_sec", params).fetchall()]

    def frame_cite(fid: int | None) -> dict[str, Any] | None:
        if fid is None:
            return None
        row = conn.execute(
            "SELECT frame_id, frame_idx, timestamp_sec, wall_time_hms, caption, annotated_path, image_path FROM frames WHERE frame_id = ?",
            (fid,),
        ).fetchone()
        if not row:
            return None
        return {
            "frame_id": row["frame_id"],
            "frame_idx": row["frame_idx"],
            "timestamp_sec": row["timestamp_sec"],
            "wall_time_hms": row["wall_time_hms"],
            "caption": row["caption"],
            "thumbnail": row["annotated_path"] or row["image_path"],
        }

    # --- Intent 1: Summary / overview ---
    if any(k in ql for k in ["summary", "summarize", "overview", "what happened"]):
        if scenario_id:
            ans = generate_one_sentence_summary(conn, scenario_id)
        else:
            scs = [r["id"] for r in conn.execute("SELECT id FROM scenarios").fetchall()]
            ans = " ".join(generate_one_sentence_summary(conn, sid) for sid in scs)
        cites = [c for c in (frame_cite(t["representative_frame_id"]) for t in tracks[:5]) if c]
        return {"answer": ans, "citations": cites, "method": "sql_summary"}

    # --- Intent 2: Alert / safety / battery / skew / loitering ---
    if any(k in ql for k in ["alert", "alarm", "warning", "loiter", "battery", "skew", "safety", "danger", "incident", "midnight"]):
        if not alerts:
            return {
                "answer": "No alerts were triggered for this scenario under the current rules.",
                "citations": [],
                "method": "sql_alerts",
            }
        lines = [f"Found {len(alerts)} alert(s):"]
        cites: list[dict[str, Any]] = []
        seen_cites: set[int] = set()
        for a in alerts:
            lines.append(f"- [{a['severity']}] {a['title']} at {a['wall_time_hms']} — {a['explanation']}")
            fids = json.loads(a["frame_ids_json"] or "[]")
            if fids and fids[0] not in seen_cites:
                c = frame_cite(fids[0])
                if c:
                    seen_cites.add(fids[0])
                    cites.append(c)
        return {"answer": "\n".join(lines), "citations": cites[:6], "method": "sql_alerts"}

    # --- Intent 3: Re-entry / repeat / twice ---
    if any(k in ql for k in ["twice", "repeat", "again", "re-entry", "reentry", "same car", "same vehicle", "return"]):
        matches = [t for t in tracks if t.get("re_entry_of")]
        if not matches:
            return {
                "answer": "No tracked object exceeded the visual re-entry similarity threshold in this clip.",
                "citations": [],
                "method": "sql_reentry",
            }
        lines = [f"Flagged {len(matches)} possible re-entry candidate(s) (CLIP crop appearance check):"]
        cites = []
        for t in matches:
            lines.append(
                f"- {t['track_id']} ({(t['dominant_attr'] or '') + ' ' + t['label']}) at {t['first_wall_time']} "
                f"resembles {t['re_entry_of']} (cosine similarity {t['re_entry_similarity']:.3f}). "
                "Verify visually—plate OCR is out of scope."
            )
            c = frame_cite(t["representative_frame_id"])
            if c:
                cites.append(c)
        return {"answer": "\n".join(lines), "citations": cites, "method": "sql_reentry"}

    # --- Intent 4: Inventory / "What objects were in the video?" / counts ---
    if any(k in ql for k in ["what objects", "list objects", "how many", "count", "objects were", "vehicles", "cars", "people", "person", "bicycle", "truck"]):
        wanted_labels = [lbl for lbl in ["person", "car", "truck", "bicycle", "bus", "motorcycle"] if lbl in ql or lbl + "s" in ql]
        subset = [t for t in tracks if not wanted_labels or t["label"] in wanted_labels]
        if not subset:
            hint = f" ({', '.join(wanted_labels)})" if wanted_labels else ""
            return {
                "answer": (
                    f"No matching tracked objects{hint} were detected above the confidence threshold "
                    f"in the indexed keyframes."
                ),
                "citations": [],
                "method": "sql_tracks",
            }
        counts = Counter(t["label"] for t in subset)
        header = ", ".join(f"{n} {_pluralize(lbl, n)}" for lbl, n in counts.most_common())
        lines = [f"Tracked {len(subset)} unique object visit(s): {header}."]
        cites = []
        for t in subset:
            zones = json.loads(t["zones_json"] or "[]")
            zstr = zones[0].replace("_", " ") if zones else "unknown zone"
            attr = f"{t['dominant_attr']} " if t.get("dominant_attr") else ""
            funit = "frame" if t["frame_count"] == 1 else "frames"
            lines.append(
                f"- {t['track_id']}: {attr}{t['label']} at {zstr}, "
                f"{t['first_wall_time']}–{t['last_wall_time']} ({t['frame_count']} {funit}, "
                f"dwell {t['dwell_seconds']:.1f}s, avg conf {t['avg_confidence']:.2f})."
            )
            c = frame_cite(t["representative_frame_id"])
            if c:
                cites.append(c)
        return {"answer": "\n".join(lines), "citations": cites[:12], "method": "sql_tracks"}

    # --- Intent 5: Hybrid BM25 + optional CLIP semantic frame retrieval ---
    q_tokens = _content_tokens(q)
    q_emb = text_encoder(q) if text_encoder is not None else None
    if q_emb is not None:
        hits = query_frames(conn, scenario_id=scenario_id, analyzed_only=True, text_query=" ".join(q_tokens), text_embedding=q_emb, limit=4)
        method = "hybrid_clip_bm25"
    else:
        rows = query_frames(conn, scenario_id=scenario_id, analyzed_only=True, limit=500)
        if not rows or not q_tokens:
            return {"answer": "No matching indexed keyframes found for that query.", "citations": [], "method": "bm25_empty"}
        corpus = [
            f"{r['caption']} {' '.join(t['tag'] for t in r['scene_tags'])} "
            f"{' '.join((d['color_attr'] or '') + ' ' + d['label'] + ' ' + (d['zone_label'] or '') for d in r['detections'])} "
            f"{r['wall_time_hms']}"
            for r in rows
        ]
        tokenized = [_content_tokens(c) for c in corpus]
        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(q_tokens)
        # Require at least one real content token hit (prevents stopword false matches)
        ranked = sorted(
            [
                (sc, r)
                for sc, r, doc_toks in zip(scores, rows, tokenized)
                if sc > 0 and any(qt in doc_toks for qt in q_tokens)
            ],
            key=lambda pair: pair[0],
            reverse=True,
        )
        hits = [r for _, r in ranked[:4]]
        method = "bm25_captions"

    if not hits:
        return {
            "answer": (
                f"I searched all indexed keyframes, captions, and detections for '{q}' but found no direct match. "
                "Try asking about cars, people, alerts, re-entries, battery, or a timestamp."
            ),
            "citations": [],
            "method": method,
        }

    lines = [f"Top matching keyframes for '{q}':"]
    cites = []
    for h in hits:
        objs = ", ".join(f"{(d['color_attr'] or '')} {d['label']}".strip() for d in h["detections"]) or "no objects above threshold"
        sim_txt = f" | CLIP sim {h['similarity']:.3f}" if h.get("similarity") is not None else ""
        lines.append(
            f"- Frame #{h['frame_idx']} ({h['wall_time_hms']}, t={h['timestamp_sec']:.1f}s){sim_txt}: "
            f"\"{h['caption']}\" [objects: {objs}]."
        )
        cites.append(
            {
                "frame_id": h["frame_id"],
                "frame_idx": h["frame_idx"],
                "timestamp_sec": h["timestamp_sec"],
                "wall_time_hms": h["wall_time_hms"],
                "caption": h["caption"],
                "thumbnail": h["annotated_path"] or h["image_path"],
            }
        )
    return {"answer": "\n".join(lines), "citations": cites, "method": method}

