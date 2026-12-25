"""Query-time selection of explicit, dated user preferences from raw evidence."""
from __future__ import annotations

import re

from guga.memory.time_utils import parse_datetime
from guga.types import MemoryHit


# Keep independent facts separate from batch summaries with invalid event links.
# Slot recognition deliberately requires a first-person declaration.
_SLOTS = {
    "drink": (r"喝|饮料|饮品", r"茶|咖啡|美式|果汁|可乐|牛奶|汽水|乌龙"),
    "food": (r"吃|食物|菜品", r"饭|面条|披萨|饺子|火锅"),
    "color": (r"颜色|色彩", r"色"),
}
_HISTORY = re.compile(r"以前|过去|曾经|之前|原来|最初|变化|历史|当时|上次")
_FAVORITE = re.compile(r"最(?:喜欢|爱|偏爱)(?:的)?")
_QUESTION = re.compile(r"[?？]|什么|哪种|哪个|多少|怎么|是否|吗$")


def preference_fact(text: str, slot: str) -> str:
    """Extract only the matching clause, never reactivate a mixed event summary."""
    topic, suffix = _SLOTS[slot]
    for sentence in re.split(r"[。；;！!]", text.strip()):
        if not re.match(r"^我(?:现在|平时|目前|最近|一直|已经|从今天起|最|偏好|的最)", sentence):
            continue
        if _HISTORY.search(sentence) or _QUESTION.search(sentence):
            continue
        if re.search(r"如果|假如|比如|转述|引用|他说|她说|我猜|我觉得|不确定|不再最|不喜欢|以后想", sentence):
            continue
        for clause in re.split(r"[，,]", sentence):
            match = _FAVORITE.search(clause)
            if not match or not re.fullmatch(r"(?:我)?(?:现在|平时|目前|最近|一直|的)*", clause[:match.start()]):
                continue
            value = clause[match.end():]
            if value and (re.match(topic, value) or re.search(f"(?:{suffix})$", value)):
                return clause
    return ""


def current_preference(query: str, records: list[dict], current_ids: set[str]) -> MemoryHit | None:
    focus = " ".join(part for part in re.split(r"[。？?！!，,、]", query) if _FAVORITE.search(part))
    self_reference = re.search(r"我(?:现在|平时|目前|最近|一直|的)*最", query)
    shared_subject = "我的" in query and re.search(r"(和|以及)现在最", focus)
    if _HISTORY.search(query) or not focus or not (self_reference or shared_subject):
        return None
    focus = re.sub(r"^.*(?:和|以及)(?=现在最)", "", focus)
    slots = [key for key, (topic, _) in _SLOTS.items() if re.search(topic, focus)]
    if len(slots) != 1:
        return None
    versions = []
    for row in records:
        if row["type"] != "conversation_turn" or row["id"] in current_ids:
            continue
        fact = preference_fact(row["summary"], slots[0])
        if not fact:
            continue
        # Relative dates such as "today" resolve to midnight. User declarations
        # take effect in message order, not at the beginning of that day.
        effective = parse_datetime(row["created_at"] or row["valid_at"])
        if effective:
            versions.append((effective, row, fact))
    if not versions:
        return None
    versions.sort(key=lambda pair: pair[0])
    effective, latest, fact = versions[-1]
    return MemoryHit(
        id=latest["id"], summary=fact, memory_type="conversation_turn",
        source_session_id=latest["source_session_id"], source_message_ids=latest["source_message_ids"],
        created_at=latest["created_at"], valid_at=effective.isoformat(), retention=latest["retention"],
        memory_strength=latest["memory_strength"], last_recalled_at=latest["last_recalled_at"],
        score=latest["retention"] ** 0.5, score_source="current_preference",
        score_components={"slot": slots[0], "supersedes": ",".join(row["id"] for _, row, _ in versions[:-1])},
    )


def rank_evidence(hits: list[MemoryHit], query: str, preference: MemoryHit | None) -> list[MemoryHit]:
    if preference:
        replaced = set(str(preference.score_components["supersedes"]).split(","))
        hits = [h for h in hits if h.id not in replaced and h.id != preference.id]
        hits.append(preference)
    historical = _HISTORY.search(query)
    for hit in hits:
        if historical or hit.is_current_turn or hit.memory_type != "conversation_turn":
            continue
        first = re.split(r"[。！!]", hit.summary)[0]
        if re.search(r"[?？]|吗$", first) or re.match(r"^(?:请|帮我|给.+起|用.+写|把.+翻译|说一个)", first):
            hit.score = round(hit.score * .25, 4)
            hit.score_components["question_factor"] = .25
    hits.sort(key=lambda h: h.score, reverse=True)
    best = max((h.score for h in hits if not h.is_current_turn), default=0)
    # Only apply relative relevance pruning to direct questions. Multi-part
    # queries may need supporting evidence from a weaker second topic.
    ratio = .45 if query.count("？") + query.count("?") > 1 else .65
    floor = best * ratio if _QUESTION.search(query) else 0
    seen = set()
    result = []
    for h in hits:
        if h.is_current_turn:
            result.append(h)
            continue
        key = "".join(h.summary.split())
        if h.score < floor or key in seen:
            continue
        seen.add(key)
        result.append(h)
    return result


def distinct_events(hits: list[MemoryHit], query: str, records: dict[str, dict],
                    events: list[dict]) -> list[MemoryHit]:
    """Avoid replaying obsolete schedule turns or copies of a selected event."""
    if _HISTORY.search(query) or not re.search(r"日程|安排|面试|课程|会议|预约|几点|哪天|时间|明天|周[一二三四五六日天]", query):
        return hits
    selected = {h.id for h in hits if h.memory_type == "semantic_event"}
    covered = set()
    for event in events:
        if event.get("id") in selected or event.get("status") == "inactive":
            covered.update(event.get("source_message_ids") or [])
    result = []
    for hit in hits:
        if hit.memory_type == "conversation_turn" and hit.score_source != "current_preference":
            if covered.intersection(hit.source_message_ids):
                continue
        sources = records.get(hit.id, {}).get("sources", [])
        if len(sources) == 1 and sources[0]["type"] == "semantic_event" and sources[0]["id"] in selected:
            continue
        result.append(hit)
    return result
