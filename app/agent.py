import json
import logging
import re
import time

from openai import OpenAI, PermissionDeniedError

from app import catalog, retrieval
from app.config import CHAT_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL
from app.prompts import CODES, SYSTEM_PROMPT

log = logging.getLogger(__name__)

ERROR_REPLY = "Sorry, I hit a problem. Could you tell me the role you're hiring for?"
SHORTLIST_REPLY = "Based on what you've shared, here is a shortlist."
ACTIONS = {"clarify", "recommend", "compare", "refuse"}


def _line(cid, url):
    it = catalog.ITEMS[url]
    return " | ".join([
        cid, it["name"], catalog.test_type(it), ", ".join(it.get("job_levels", [])),
        it.get("duration") or "-", ", ".join(it.get("languages", [])[:5]) or "-",
        it.get("description", "")[:300].replace("\n", " "),
    ])


def _parse(text: str):
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text or ""):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict) and ("action" in obj or "reply" in obj):
            return obj
    return None


def _ask_llm(prompt: str, t0: float):
    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL or None, max_retries=0)
    parse_fails, err = 0, None
    for _ in range(4):
        timeout = min(20, 27 - (time.time() - t0))  # keep the whole turn inside the 30s limit
        if timeout < 3:
            break
        try:
            r = client.chat.completions.create(
                model=CHAT_MODEL, temperature=0, max_tokens=1200, timeout=timeout,
                reasoning_effort="none",  # else hidden reasoning eats the 1200-token budget and the JSON is cut off
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            )
        except PermissionDeniedError as e:  # the gateway randomly answers a bare nginx 403; retry fast
            err = e
            time.sleep(0.3)
            continue
        out = _parse(r.choices[0].message.content)
        if out is not None:
            return out
        parse_fails += 1
        if parse_fails >= 2 or time.time() - t0 >= 10:
            break
    if parse_fails == 0 and err is not None:
        raise err  # never got an answer at all -> generic error reply
    return None  # unparseable -> fallback


def _ids_to_urls(ids, cands):
    urls = []
    for x in ids if isinstance(ids, list) else []:
        m = re.fullmatch(r"\s*C(\d+)\s*", str(x), re.I)
        if m and 1 <= int(m.group(1)) <= len(cands):
            urls.append(cands[int(m.group(1)) - 1])
    return list(dict.fromkeys(urls))


def _respond(reply, urls, end):
    urls = urls[:10]
    names = [catalog.ITEMS[u]["name"] for u in urls]
    low = reply.lower()
    if names and any(n.lower() not in low for n in names):
        # history is the only state: make sure the next turn can rebuild the shortlist
        reply = reply.rstrip() + "\n\n" + "\n".join(f"{i}. {n}" for i, n in enumerate(names, 1))
    return {
        "reply": reply,
        "recommendations": [
            {"name": catalog.ITEMS[u]["name"], "url": u, "test_type": catalog.test_type(catalog.ITEMS[u])}
            for u in urls
        ],
        "end_of_conversation": bool(end and urls),
    }


def handle(messages) -> dict:
    t0 = time.time()
    try:
        msgs = [{"role": m.role, "content": m.content} if hasattr(m, "role") else m for m in messages]
        cands = retrieval.build_candidates(msgs)
        last_asst = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
        shortlist = catalog.find_mentioned(last_asst)

        convo = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in msgs)
        prompt = (
            f"{CODES}\n\nCandidates (id | name | test type | job levels | duration | languages | description):\n"
            + "\n".join(_line(f"C{i}", u) for i, u in enumerate(cands, 1))
            + "\n\nCurrent shortlist: "
            + (", ".join(catalog.ITEMS[u]["name"] for u in shortlist) or "none")
            + f"\n\nConversation:\n{convo}\n\nRespond with the JSON object only."
        )
        out = _ask_llm(prompt, t0)
        if out is None:
            out = {"action": "recommend", "reply": SHORTLIST_REPLY, "items": [], "end_of_conversation": False}

        reply = re.sub(r"\s*\(\s*C\d+(?:\s*,\s*C\d+)*\s*\)", "", str(out.get("reply") or ""))  # ids are internal
        items = _ids_to_urls(out.get("items"), cands)
        action = str(out.get("action", "")).lower()
        if action not in ACTIONS:
            action = "recommend" if items else "clarify"
        end = out.get("end_of_conversation") in (True, "true", "True")

        if action == "clarify" and sum(m["role"] == "user" for m in msgs) >= 4:
            action, reply = "recommend", SHORTLIST_REPLY  # turn cap: stop asking

        if action in ("clarify", "refuse"):
            urls = []
        elif action == "compare":
            urls = shortlist
        else:
            urls = items or shortlist or cands[:5]
        return _respond(reply, urls, end)
    except Exception:
        log.exception("handle failed")
        return {"reply": ERROR_REPLY, "recommendations": [], "end_of_conversation": False}
