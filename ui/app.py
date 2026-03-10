"""Nexus-5 Interactive UI — FastAPI application.

Standalone web UI for demonstrating Nexus-5 memory-augmented agent.
Serves on port 8501 to avoid conflict with agent-lab (8080).
"""

import asyncio
import logging
import os
import re
import sys
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Ensure nexus5 package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# Globals
agent = None
agent_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the Nexus-5 agent at startup."""
    global agent
    log.info("Loading Nexus-5 agent...")
    try:
        from nexus5.agent import Nexus5Agent
        agent = await asyncio.to_thread(Nexus5Agent)
        log.info("Nexus-5 agent loaded successfully on device: %s", agent._device)
    except Exception as e:
        log.error("Failed to load agent: %s", e)
        agent = None
    yield
    log.info("Shutting down Nexus-5 UI")


app = FastAPI(title="Nexus-5 Interactive UI", lifespan=lifespan)

# Mount static files and templates
ui_dir = Path(__file__).parent
app.mount("/static", StaticFiles(directory=ui_dir / "static"), name="static")
templates = Jinja2Templates(directory=ui_dir / "templates")


# ──────────────────────── Pages ────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ──────────────────────── API Routes ────────────────────────

@app.get("/api/status")
async def api_status():
    if agent is None:
        return {"loaded": False, "slot_count": 0, "entity_count": 0}
    store = agent.memory.commitment
    entities = set()
    for slot in store.slots:
        subj = slot.ptc_tags.get("subj")
        if subj:
            entities.add(subj.lower())
    return {
        "loaded": True,
        "slot_count": len(store.slots),
        "entity_count": len(entities),
        "model": agent.config.model_name,
        "device": agent._device,
    }


@app.post("/api/chat")
async def api_chat(request: Request):
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)
    body = await request.json()
    message = body.get("message", "").strip()
    if not message:
        return JSONResponse({"error": "Empty message"}, status_code=400)

    async with agent_lock:
        result = await asyncio.to_thread(agent.interact_with_metadata, message)

    return JSONResponse(result)


@app.get("/api/memory/stats")
async def api_memory_stats():
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)

    store = agent.memory.commitment
    pyramid = agent.memory.pyramid

    # Type counts
    type_counts = Counter(s.slot_type for s in store.slots)

    # Pyramid tier counts
    tier_names = {0: "Recent", 1: "Mid-term", 2: "Long-term"}
    tier_counts = Counter()
    for entry in pyramid.entries:
        tier_counts[tier_names.get(entry.tier, f"Tier {entry.tier}")] += 1

    # Entities by slot count
    entity_slots = Counter()
    for slot in store.slots:
        subj = slot.ptc_tags.get("subj")
        if subj:
            entity_slots[subj] += 1
    top_entities = [{"name": name, "count": count}
                    for name, count in entity_slots.most_common(15)]

    return {
        "commitment_slots": len(store.slots),
        "max_slots": store.max_slots,
        "pyramid_entries": len(pyramid.entries),
        "title_count": len(store.title_index),
        "entity_count": len(entity_slots),
        "type_counts": dict(type_counts),
        "pyramid_tiers": dict(tier_counts),
        "top_entities": top_entities,
    }


@app.get("/api/memory/browse")
async def api_memory_browse(
    q: Optional[str] = None,
    offset: int = 0,
    limit: int = 20,
):
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)

    store = agent.memory.commitment

    if q and q.strip():
        # Semantic search
        results = store.retrieve(q.strip(), top_k=limit * 2)
        slots_out = []
        for slot, score in results[offset:offset + limit]:
            idx = store.slots.index(slot) if slot in store.slots else -1
            slots_out.append(_slot_to_dict(slot, idx, score))
        return {"slots": slots_out, "total": len(results)}
    else:
        total = len(store.slots)
        page = store.slots[offset:offset + limit]
        slots_out = [_slot_to_dict(s, offset + i) for i, s in enumerate(page)]
        return {"slots": slots_out, "total": total}


@app.get("/api/memory/search")
async def api_memory_search(q: str = ""):
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)
    if not q.strip():
        return {"results": []}

    store = agent.memory.commitment
    results = store.retrieve(q.strip(), top_k=10)
    out = []
    for slot, score in results:
        idx = store.slots.index(slot) if slot in store.slots else -1
        out.append(_slot_to_dict(slot, idx, score))
    return {"results": out}


@app.put("/api/memory/slot")
async def api_update_slot(request: Request):
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)
    body = await request.json()
    idx = body.get("idx")
    new_text = body.get("text", "").strip()
    if idx is None or not new_text:
        return JSONResponse({"error": "idx and text required"}, status_code=400)

    store = agent.memory.commitment
    ok = store.update_slot("", int(idx), new_text)
    if not ok:
        return JSONResponse({"error": "Invalid slot index"}, status_code=404)
    return {"ok": True}


@app.delete("/api/memory/slot")
async def api_delete_slot(request: Request):
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)
    body = await request.json()
    idx = body.get("idx")
    if idx is None:
        return JSONResponse({"error": "idx required"}, status_code=400)

    store = agent.memory.commitment
    ok = store.delete_slot("", int(idx))
    if not ok:
        return JSONResponse({"error": "Invalid slot index"}, status_code=404)
    return {"ok": True}


@app.post("/api/import/text")
async def api_import_text(request: Request):
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)
    body = await request.json()
    text = body.get("text", "").strip()
    if not text:
        return JSONResponse({"error": "Empty text"}, status_code=400)

    facts = _extract_facts(text)
    for fact in facts:
        agent.memory.store(fact, slot_type="fact")

    return {"message": f"Imported {len(facts)} fact(s)", "count": len(facts)}


@app.post("/api/import/url")
async def api_import_url(request: Request):
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)
    body = await request.json()
    url = body.get("url", "").strip()
    if not url:
        return JSONResponse({"error": "Empty URL"}, status_code=400)

    try:
        import httpx
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, follow_redirects=True)
            resp.raise_for_status()
            content = resp.text
    except ImportError:
        # Fallback to urllib
        import urllib.request
        content = await asyncio.to_thread(
            lambda: urllib.request.urlopen(url, timeout=15).read().decode("utf-8", errors="replace")
        )
    except Exception as e:
        return JSONResponse({"error": f"Fetch failed: {e}"}, status_code=400)

    # Strip HTML tags if present
    if "<html" in content.lower() or "<body" in content.lower():
        content = re.sub(r"<script[^>]*>.*?</script>", "", content, flags=re.DOTALL | re.IGNORECASE)
        content = re.sub(r"<style[^>]*>.*?</style>", "", content, flags=re.DOTALL | re.IGNORECASE)
        content = re.sub(r"<[^>]+>", " ", content)
        content = re.sub(r"\s+", " ", content).strip()

    facts = _extract_facts(content[:10000])  # Limit to 10k chars
    for fact in facts:
        agent.memory.store(fact, slot_type="fact")

    return {"message": f"Fetched URL and imported {len(facts)} fact(s)", "count": len(facts)}


@app.post("/api/import/file")
async def api_import_file(file: UploadFile = File(...)):
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)

    content = await file.read()
    text = content.decode("utf-8", errors="replace")

    facts = _extract_facts(text[:20000])  # Limit to 20k chars
    for fact in facts:
        agent.memory.store(fact, slot_type="fact")

    return {"message": f"Uploaded '{file.filename}' and imported {len(facts)} fact(s)", "count": len(facts)}


@app.post("/api/reset")
async def api_reset():
    if agent is None:
        return JSONResponse({"error": "Agent not loaded"}, status_code=503)
    agent.reset()
    return {"ok": True, "message": "All memory cleared"}


# ──────────────────────── Helpers ────────────────────────

def _slot_to_dict(slot, idx: int, score: float = 0.0) -> dict:
    return {
        "idx": idx,
        "text": slot.text,
        "slot_type": slot.slot_type,
        "semantic_key": slot.semantic_key,
        "ptc_subj": slot.ptc_tags.get("subj", ""),
        "ptc_pred": slot.ptc_tags.get("pred", ""),
        "ptc_obj": slot.ptc_tags.get("obj", ""),
        "score": round(float(score), 4),
        "access_count": slot.access_count,
    }


def _extract_facts(text: str) -> list:
    """Split text into individual facts/sentences for storage."""
    # Try line-by-line first (structured input like "Entity KNOWS Entity")
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    # If it looks like structured facts (short lines), use as-is
    if lines and all(len(l) < 200 for l in lines):
        return [l for l in lines if len(l) > 3]

    # Otherwise split by sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    facts = []
    for s in sentences:
        s = s.strip()
        if len(s) > 5 and len(s) < 500:
            facts.append(s)
    return facts if facts else lines[:100]


# ──────────────────────── Main ────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8501))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
