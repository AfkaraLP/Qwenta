import asyncio
import collections
import json
import os
import queue
import threading
import time
import traceback
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from steering import VECTOR, SantaSteering

ROOT = Path(__file__).resolve().parents[1]
HOST = os.getenv("HOST", "127.0.0.1")
PROXY = os.getenv("PROXY_IP", "127.0.0.1")
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
ready = threading.Event()
phase = "Waiting for GPU memory…"
jobs = queue.Queue(maxsize=3)
rates = collections.OrderedDict()


def worker():
    # Reserve room for the model on the Spark's unified memory.
    while (
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        < int(os.getenv("MIN_FREE_GIB", "88")) * 1024**2
    ):
        time.sleep(8)
    global phase
    phase = "Loading Qwen weights…"
    import torch
    from transformers import AutoTokenizer, StoppingCriteria, TextStreamer

    torch.cuda.set_per_process_memory_fraction(0.82)
    from loader import load_model

    model = load_model()
    model.eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained("weights/tokenizer-compat")
    steering = SantaSteering(model)

    class Stream(TextStreamer):
        def on_finalized_text(self, text, stream_end=False):
            if text:
                send(text)

    class Stop(StoppingCriteria):
        def __call__(self, *args, **kwargs):
            return cancel.is_set() or time.monotonic() > deadline

    ready.set()
    print("Santa ready", flush=True)
    while True:
        steering.enabled, msgs, cancel, send = jobs.get()
        try:
            if cancel.is_set():
                continue
            deadline = time.monotonic() + 300
            text = tok.apply_chat_template(
                msgs, tokenize=False, enable_thinking=False, add_generation_prompt=True
            )
            x = torch.tensor([tok.encode(text)[-2048:]], device="cuda")
            with torch.no_grad():
                model.generate(
                    x,
                    attention_mask=torch.ones_like(x),
                    do_sample=False,
                    max_new_tokens=1024,
                    pad_token_id=248044,
                    eos_token_id=[248046, 248044],
                    streamer=Stream(tok, skip_prompt=True, skip_special_tokens=True),
                    stopping_criteria=[Stop()],
                )
        except Exception as e:  # noqa: BLE001 - isolate individual generation failures
            print("Inference failed:", type(e).__name__, flush=True)
            send("\n[Generation interrupted. Please try again.]")
        finally:
            send(None)
            jobs.task_done()
            del msgs, send, cancel


def start():
    try:
        worker()
    except Exception:  # noqa: BLE001 - let systemd restart a failed worker
        traceback.print_exc()
        os._exit(1)


@app.middleware("http")
async def guard(req: Request, call):
    if req.client.host not in (PROXY, HOST, "127.0.0.1"):
        return JSONResponse({}, 403)
    r = await call(req)
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
    )
    return r


@app.get("/health")
def health():
    return {
        "ready": ready.is_set(),
        "waiting": jobs.qsize(),
        "phase": "Ready" if ready.is_set() else phase,
    }


@app.post("/chat")
async def chat(req: Request):
    def fail(t, code):
        return JSONResponse({"error": t}, code)

    if not ready.is_set():
        return fail("Qwen is warming up. Try again shortly.", 503)
    if req.headers.get("content-type", "").split(";")[0] != "application/json":
        return fail("Expected JSON", 415)
    body = bytearray()
    async for chunk in req.stream():
        if len(body) + len(chunk) > 16384:
            return fail("Chat too long. Start a new chat.", 413)
        body.extend(chunk)
    try:
        data = json.loads(body)
        turns = data["turns"]
        if (
            type(turns) != list
            or len(turns) not in [1, 3, 5, 7]
            or any(type(t) != str or not t.strip() or len(t) > 16384 for t in turns)
        ):
            raise ValueError()
        if data["mode"] not in ["santa", "vanilla"] or len(turns[-1]) > 500:
            raise ValueError()
        if any("<|" in t for t in turns):
            raise ValueError()
    except (ValueError, TypeError, KeyError, RecursionError):
        return fail("Invalid message. Use up to 500 characters.", 400)
    ip = req.client.host
    if ip == PROXY:
        ip = req.headers.get("x-santa-client", ip)[:64]
    now = time.monotonic()
    hits = [t for t in rates.get(ip, []) if now - t < 60]
    if len(hits) >= 8:
        return fail("Slow down a little. Try again in a minute.", 429)
    msgs = [
        {"role": "assistant" if i % 2 else "user", "content": t}
        for i, t in enumerate(turns)
    ]
    loop = asyncio.get_running_loop()
    stream = asyncio.Queue()
    cancel = threading.Event()

    def send(text):
        loop.call_soon_threadsafe(stream.put_nowait, text)

    try:
        jobs.put_nowait((data["mode"] == "santa", msgs, cancel, send))
    except queue.Full:
        return fail("The sleigh is full. Try again in a moment.", 429)
    rates[ip] = hits + [now]
    if len(rates) > 2048:
        rates.popitem(last=False)

    async def output():
        try:
            yield b"\n"
            while True:
                try:
                    t = await asyncio.wait_for(stream.get(), 10)
                except TimeoutError:
                    yield b"\n"
                    continue
                if t is None:
                    break
                yield (json.dumps(t) + "\n").encode()
        finally:
            cancel.set()

    return StreamingResponse(
        output(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store, no-transform"},
    )


@app.get("/steering.json")
def steering_values():
    return FileResponse(VECTOR)


app.mount("/", StaticFiles(directory=ROOT / "site", html=True))
if __name__ == "__main__":
    threading.Thread(target=start, daemon=True).start()
    uvicorn.run(
        app,
        host=HOST,
        port=int(os.getenv("PORT", "18431")),
        proxy_headers=False,
        access_log=False,
    )
