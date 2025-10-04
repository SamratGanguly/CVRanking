import io
import re
import time
import asyncio
from typing import List, Tuple, Optional, Dict, Any, Callable

import streamlit as st

# Optional dependencies for document parsing
try:
    from pypdf import PdfReader  # lightweight PDF text extraction
except Exception:
    PdfReader = None  # type: ignore

try:
    import docx  # python-docx
except Exception:
    docx = None  # type: ignore

# Ollama client (optional); we'll primarily use HTTP for async
try:
    import ollama  # type: ignore
except Exception:
    ollama = None  # type: ignore

try:
    import httpx  # type: ignore
except Exception:
    httpx = None  # type: ignore

# Two-LLM model names (Ollama)
EXTRACTION_MODEL = 'gemma:2b'
RANKING_MODEL = 'llama3:latest'

# Ollama server base URL
OLLAMA_BASE_URL = "http://localhost:11434"

# Optional Llama runtime
try:
    from llama_cpp import Llama  # type: ignore
except Exception:
    Llama = None  # type: ignore

# Lazy singleton for llama-cpp model
_LLAMA_INSTANCE = None  # type: ignore
_LLAMA_MODEL_PATH: Optional[str] = None
CURRENT_MODEL_PATH: Optional[str] = None  # set from UI

def _get_llama(model_path: Optional[str]):
    global _LLAMA_INSTANCE, _LLAMA_MODEL_PATH
    if Llama is None or not model_path:
        return None
    if _LLAMA_INSTANCE is not None and _LLAMA_MODEL_PATH == model_path:
        return _LLAMA_INSTANCE
    # (re)load model
    _LLAMA_MODEL_PATH = model_path
    _LLAMA_INSTANCE = Llama(
        model_path=model_path,
        n_ctx=4096,
        # You may tune n_threads etc. for your machine
    )
    return _LLAMA_INSTANCE

async def _ollama_chat_async(model: str, messages: List[Dict[str, str]], *, temperature: float = 0.0, max_tokens: int = 256) -> str:
    """
    Call Ollama's /api/chat asynchronously with httpx and return message content.
    """
    if httpx is None:
        raise RuntimeError("httpx is not installed. Please add it to requirements.txt and install.")
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "")

async def _check_model_present(model: str) -> bool:
    if httpx is None:
        return False
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            r.raise_for_status()
            tags = r.json().get("models", [])
            return any(m.get("model") == model for m in tags)
    except Exception:
        return False

async def _ensure_ollama_ready(models: List[str]) -> Tuple[bool, List[str]]:
    """
    Return (ready, messages). Ready if server reachable and all models present.
    We avoid auto-pulling to prevent long blocking; instruct user if missing.
    """
    msgs: List[str] = []
    if httpx is None:
        msgs.append("httpx not installed; cannot check Ollama server.")
        return False, msgs
    # server check
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_BASE_URL}/api/version")
            r.raise_for_status()
    except Exception:
        msgs.append("Ollama server is not reachable at http://localhost:11434. Start it with 'ollama serve'.")
        return False, msgs

    # models check
    all_present = True
    for m in models:
        if not await _check_model_present(m):
            all_present = False
            msgs.append(f"Model '{m}' is not pulled. Run: ollama pull {m}")
    return all_present, msgs

async def _get_ollama_status(models: List[str]) -> Tuple[bool, Dict[str, bool], List[str]]:
    """
    Returns (server_ok, model_status_map, messages)
    - server_ok: whether Ollama server is reachable
    - model_status_map: dict of {model_name: bool}
    - messages: additional notes/warnings
    """
    messages: List[str] = []
    status: Dict[str, bool] = {m: False for m in models}
    if httpx is None:
        messages.append("httpx not installed; cannot check Ollama server.")
        return False, status, messages
    # server check
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_BASE_URL}/api/version")
            r.raise_for_status()
        server_ok = True
    except Exception:
        messages.append("Ollama server is not reachable at http://localhost:11434. Start it with 'ollama serve'.")
        return False, status, messages

    # models
    for m in models:
        try:
            ok = await _check_model_present(m)
        except Exception:
            ok = False
        status[m] = ok
        if not ok:
            messages.append(f"Model '{m}' is not pulled. Run: ollama pull {m}")
    return True, status, messages

def _extract_first_json_object(text: str) -> Optional[str]:
    """Best-effort extraction of the first top-level JSON object from text."""
    start = text.find('{')
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[start:i+1]
    return None


# Placeholder: Llama-based model scoring
# Focus on the function signature so a real LLM (e.g., llama-cpp-python or transformers) can be plugged in later.
def score_relevance_llama(jd_text: str, cv_text: str, model_path: Optional[str] = None) -> float:
    """
    Compute a relevance score (0-100) between the job description and a CV.

    Parameters
    ----------
    jd_text : str
        Full job description text.
    cv_text : str
        Full CV text content.
    model_path : Optional[str]
        Path or identifier for a Llama-based model (e.g., gguf path for llama-cpp). Optional for placeholder.

    Returns
    -------
    float
        Relevance as a percentage between 0 and 100.

    Notes
    -----
    Replace this placeholder with real LLM inference using llama-cpp-python or transformers.
    For now, we compute a simple token overlap heuristic as a stub so the UI works end-to-end.
    """
    # Simple, deterministic baseline: Jaccard similarity on normalized tokens
    def tokenize(text: str) -> set:
        tokens = re.findall(r"[A-Za-z0-9_+#.]+", text.lower())
        return set(tokens)

    jd_tokens = tokenize(jd_text)
    cv_tokens = tokenize(cv_text)
    if not jd_tokens or not cv_tokens:
        return 0.0
    inter = len(jd_tokens & cv_tokens)
    union = len(jd_tokens | cv_tokens)
    if union == 0:
        return 0.0
    score = (inter / union) * 100.0
    # Clamp to [0, 100]
    return max(0.0, min(100.0, score))

def get_relevance_score(job_description: str, cv_text: str) -> int:
    """
    Compute an integer relevance score (0-100) between a Job Description (JD) and a single CV using an LLM.

    Prompt engineering (recommended approach)
    ---------------------------------------
    1) System role (set model behavior):
        "You are an expert technical recruiter. Evaluate how well the CV matches the given Job Description.
         Consider skills, experience depth and recency, domain fit, seniority alignment, and must-have criteria.
         Output only a strict integer score from 0 to 100, where 0 = no match and 100 = perfect match."

    2) User prompt template (provide inputs and constraints):
        "Job Description:\n{JD}\n\nCV:\n{CV}\n\nTask: Rate how relevant this CV is for the JD.
         Return ONLY a JSON object of the form: {\"score\": <integer 0-100>} with no extra text."

        Notes for the model:
        - Heavily weigh explicit matches for required skills/technologies and minimum years of experience.
        - Penalize for seniority mismatch (e.g., JD asks for Senior but CV is entry-level).
        - Penalize for stale or outdated experience if JD needs recent tech exposure.
        - Reward direct, recent, and hands-on experience with the JD’s core requirements.
        - If core criteria are missing, score should be very low (<10).

    3) Parsing model output:
        - Expect a JSON object like {"score": 72}. Parse it safely, clamp to [0, 100].
        - If parsing fails, fall back to a deterministic heuristic or return 0.

    Example integration (llama-cpp-python)
    --------------------------------------
    from llama_cpp import Llama
    llm = Llama(model_path="/path/to/model.gguf")
    messages = [
        {"role": "system", "content": "You are an expert technical recruiter... (as above)"},
        {"role": "user", "content": f"Job Description:\n{JD}\n\nCV:\n{CV}\n\nTask: ... return ONLY JSON { '{"score": <integer 0-100>}' }"},
    ]
    out = llm.create_chat_completion(messages=messages)
    raw = out["choices"][0]["message"]["content"]
    score = json.loads(raw).get("score", 0)

    Example integration (transformers)
    ----------------------------------
    from transformers import pipeline
    gen = pipeline("text-generation", model="<model>")
    prompt = "<system and user prompt combined or chat template>"
    raw = gen(prompt, max_new_tokens=256)[0]["generated_text"]
    score = json.loads(extract_json(raw)).get("score", 0)

    Current implementation
    ----------------------
    This function currently routes to the placeholder token-overlap scorer `score_relevance_llama()`
    to keep the app functional without bundling a model. Replace with actual LLM calls as outlined.
    """
    # Attempt real Llama scoring if available and a model path has been provided via the UI.
    try:
        llama = _get_llama(CURRENT_MODEL_PATH)
        if llama is not None:
            system_prompt = (
                "You are an expert technical recruiter. Evaluate how well the CV matches the given Job Description. "
                "Consider skills, experience depth and recency, domain fit, seniority alignment, and must-have criteria. "
                "Output only a strict integer score from 0 to 100, where 0 = no match and 100 = perfect match."
            )
            user_prompt = (
                "Job Description:\n" + job_description +
                "\n\nCV:\n" + cv_text +
                "\n\nTask: Rate how relevant this CV is for the JD. Return ONLY a JSON object of the form: {\"score\": <integer 0-100>} with no extra text."
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            out = llama.create_chat_completion(messages=messages, temperature=0.0, max_tokens=64)
            raw = out["choices"][0]["message"]["content"]
            json_str = _extract_first_json_object(raw) or raw
            import json as _json
            data = _json.loads(json_str)
            score_val = int(data.get("score", 0))
            return max(0, min(100, score_val))
    except Exception:
        # Fall back to heuristic below
        pass

    # Fallback to heuristic placeholder
    try:
        score_float = score_relevance_llama(job_description, cv_text)
        return int(round(max(0.0, min(100.0, score_float))))
    except Exception:
        return 0

ProgressCallback = Callable[[str, int], None]

async def rank_cvs_with_llms_async(job_description: str, cv_file_contents: List[str], progress_cb: Optional[ProgressCallback] = None) -> List[int]:
    """
    Two-LLM architecture using Ollama:
    - EXTRACTION_MODEL (gemma:2b): Extract key skills/experience signals from each CV.
    - RANKING_MODEL (llama3:latest): Given JD and extracted summary, produce a score 0-100.

    Returns a list of integer scores aligned with cv_file_contents order.
    """
    # If Ollama not available, fall back to heuristic for all
    if httpx is None:
        if progress_cb:
            progress_cb("Ollama unavailable. Using heuristic scorer.", 20)
        scores = [get_relevance_score(job_description, cv) for cv in cv_file_contents]
        if progress_cb:
            progress_cb("Heuristic scoring complete.", 90)
        return scores

    n = len(cv_file_contents)
    # 1) Extraction phase (Gemma)
    if progress_cb:
        progress_cb(f"Calling Gemma ({EXTRACTION_MODEL}) to extract CV signals...", 20)
    extract_sys = (
        "You are an assistant that extracts concise signals from CVs: core skills, years of experience, recency, domain, seniority."
    )
    extract_tasks = []
    for cv_text in cv_file_contents:
        extract_user = (
            "CV:\n" + cv_text + "\n\nTask: Summarize in 5-8 bullet points the key skills and experience most relevant to typical software roles."
        )
        extract_messages = [
            {"role": "system", "content": extract_sys},
            {"role": "user", "content": extract_user},
        ]
        extract_tasks.append(_ollama_chat_async(EXTRACTION_MODEL, extract_messages, temperature=0.0, max_tokens=256))

    extracted_list: List[Optional[str]] = [None] * n
    completed = 0
    for task in asyncio.as_completed(extract_tasks):
        try:
            result = await task
        except Exception:
            result = ""
        # Place in first available None slot (as order not preserved). We'll re-map strictly by index using non-async gather below if needed.
        # Simpler approach: run gather to preserve order and then update once. But we want incremental progress.
        # We'll track progress only; after loop, re-run gather to get ordered results.
        completed += 1
        pct = 20 + int((completed / max(1, n)) * 40)  # 20% -> 60%
        if progress_cb:
            progress_cb(f"Gemma extraction progress: {completed}/{n}", pct)

    # Get ordered extraction results to map to CVs
    try:
        extracted_ordered = await asyncio.gather(*extract_tasks)
    except Exception:
        extracted_ordered = [""] * n

    # 2) Ranking phase (Llama)
    if progress_cb:
        progress_cb(f"Calling Llama ({RANKING_MODEL}) to compute relevance scores...", 60)
    rank_sys = (
        "You are an expert technical recruiter. Score CV relevance to the JD strictly 0-100 as integer."
    )
    rank_tasks = []
    for extracted in extracted_ordered:
        rank_user = (
            "Job Description:\n" + job_description +
            "\n\nCV Signals:\n" + (extracted or "") +
            "\n\nTask: Return ONLY JSON as {\"score\": <0-100>} with no extra commentary."
        )
        rank_messages = [
            {"role": "system", "content": rank_sys},
            {"role": "user", "content": rank_user},
        ]
        rank_tasks.append(_ollama_chat_async(RANKING_MODEL, rank_messages, temperature=0.0, max_tokens=64))

    scores: List[int] = [0] * n
    completed = 0
    for task in asyncio.as_completed(rank_tasks):
        try:
            ranked_raw = await task
            json_str = _extract_first_json_object(ranked_raw) or ranked_raw
            import json as _json
            data = _json.loads(json_str)
            score_val = int(data.get("score", 0))
            score_val = max(0, min(100, score_val))
        except Exception:
            score_val = 0
        completed += 1
        pct = 60 + int((completed / max(1, n)) * 35)  # 60% -> 95%
        if progress_cb:
            progress_cb(f"Llama ranking progress: {completed}/{n}", pct)

    # Preserve order for scores
    try:
        ranked_raw_list = await asyncio.gather(*rank_tasks)
    except Exception:
        ranked_raw_list = ["{}"] * n
    for i, raw in enumerate(ranked_raw_list):
        try:
            json_str = _extract_first_json_object(raw) or raw
            import json as _json
            data = _json.loads(json_str)
            score_val = int(data.get("score", 0))
            scores[i] = max(0, min(100, score_val))
        except Exception:
            scores[i] = get_relevance_score(job_description, cv_file_contents[i])

    if progress_cb:
        progress_cb("Assembling results...", 98)
    return scores

def rank_cvs_with_llms(job_description: str, cv_file_contents: List[str], progress_cb: Optional[ProgressCallback] = None) -> List[int]:
    """Synchronous wrapper for Streamlit with optional progress callback."""
    try:
        return asyncio.run(rank_cvs_with_llms_async(job_description, cv_file_contents, progress_cb))
    except RuntimeError:
        # If an event loop is already running (rare in Streamlit), use nest
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(rank_cvs_with_llms_async(job_description, cv_file_contents, progress_cb))
        finally:
            loop.close()

def extract_text_from_pdf(file_bytes: bytes) -> str:
    if PdfReader is None:
        return ""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        parts: List[str] = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts).strip()
    except Exception:
        return ""


def extract_text_from_docx(file_bytes: bytes) -> str:
    if docx is None:
        return ""
    try:
        bio = io.BytesIO(file_bytes)
        document = docx.Document(bio)
        return "\n".join(p.text for p in document.paragraphs).strip()
    except Exception:
        return ""


def extract_text_from_file(uploaded_file) -> Tuple[str, List[str]]:
    """
    Returns (text, warnings)
    """
    warnings: List[str] = []
    name = uploaded_file.name.lower()

    # Try to read bytes regardless of type
    file_bytes = uploaded_file.read()

    if name.endswith(".txt"):
        try:
            # Attempt utf-8 first; fallback to latin-1
            try:
                return file_bytes.decode("utf-8"), warnings
            except UnicodeDecodeError:
                return file_bytes.decode("latin-1"), warnings
        except Exception as e:
            warnings.append(f"Failed to read text file: {e}")
            return "", warnings

    if name.endswith(".pdf"):
        if PdfReader is None:
            warnings.append("PDF extraction requires 'pypdf'. Please add it to requirements and reinstall.")
            return "", warnings
        text = extract_text_from_pdf(file_bytes)
        if not text:
            warnings.append("No text extracted from PDF (it might be scanned or encrypted).")
        return text, warnings

    if name.endswith(".docx"):
        if docx is None:
            warnings.append("DOCX extraction requires 'python-docx'. Please add it to requirements and reinstall.")
            return "", warnings
        text = extract_text_from_docx(file_bytes)
        if not text:
            warnings.append("No text extracted from DOCX.")
        return text, warnings

    # Fallback: try utf-8 decode for unknown extensions
    try:
        return file_bytes.decode("utf-8"), warnings
    except Exception:
        warnings.append("Unsupported file type or encoding. Provide .txt, .pdf, or .docx.")
        return "", warnings


def main() -> None:
    st.set_page_config(page_title="CV Ranking Tool", layout="wide")
    st.title("CV Ranking Tool")
    st.write("Rank uploaded CVs against a Job Description (JD). Uses Ollama (two-LLM pipeline) when available.")

    # Sidebar info
    with st.sidebar:
        st.subheader("Notes")
        if PdfReader is None:
            st.warning("PDF extraction unavailable. Install 'pypdf' for PDF support.")
        if docx is None:
            st.warning("DOCX extraction unavailable. Install 'python-docx' for DOCX support.")
        # Ollama readiness checks (server + per model)
        try:
            server_ok, model_status, messages = asyncio.run(_get_ollama_status([EXTRACTION_MODEL, RANKING_MODEL]))
        except Exception:
            server_ok, model_status, messages = False, {}, ["Could not verify Ollama readiness (httpx missing or runtime error)."]

        if server_ok:
            st.success("Ollama server is running.")
            # Per-model indicators
            ext_ok = model_status.get(EXTRACTION_MODEL, False)
            rank_ok = model_status.get(RANKING_MODEL, False)
            if ext_ok:
                st.info(f"Model available: {EXTRACTION_MODEL}")
            else:
                st.warning(f"Model missing: {EXTRACTION_MODEL}")
            if rank_ok:
                st.info(f"Model available: {RANKING_MODEL}")
            else:
                st.warning(f"Model missing: {RANKING_MODEL}")

            if ext_ok and rank_ok:
                st.success("Using two-LLM pipeline (extraction + ranking).")
            else:
                st.error("Required model(s) missing. The app will fall back to a heuristic scorer.")
                for msg in messages:
                    st.warning(msg)
        else:
            st.error("Ollama server is unavailable. The app will fall back to a heuristic scorer.")
            for msg in messages:
                st.warning(msg)

    # Inputs
    jd_text = st.text_area(
        "Job Description (JD)",
        height=240,
        placeholder="Paste the job description here...",
    )

    uploaded_cvs = st.file_uploader(
        "Upload CV files (.txt, .pdf, .docx)",
        type=["txt", "pdf", "docx"],
        accept_multiple_files=True,
    )

    run = st.button("Rank CVs")

    if run:
        if not jd_text.strip():
            st.error("Please provide a Job Description.")
            return
        if not uploaded_cvs:
            st.error("Please upload at least one CV file.")
            return

        rows = []
        low_relevance_threshold = 10.0
        global_warnings: List[str] = []

        start_time = time.perf_counter()
        progress = st.progress(0, text="Processing started...")
        phase_box = st.empty()
        phase_lines: List[str] = []

        def _cb(msg: str, pct: int) -> None:
            pct = max(0, min(100, int(pct)))
            phase_lines.append(f"- {msg}")
            phase_box.markdown("\n".join(phase_lines))
            progress.progress(pct, text=f"{msg} ({pct}%)")
        cv_texts: List[str] = []
        names: List[str] = []
        for f in uploaded_cvs:
            f.seek(0)  # ensure start
            cv_text, warnings = extract_text_from_file(f)
            global_warnings.extend(warnings)
            cv_texts.append(cv_text)
            names.append(f.name)

        # Pre-phase update after reading files
        _cb(f"Read {len(cv_texts)} CV file(s).", 10)

        # Rank with Ollama two-LLM pipeline (async) or fall back
        scores: List[int] = rank_cvs_with_llms(jd_text, cv_texts, progress_cb=_cb)
        for idx, (name, score) in enumerate(zip(names, scores)):
            display_value = (
                "Low relevance: Does not meet core criteria" if (score or 0) < low_relevance_threshold else f"{score}%"
            )
            rows.append({
                "CV File Name": name,
                "Relevance %": display_value,
                "_sort_score": int(score or 0),
            })
            progress.progress(int(((idx + 1) / max(1, len(scores))) * 100))

        # Finalize progress and timings
        total_time_s = time.perf_counter() - start_time
        _cb(f"Completed in {total_time_s:.1f}s.", 100)
    
        # Sort by score desc and assign rank
        rows.sort(key=lambda r: r["_sort_score"], reverse=True)
        for i, r in enumerate(rows, start=1):
            r["Rank"] = i
            del r["_sort_score"]

        # Display table
        st.subheader("Results")
        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True,
        )

        # Any warnings collected
        if global_warnings:
            st.info("\n".join(sorted(set(global_warnings))))


if __name__ == "__main__":
    main()
