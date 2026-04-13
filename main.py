#!/usr/bin/env python3
"""
Skill2Shell — FastAPI Backend
AI-powered CTF Challenge Generator using Hugging Face Inference API

Setup:
    pip install -r requirements.txt
    cp .env.example .env        # add your HF token
    python main.py              # dev server on :8000
"""

import os
import re
import random
import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from dotenv import load_dotenv

load_dotenv()

# ── LOGGING ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("skill2shell")

# ── CONFIG ───────────────────────────────────────────────────────────────────

HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")

# Models tried in order; first success wins
MODEL_PRIORITY = [
    "Qwen/Qwen2.5-72B-Instruct",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "mistralai/Mistral-7B-Instruct-v0.3",
]

DIFFICULTY_CONFIG = {
    "Easy":   {"temperature": 0.85, "top_p": 0.90, "max_tokens": 900},
    "Medium": {"temperature": 0.95, "top_p": 0.93, "max_tokens": 1100},
    "Hard":   {"temperature": 1.05, "top_p": 0.97, "max_tokens": 1400},
}

VALID_CATEGORIES = [
    "Cryptography",
    "Web Exploitation",
    "Reverse Engineering",
    "Forensics",
    "OSINT",
    "Binary Exploitation",
    "Steganography",
    "Network Analysis",
    "Miscellaneous",
]

VALID_DIFFICULTIES = list(DIFFICULTY_CONFIG.keys())   # ["Easy", "Medium", "Hard"]

THEMES = [
    "ancient mythology ruins", "sci-fi space station", "corporate espionage ring",
    "pirate treasure island", "dystopian surveillance state",
    "underground hacker collective", "medieval fantasy kingdom",
    "quantum computing lab", "retro 80s BBS network",
    "deep-sea research platform", "top-secret military base",
    "rogue AI takeover", "cyber-noir detective city",
    "competitive esports league", "stolen cryptocurrency heist",
]

# ── PROMPT ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are CTF-GPT, an elite Capture The Flag challenge designer \
with 15 years of experience creating challenges for DEF CON, picoCTF, \
HackTheBox, and TryHackMe.

Your one job: produce UNIQUE, CREATIVE, TECHNICALLY ACCURATE CTF challenges.

STRICT OUTPUT FORMAT — respond ONLY with this exact structure, nothing else before or after:

TITLE: <creative, specific challenge title>
CATEGORY: <exact category name>
DIFFICULTY: <difficulty level>
DESCRIPTION:
<3-6 sentences. Set the scene. Give the player all information they need. \
Include any relevant code snippets, encoded strings, file descriptions, \
or URLs inside markdown code blocks. Make it feel like a real CTF challenge.>
HINT: <one subtle hint that doesn't give away the answer>
FLAG: <flag in the format CTF{some_meaningful_phrase_or_value}>

RULES:
- The flag MUST be solvable FROM the description — it cannot be random garbage.
- Every challenge must be COMPLETELY DIFFERENT from any you have written before.
- Be technically precise. If you show cipher text, it must decrypt to the flag value.
- The flag content should be clever, thematic, and relate to the solution.
- Never repeat titles, scenarios, or flag values.
"""


def _build_user_prompt(difficulty: str, category: str) -> str:
    complexity = {
        "Easy":   "straightforward single-step solution; common tools (CyberChef, strings, nmap, basic Python); beginner can solve in 15-30 min",
        "Medium": "2-3 step reasoning; requires understanding of the underlying system; intermediate scripting; solver takes 1-2 hours",
        "Hard":   "multi-stage exploit chain; deep technical knowledge; custom tooling or scripts required; expert takes 2-4+ hours",
    }
    theme      = random.choice(THEMES)
    seed_word  = random.choice(["alpha", "beta", "gamma", "delta", "omega", "zeta", "sigma"])
    seed_num   = random.randint(1000, 9999)
    seed       = f"{seed_num}-{seed_word}-{int(time.time())}"

    return (
        f"Create a {difficulty} {category} CTF challenge.\n"
        f"Difficulty expectation: {complexity[difficulty]}\n"
        f"Thematic setting: {theme}\n"
        f"Unique seed (ensure novelty): [{seed}]\n"
        f"Be creative, technically accurate, and fun. Output ONLY the formatted challenge."
    )


# ── PARSING ──────────────────────────────────────────────────────────────────

def _extract(pattern: str, text: str) -> str:
    m = re.search(pattern, text, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _extract_block(pattern: str, text: str) -> str:
    m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def parse_challenge(raw: str, requested_difficulty: str, requested_category: str) -> dict:
    """Extract structured fields from raw LLM output."""
    title      = _extract(r"TITLE\s*:\s*(.+)",      raw) or "Unknown Challenge"
    category   = _extract(r"CATEGORY\s*:\s*(.+)",   raw) or requested_category
    difficulty = _extract(r"DIFFICULTY\s*:\s*(.+)", raw) or requested_difficulty
    description = _extract_block(
        r"DESCRIPTION\s*:\s*\n([\s\S]+?)(?=\nHINT\s*:|$)", raw
    )
    hint = _extract(r"HINT\s*:\s*(.+)", raw) or "Look carefully at all the details."

    # Try strict flag format first, then any CTF{...} pattern
    flag_m = re.search(r"FLAG\s*:\s*(CTF\{[^}]+\})", raw)
    if not flag_m:
        flag_m = re.search(r"CTF\{[^}]+\}", raw)
    flag = flag_m.group(0) if flag_m else "CTF{flag_not_parsed}"

    return {
        "title":       title,
        "category":    category,
        "difficulty":  difficulty,
        "description": description,
        "hint":        hint,
        "flag":        flag,
        "raw":         raw,
    }


# ── GENERATION ───────────────────────────────────────────────────────────────

def _generate_raw(client, difficulty: str, category: str) -> str:
    """Call HF InferenceClient with model fallback; return raw LLM output."""
    cfg      = DIFFICULTY_CONFIG[difficulty]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": _build_user_prompt(difficulty, category)},
    ]

    last_err = None
    for model in MODEL_PRIORITY:
        try:
            logger.info(f"Trying model: {model}")
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=cfg["max_tokens"],
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
            )
            raw = resp.choices[0].message.content.strip()
            logger.info(f"Success with {model} ({len(raw)} chars)")
            return raw
        except Exception as exc:
            logger.warning(f"Model {model} failed: {exc}")
            last_err = exc
            time.sleep(1)

    raise RuntimeError(f"All models failed. Last error: {last_err}")


# ── FASTAPI ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not HF_API_TOKEN:
        logger.warning("HF_API_TOKEN is not set — /generate will return 500")
    else:
        logger.info("Skill2Shell API ready  ✓")
    yield


app = FastAPI(
    title="Skill2Shell API",
    description="AI-powered CTF Challenge Generator — Hugging Face Inference backend",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS — lock down in production via ALLOWED_ORIGINS env var ───────────────
_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── SCHEMAS ──────────────────────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    difficulty: str
    category:   str

    @field_validator("difficulty")
    @classmethod
    def check_difficulty(cls, v: str) -> str:
        if v not in VALID_DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {VALID_DIFFICULTIES}")
        return v

    @field_validator("category")
    @classmethod
    def check_category(cls, v: str) -> str:
        if v not in VALID_CATEGORIES:
            raise ValueError(f"category must be one of {VALID_CATEGORIES}")
        return v


class ChallengeResponse(BaseModel):
    title:       str
    category:    str
    difficulty:  str
    description: str
    hint:        str
    flag:        str
    raw:         str   # full LLM output, useful for debugging


# ── ROUTES ───────────────────────────────────────────────────────────────────

@app.get("/health", tags=["system"])
async def health():
    return {
        "status":  "online",
        "service": "Skill2Shell API",
        "models":  MODEL_PRIORITY,
    }


@app.get("/meta", tags=["system"])
async def meta():
    """Return the valid categories and difficulties for front-end population."""
    return {
        "categories":   VALID_CATEGORIES,
        "difficulties": VALID_DIFFICULTIES,
    }


@app.post(
    "/generate",
    response_model=ChallengeResponse,
    tags=["challenge"],
    summary="Generate a unique CTF challenge",
)
async def generate_challenge(req: GenerateRequest):
    """
    Given a difficulty and category, call the Hugging Face Inference API
    (with model fallback) and return a parsed CTF challenge.
    """
    if not HF_API_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="HF_API_TOKEN environment variable is not configured.",
        )

    try:
        from huggingface_hub import InferenceClient
    except ImportError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="huggingface_hub is not installed. Run: pip install huggingface_hub",
        )

    client = InferenceClient(api_key=HF_API_TOKEN)

    try:
        raw    = _generate_raw(client, req.difficulty, req.category)
        result = parse_challenge(raw, req.difficulty, req.category)
        return result
    except RuntimeError as exc:
        logger.error(f"Generation failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"All AI models are currently unavailable. {exc}",
        )
    except Exception as exc:
        logger.error(f"Unexpected error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {exc}",
        )


# ── DEV ENTRY ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
