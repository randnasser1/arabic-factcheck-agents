"""Settings. Override any of them with environment variables."""

import os

MODEL = os.getenv("FACTCHECK_MODEL", "qwen2.5:3b")
OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_TIMEOUT_S = int(os.getenv("FACTCHECK_LLM_TIMEOUT", "600"))
NUM_CTX = int(os.getenv("FACTCHECK_NUM_CTX", "4096"))

# How many times the Skeptic may send the Researcher back for more evidence.
MAX_RESEARCH_ROUNDS = int(os.getenv("FACTCHECK_MAX_ROUNDS", "2"))
# Passages kept per search call and in total (small, because the model runs on a CPU).
PASSAGES_PER_SEARCH = 2
MAX_PASSAGES = 5
MAX_PASSAGE_CHARS = 400

USE_WEB_SEARCH = os.getenv("FACTCHECK_WEB", "1") == "1"

# Fact-checking sites are blocked so the agents can't just read the answer.
# AraFacts claims come from the first five.
BLOCKED_DOMAINS = (
    "misbar.com",
    "fatabyyano.net",
    "verify-sy.com",
    "factuel.afp.com",
    "maharat-news.com",
    "akeed.jo",
    "kashif.ps",
    "matsda2sh.com",
    "snopes.com",
    "factcheck.org",
    "politifact.com",
    "fullfact.org",
    "bing.com/aclick",
)
BLOCKED_URL_PARTS = ("fact-check", "factcheck", "fact_check", "تحقق")

USER_AGENT = "arabic-factcheck-agents/0.1 (research prototype)"
