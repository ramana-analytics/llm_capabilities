import os
import subprocess
import time
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

GITHUB_COPILOT_ENDPOINT = "https://api.githubcopilot.com"
_TOKEN_EXCHANGE_URL = "https://api.github.com/copilot_internal/v2/token"

# Cache: (copilot_token_str, expires_at_epoch)
_copilot_token_cache: tuple[str, float] = ("", 0.0)


def _get_raw_token() -> str:
    """Return the raw GitHub credential (PAT or OAuth token).

    Priority:
      1. COPILOT_GITHUB_TOKEN env var  (fine-grained PAT with 'Copilot' permission)
      2. GH_TOKEN / GITHUB_TOKEN env var
      3. gh CLI  (`gh auth token`)
      4. macOS Keychain entry saved by the Copilot CLI
    """
    for env_var in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        token = os.environ.get(env_var)
        if token:
            return token

    # gh CLI (works on any OS where gh is installed)
    result = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()

    # macOS Keychain: Copilot CLI stores its OAuth token here
    result = subprocess.run(
        ["security", "find-generic-password", "-s", "copilot-cli", "-w"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()

    raise EnvironmentError(
        "No GitHub token found. Set COPILOT_GITHUB_TOKEN in your .env file "
        "(fine-grained PAT with 'Copilot' read permission)."
    )


def _exchange_for_copilot_token(oauth_token: str) -> str:
    """Exchange a ghu_ OAuth token for a short-lived Copilot API token.

    The returned token (tid=...) is accepted by api.githubcopilot.com and
    unlocks the full model catalog (Claude, Gemini, etc.) available to your plan.
    Tokens are valid for ~30 minutes; results are cached to avoid repeat exchanges.
    """
    global _copilot_token_cache
    cached_token, expires_at = _copilot_token_cache
    # Reuse if still valid with a 60-second safety margin
    if cached_token and time.time() < expires_at - 60:
        return cached_token

    resp = requests.get(
        _TOKEN_EXCHANGE_URL,
        headers={
            "Authorization": f"token {oauth_token}",
            "Accept": "application/json",
            "Editor-Version": "vscode/1.99.0",
            "Editor-Plugin-Version": "copilot-chat/0.26.0",
            "Copilot-Integration-Id": "vscode-chat",
            "User-Agent": "GithubCopilot/1.143.0",
        },
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    token = data["token"]
    expires_at = float(data.get("expires_at", time.time() + 1800))
    _copilot_token_cache = (token, expires_at)
    return token


def _get_oauth_token() -> str:
    """Return a bearer token ready for api.githubcopilot.com.

    - If the raw credential is a ghu_ OAuth token (from the Copilot CLI keychain),
      exchange it for a short-lived Copilot API token to unlock all plan models.
    - If it's a PAT (ghp_ / github_pat_), use it directly (limited model set).
    """
    raw = _get_raw_token()
    # Only ghu_ (GitHub App user tokens) support the Copilot token exchange.
    # PATs (ghp_ / github_pat_) and OAuth App tokens (gho_) are used directly.
    if raw.startswith("ghu_"):
        return _exchange_for_copilot_token(raw)
    return raw

FREE_MODELS : List[Dict] = [
     # GPT
    {"id": "gpt-4.1",                "name": "GPT-4.1",                  "context_size": "128K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 0.0},
    {"id": "gpt-5-mini",             "name": "GPT-5 mini",               "context_size": "192K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 0.0},
    #{"id": "raptor-mini-preview", "name": "Raptor mini (Preview)", "context_size": "264K", "capabilities": ["Tools", "Vision"], "multiplier": 0.0},
]
   
REGUALR_MODELS: List[Dict] = [
    {"id": "claude-haiku-4.5",       "name": "Claude Haiku 4.5",         "context_size": "160K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 0.33},
    {"id": "gemini-3-flash-preview", "name": "Gemini 3 Flash (Preview)", "context_size": "173K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 0.33},
    {"id": "gemini-3.5-flash",       "name": "Gemini 3.5 Flash",         "context_size": "192K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 0.33},
]

PREMIUM_MODEL_CATALOG: List[Dict] = [
    {"id": "claude-sonnet-4.5",      "name": "Claude Sonnet 4.5",        "context_size": "160K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 1.0},
    {"id": "claude-sonnet-4.6",      "name": "Claude Sonnet 4.6",        "context_size": "160K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 1.0},
    {"id": "gemini-2.5-pro",         "name": "Gemini 2.5 Pro",           "context_size": "173K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 1.0},
    {"id": "gemini-3.1-pro-preview", "name": "Gemini 3.1 Pro (Preview)", "context_size": "173K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 1.0},
    {"id": "gpt-5.2",                "name": "GPT-5.2",                  "context_size": "192K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 1.0},
    {"id": "gpt-5.4",                "name": "GPT-5.4",                  "context_size": "400K", "capabilities": ["Chat", "Vision", "Tools"], "multiplier": 1.0},
]

MODEL_CATALOG: List[Dict] = FREE_MODELS + REGUALR_MODELS + PREMIUM_MODEL_CATALOG
VALID_MODEL_IDS = {m["id"] for m in MODEL_CATALOG}


def _get_client() -> OpenAI:
    token = _get_oauth_token()
    return OpenAI(
        base_url=GITHUB_COPILOT_ENDPOINT,
        api_key=token,
        default_headers={
            "Editor-Version": "vscode/1.99.0",
            "Editor-Plugin-Version": "copilot-chat/0.26.0",
            "Copilot-Integration-Id": "vscode-chat",
            "User-Agent": "GithubCopilot/1.143.0",
        },
    )


def list_models(tier: Optional[str] = None) -> List[Dict]:
    """Return models. tier='free'|'regular'|'premium' to filter, else all."""
    if tier == "free":
        return FREE_MODELS
    if tier == "regular":
        return REGUALR_MODELS
    if tier == "premium":
        return PREMIUM_MODEL_CATALOG
    return MODEL_CATALOG


def run_prompt(
    prompt: str,
    model: str = "gpt-4.1",
    system: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    top_p: float = 1.0,
) -> str:
    """Send a prompt to the GitHub Models API and return the response text.

    Args:
        prompt:      User message to send.
        model:       Model ID from MODEL_CATALOG.
        system:      Optional system prompt.
        temperature: Sampling temperature (0.0 – 2.0).
        max_tokens:  Maximum tokens in the response.
        top_p:       Nucleus sampling probability.
    """
    if model not in VALID_MODEL_IDS:
        valid = ", ".join(sorted(VALID_MODEL_IDS))
        raise ValueError(f"Unknown model '{model}'. Valid options: {valid}")

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    client = _get_client()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
    )

    return response.choices[0].message.content.strip()
