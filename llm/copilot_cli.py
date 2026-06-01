import subprocess
from typing import Dict, List, Optional

from llm.github_models import MODEL_CATALOG, VALID_MODEL_IDS


def list_models() -> List[Dict]:
    return MODEL_CATALOG


def run_prompt(prompt: str, model: Optional[str] = "auto") -> str:
    """Run a prompt through the GitHub Copilot CLI and return the text output.

    Args:
        prompt: The prompt to send.
        model:  Model ID from MODEL_CATALOG. Defaults to 'auto'.
    """
    if model not in VALID_MODEL_IDS:
        valid = ", ".join(sorted(VALID_MODEL_IDS))
        raise ValueError(f"Unknown model '{model}'. Valid options: {valid}")

    cmd = ["copilot", "-p", prompt, "--allow-all-tools", "--model", model]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"copilot CLI exited with code {result.returncode}:\n{result.stderr}"
        )

    return result.stdout.strip()
