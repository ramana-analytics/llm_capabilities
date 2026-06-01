"""
GitHub Device Flow — get a ghu_ token using the VS Code Copilot GitHub App.

Usage:
    python scripts/get_token.py

The script will:
  1. Request a device code
  2. Open github.com/login/device in your browser
  3. Poll until you authorize
  4. Write COPILOT_GITHUB_TOKEN=ghu_... to .env
"""

import sys
import time
import webbrowser
from pathlib import Path

import requests

# VS Code Copilot's registered GitHub App client ID (public, from extension source)
CLIENT_ID = "Iv1.b507a08c87ecfe98"
DEVICE_CODE_URL = "https://github.com/login/device/code"
TOKEN_URL = "https://github.com/login/oauth/access_token"
ENV_FILE = Path(__file__).parent.parent / ".env"


def request_device_code() -> dict:
    resp = requests.post(
        DEVICE_CODE_URL,
        headers={"Accept": "application/json"},
        data={"client_id": CLIENT_ID, "scope": "read:user"},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


def poll_for_token(device_code: str, interval: int) -> str:
    while True:
        time.sleep(interval)
        resp = requests.post(
            TOKEN_URL,
            headers={"Accept": "application/json"},
            data={
                "client_id": CLIENT_ID,
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        error = data.get("error")
        if error == "authorization_pending":
            print(".", end="", flush=True)
            continue
        elif error == "slow_down":
            interval += 5
            print("s", end="", flush=True)
            continue
        elif error == "expired_token":
            print("\nDevice code expired. Run the script again.")
            sys.exit(1)
        elif error == "access_denied":
            print("\nAuthorization denied.")
            sys.exit(1)
        elif error:
            print(f"\nUnexpected error: {error}")
            sys.exit(1)

        token = data.get("access_token", "")
        if token:
            return token


def write_to_env(token: str) -> None:
    lines = ENV_FILE.read_text().splitlines() if ENV_FILE.exists() else []
    updated = False
    for i, line in enumerate(lines):
        if line.startswith("COPILOT_GITHUB_TOKEN="):
            lines[i] = f"COPILOT_GITHUB_TOKEN={token}"
            updated = True
            break
    if not updated:
        lines.append(f"COPILOT_GITHUB_TOKEN={token}")
    ENV_FILE.write_text("\n".join(lines) + "\n")


def main():
    print("Requesting device code from GitHub...")
    data = request_device_code()

    user_code = data["user_code"]
    device_code = data["device_code"]
    verification_uri = data["verification_uri"]
    interval = data.get("interval", 5)
    expires_in = data.get("expires_in", 900)

    print(f"\nOpen this URL in your browser:  {verification_uri}")
    print(f"Enter this code:                 {user_code}")
    print(f"\n(expires in {expires_in // 60} minutes)")
    print("\nAttempting to open browser automatically...")
    webbrowser.open(verification_uri)

    print("\nWaiting for authorization", end="", flush=True)
    token = poll_for_token(device_code, interval)

    print(f"\n\nSuccess! Token prefix: {token[:10]}...")
    write_to_env(token)
    print(f"Written to {ENV_FILE}")
    print("\nRestart your Python process to pick up the new token.")


if __name__ == "__main__":
    main()
