"""Update a clean Darkroom checkout and start the local Streamlit app."""
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, timeout=45,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"},
        stdin=subprocess.DEVNULL,
    ).strip()


def update():
    if git("branch", "--show-current") != "main":
        return "Using your current branch."
    if git("status", "--porcelain"):
        return "Local changes found. Starting your existing version."
    if git("rev-parse", "--abbrev-ref", "@{upstream}") != "origin/main":
        return "Using your existing version (custom upstream)."
    git("fetch", "--no-tags", "origin", "main")
    git("merge", "--ff-only", "FETCH_HEAD")
    return "Starting Darkroom."


if __name__ == "__main__":
    try:
        try:
            print(update(), flush=True)
        except (OSError, subprocess.SubprocessError):
            print("Update unavailable. Starting the installed version.", flush=True)
        sys.exit(subprocess.call(
            [sys.executable, "-m", "streamlit", "run", "app.py"], cwd=ROOT
        ))
    except KeyboardInterrupt:
        print("\nDarkroom stopped.", flush=True)
