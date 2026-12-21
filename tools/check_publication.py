"""Audit the staged/tracked publication files without displaying secret values."""

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOKEN_PATTERNS = {
    "API or access token": re.compile(r"\b(?:sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "credential URL": re.compile(r"(?:https?|postgresql|postgres|mysql|redis)(?:\+[A-Za-z0-9_]+)?://[^\s/:@]+:[^\s/@]+@"),
    "credential literal": re.compile(r'''(?i)(?:api_?key|password|passwd|access_token|client_secret)\s*[:=]\s*["'][^"'\n]{4,}["']'''),
}
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".safetensors", ".onnx", ".bin", ".pkl", ".pickle", ".joblib", ".pem", ".key", ".7z", ".zip", ".webm", ".mp4", ".pdf", ".srt", ".sqlite", ".sqlite3", ".db", ".log"}


def is_environment_file(path):
    name = Path(path).name.lower()
    return name == ".env" or name.startswith(".env.") or name.endswith(".env")


def is_secret_file(path):
    item = Path(path)
    name = item.name.lower()
    return (is_environment_file(item) or item.suffix.lower() in {".pem", ".key"}
            or (name.startswith(("credentials", "secrets")) and item.suffix.lower() == ".json"))


def inspection_texts(text, suffix):
    """Decode notebook source and adjacent Python string literals without execution."""
    texts = [text]
    sources = []
    if suffix == ".ipynb":
        notebook = json.loads(text)
        for cell in notebook.get("cells", []):
            source = cell.get("source", [])
            source = source if isinstance(source, str) else "".join(source)
            texts.append(source)
            if cell.get("cell_type") == "code":
                sources.append(source)
    elif suffix == ".py":
        sources.append(text)
    for source in sources:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        texts.extend(
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )
    return texts


def secret_values(paths):
    values = set()
    for path in paths:
        if is_secret_file(path):
            raise ValueError("environment and secret files cannot be used as input")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
                continue
            value = line.split("=", 1)[1].strip().strip("\"'")
            if len(value) >= 8:
                values.add(value)
    return values


def audit(paths, known_secrets=()):
    findings = []
    for relative in paths:
        path = ROOT / relative
        blocked = False
        if is_environment_file(path):
            findings.append((relative, "environment file"))
            blocked = True
        elif is_secret_file(path):
            findings.append((relative, "secret file"))
            blocked = True
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            findings.append((relative, "excluded binary or downloaded material"))
            blocked = True
        if any(part in {".venv", "venv", "__pycache__", "outputs", ".obsidian", ".aws", ".ssh"} for part in Path(relative).parts):
            findings.append((relative, "local-only directory"))
            blocked = True
        if Path(relative).parts[0] == "data" and relative != "data/README.md":
            findings.append((relative, "raw dataset"))
            blocked = True
        if blocked:
            # Check forbidden paths by name only; never read their indexed blobs.
            continue
        # Inspect the index blob, which is exactly what the next commit contains.
        staged = subprocess.run(["git", "show", f":{relative}"], cwd=ROOT, capture_output=True, check=True).stdout
        if len(staged) > 2 * 1024 * 1024:
            findings.append((relative, "file larger than 2 MiB"))
        text = staged.decode("utf-8", errors="replace")
        inspected = inspection_texts(text, path.suffix)
        for label, pattern in TOKEN_PATTERNS.items():
            if any(pattern.search(value) for value in inspected):
                findings.append((relative, label))
        if any(secret in value for secret in known_secrets for value in inspected):
            findings.append((relative, "matches a local credential value"))
        if path.suffix == ".ipynb":
            notebook = json.loads(text)
            if any(c.get("outputs") or c.get("execution_count") is not None for c in notebook["cells"]):
                findings.append((relative, "notebook contains saved execution state"))
            if notebook.get("metadata", {}).get("widgets"):
                findings.append((relative, "notebook contains widget state"))
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--secrets-file", action="append", type=Path, default=[])
    args = parser.parse_args()
    result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    files = [p for p in result.stdout.decode().split("\0") if p]
    if not files:
        print("FAIL: no staged/tracked files to audit", file=sys.stderr)
        return 1
    try:
        secrets = secret_values(args.secrets_file)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    findings = audit(files, secrets)
    for name, reason in findings:
        print(f"FAIL: {name}: {reason}", file=sys.stderr)
    if findings:
        return 1
    print(f"PASS: {len(files)} staged/tracked files; no detected credentials, raw data, weights, or notebook outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
