#!/usr/bin/env bash
# Run from an ordinary terminal with GitHub network access.
set -euo pipefail

portfolio_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$portfolio_root"
repository="Yujin-Sun/data-science-portfolio"
remote_url="https://github.com/${repository}.git"

if ! command -v gh >/dev/null 2>&1; then
    echo "GitHub CLI is required. On macOS, run: brew install gh"
    echo "Then run this script again."
    exit 1
fi
if ! gh auth status --hostname github.com >/dev/null 2>&1; then
    gh auth login --hostname github.com --git-protocol https --web
fi
account="$(gh api user --jq .login)"
account_lower="$(printf '%s' "$account" | tr '[:upper:]' '[:lower:]')"
if [[ "$account_lower" != "yujin-sun" ]]; then
    echo "Signed in as $account. Switch to Yujin-Sun before publishing."
    exit 1
fi

if [[ ! -e "$portfolio_root/.git" ]]; then
    git init -b main
    git add --all -- .
    python3 tools/check_publication.py
    git -c user.name='Yujin Sun' -c user.email='Yujin-Sun@users.noreply.github.com' \
        commit -m 'Prepare data analysis and PyTorch portfolio for review'
fi
python3 tools/check_publication.py
if [[ -n "$(git status --porcelain)" ]]; then
    echo "The working tree contains changes. Review and commit them before publishing."
    exit 1
fi
current_remote="$(git remote get-url origin 2>/dev/null || true)"
if [[ -n "$current_remote" && "$current_remote" != "$remote_url" ]]; then
    echo "Origin points to a different repository. No remote was changed."
    exit 1
fi
if gh repo view "$repository" --json url >/dev/null 2>&1; then
    echo "$repository already exists. Review it before pushing; this script will not overwrite it."
    exit 1
fi

gh repo create "$repository" --public --description 'Statistics, data analysis, model validation, and CIFAR-10 inference portfolio'
gh auth setup-git --hostname github.com
if [[ -z "$current_remote" ]]; then
    git remote add origin "$remote_url"
fi
git push -u origin main
gh repo view "$repository" --json url --jq .url
