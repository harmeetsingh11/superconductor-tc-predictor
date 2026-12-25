#!/usr/bin/env bash
# Deploy the in-browser demo to its Hugging Face static Space.
#
#   make space-deploy                    (CI does this after every green push to main)
#   DRY_RUN=1 make space-deploy          (build and list what would be uploaded, upload nothing)
#
# Builds the static site from the committed code and models (a `git archive` of HEAD, so the
# Space always shows a specific commit and never uncommitted edits), adds the Space card
# (space/README.md) as README.md, and uploads everything as one commit with the official
# Hugging Face CLI; remote files that are no longer part of the site are removed.
#
# Authentication: the HF_TOKEN environment variable (in CI, the HF_TOKEN repository
# secret), read by the CLI itself, so the token never appears on a command line.
set -euo pipefail

SPACE_ID="${SPACE_ID:-harmeetsingh11/superconductor-tc-predictor}"
HF_CLI_VERSION="2.8.0"

cd "$(git rev-parse --show-toplevel)"
commit="$(git rev-parse --short HEAD)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# Build from the committed package and models, with this project's locked environment.
git archive --format=tar HEAD src models | tar -x -C "$work"
PYTHONPATH="$work/src" uv run --no-sync python -m superconductor_tc.browser_export \
  --models-dir "$work/models" --output "$work/site"
git show HEAD:space/README.md > "$work/site/README.md"
# No LFS/Xet patterns: Hugging Face serves LFS/Xet files from its CDN (another origin, which the
# page's Content-Security-Policy refuses), while small text files come from the Space itself.
echo "# Every file is plain text, served by the Space itself: no LFS/Xet." > "$work/site/.gitattributes"

echo "Commit $commit -> https://huggingface.co/spaces/$SPACE_ID"
if [[ -n "${DRY_RUN:-}" ]]; then
  echo "Dry run; these files would be uploaded:"
  (cd "$work/site" && find . -type f -printf '  %P (%s bytes)\n' | sort)
  exit 0
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is not set; see the README's deployment section." >&2
  exit 1
fi

uvx --from "huggingface_hub==$HF_CLI_VERSION" hf upload "$SPACE_ID" "$work/site" . \
  --repo-type space --delete "*" --commit-message "Deploy $commit"
