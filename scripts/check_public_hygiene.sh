#!/usr/bin/env bash
# Pre-commit / CI public-repository hygiene audit.
# Verifies no corporate emails, internal identifiers, secrets, or private
# student scans/databases are present in tracked or non-ignored files.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

FAILURES=0

fail() {
  echo "[FAIL] $1" >&2
  FAILURES=$((FAILURES + 1))
}

pass() {
  echo "[PASS] $1"
}

# Build sensitive patterns dynamically to avoid embedding literal tokens here.
CORP_DOM="@""google""\.com|@""alphabet""\.com"
SHORTLINK_PAT="(^|[^A-Za-z0-9_])(go/|b/[0-9]{5,}|cl/[0-9]{5,}|sponge/)"
INTERNAL_PATH_PAT="//""depot/|/""google""/src/|g-import-not-at-top"
API_KEY_PAT="AI""za[0-9A-Za-z_-]{20,}"
PEM_PAT="BEGIN [A-Z ]*PRIVATE KEY"

# 1. Verify Git author identity (local runs) & commit log (if commits exist).
if [[ "${GITHUB_ACTIONS:-false}" != "true" ]]; then
  LOCAL_EMAIL="$(git config --local user.email 2>/dev/null || true)"
  if [[ -z "$LOCAL_EMAIL" ]]; then
    fail "Repo-local git user.email is not set. Run: git config --local user.email \"<id>+<user>@users.noreply.github.com\""
  elif echo "$LOCAL_EMAIL" | grep -Eiq "$CORP_DOM"; then
    fail "Repo-local git user.email uses a restricted corporate domain."
  elif [[ "$LOCAL_EMAIL" != *"@users.noreply.github.com" ]]; then
    echo "[WARN] Repo-local git user.email is not a GitHub noreply address ($LOCAL_EMAIL)."
  else
    pass "Repo-local git user.email uses GitHub noreply address."
  fi
fi

if git rev-parse --verify HEAD >/dev/null 2>&1; then
  if git log --format='%ae %ce' | grep -Eiq "$CORP_DOM"; then
    fail "Existing commit history contains a restricted corporate email address."
  else
    pass "Commit history emails clean."
  fi
fi

# 2. Check non-ignored file list for forbidden filenames/extensions.
mapfile -t FILES < <(git ls-files --cached --others --exclude-standard)

BAD_FILES=()
for f in "${FILES[@]}"; do
  case "$f" in
    .env|.env.*)
      [[ "$f" != ".env.example" ]] && BAD_FILES+=("$f")
      ;;
    *.pdf|*.png|*.jpg|*.jpeg|*.webp|*.heic|*.tiff)
      [[ "$f" != docs/*.png ]] && BAD_FILES+=("$f")
      ;;
    *.db|*.sqlite|*.sqlite3|*.pem|*.key|private_mocks/*)
      BAD_FILES+=("$f")
      ;;
    *.json)
      case "$f" in
        data/rubrics/*.json|data/sample_mocks/*.json|eval/*.json) ;;
        *) BAD_FILES+=("$f") ;;
      esac
      ;;
  esac
done

if [[ "${#BAD_FILES[@]}" -gt 0 ]]; then
  fail "Disallowed non-ignored file(s) found: ${BAD_FILES[*]}"
else
  pass "No private scans, databases, secrets, or stray JSON files exposed."
fi

# 3. Scan text contents of non-ignored files (excluding this script itself).
SCAN_FILES=()
for f in "${FILES[@]}"; do
  [[ "$f" == "scripts/check_public_hygiene.sh" ]] && continue
  [[ -f "$f" ]] && SCAN_FILES+=("$f")
done

if [[ "${#SCAN_FILES[@]}" -gt 0 ]]; then
  if grep -Eni "$CORP_DOM" "${SCAN_FILES[@]}" >/dev/null 2>&1; then
    fail "Restricted corporate email reference found in:"
    grep -Eni "$CORP_DOM" "${SCAN_FILES[@]}" >&2 || true
  else
    pass "No corporate email references in repository files."
  fi

  if grep -En "$SHORTLINK_PAT" "${SCAN_FILES[@]}" >/dev/null 2>&1; then
    fail "Internal shortlink pattern found in:"
    grep -En "$SHORTLINK_PAT" "${SCAN_FILES[@]}" >&2 || true
  else
    pass "No internal shortlink patterns in repository files."
  fi

  if grep -En "$INTERNAL_PATH_PAT" "${SCAN_FILES[@]}" >/dev/null 2>&1; then
    fail "Internal source path or lint directive found in:"
    grep -En "$INTERNAL_PATH_PAT" "${SCAN_FILES[@]}" >&2 || true
  else
    pass "No internal source paths or lint directives in repository files."
  fi

  if grep -En "$API_KEY_PAT|$PEM_PAT" "${SCAN_FILES[@]}" >/dev/null 2>&1; then
    fail "Potential API key or private key material found!"
    grep -El "$API_KEY_PAT|$PEM_PAT" "${SCAN_FILES[@]}" >&2 || true
  else
    pass "No hardcoded API keys or PEM private keys found."
  fi
fi

if [[ "$FAILURES" -gt 0 ]]; then
  echo "Public hygiene audit FAILED with $FAILURES issue(s)." >&2
  exit 1
fi

echo "Public hygiene audit PASSED."
