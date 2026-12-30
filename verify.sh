#!/usr/bin/env bash
set -euo pipefail

# Refuse Python optimization flags with literal exit code 2
if [[ "${PYTHONOPTIMIZE:-}" != "" && "${PYTHONOPTIMIZE:-}" != "0" ]]; then
  echo "REFUSED: PYTHONOPTIMIZE=${PYTHONOPTIMIZE} is forbidden." >&2
  exit 2
fi

PY="${PYTHON:-python3}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# Verify python3 -O refusal explicitly
set +e
"$PY" -O scripts/prove_theorem_1.py >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 "$PY" scripts/prove_theorem_1.py >/dev/null 2>&1
RC_ENV=$?
set -e
if [[ "$RC_O" -ne 2 || "$RC_ENV" -ne 2 ]]; then
  echo "FAIL: optimization refusal exit codes must be 2 (got -O:$RC_O, PYTHONOPTIMIZE=1:$RC_ENV)" >&2
  exit 1
fi
echo "OPT_REFUSAL=PASS (-O:2, PYTHONOPTIMIZE=1:2)"

# Clean any stray bytecode
find . -path ./.git -prune -o -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
find . -path ./.git -prune -o -name '*.pyc' -delete 2>/dev/null || true

# Run all exact analytical & numerical proof scripts (with -B so zero .pyc written)
"$PY" -B scripts/prove_theorem_1.py
"$PY" -B scripts/prove_theorem_2.py
"$PY" -B scripts/prove_theorem_5.py
"$PY" -B scripts/prove_theorem_3_4.py
"$PY" -B scripts/audit_literature.py
"$PY" -B scripts/tamper_tests.py

# Independent zero-warning ISO C++17 compile & cross-check
TMPBIN="$(mktemp /tmp/pc2265_xchk.XXXXXX)"
TMPED="$(mktemp /tmp/pc2265_ed.XXXXXX)"
trap 'rm -f "$TMPBIN" "$TMPED"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror src/crosscheck.cpp -o "$TMPBIN"
"$TMPBIN" data
g++ -std=c++17 -O2 -Wall -Wextra -Werror src/su2_torus_ed.cpp -o "$TMPED"
echo "ED_ENGINE_COMPILE=PASS (-std=c++17 -O2 -Wall -Wextra -Werror)"

# Hygiene, leak scan, balanced math, and SHA-256 manifest verification
"$PY" -B scripts/check_hygiene.py check
echo "VERIFY_SH=PASS"
