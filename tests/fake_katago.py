"""Stands in for ``katago analysis`` in tests: same JSON-lines protocol, uniform-ish policy."""

import json
import sys

for line in sys.stdin:
    query = json.loads(line)
    for turn in query["analyzeTurns"]:
        policy = [1.0 / 362] * 362
        if turn < len(query["moves"]):
            policy[0] = 0.5  # A19 is always the favourite
        print(json.dumps({"id": query["id"], "turnNumber": turn, "policy": policy}), flush=True)
