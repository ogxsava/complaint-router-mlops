"""Check a deployed version from inside the cluster: predict, correct and read back.

Arguments: model version, API version and, optionally, another address.
"""

import json
import sys
import urllib.request

MODEL, API = sys.argv[1:3]
URL = sys.argv[3] if len(sys.argv) > 3 else "http://api"


def call(path: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


ready = call("/ready")
assert (ready["model_version"], ready["api_version"]) == (MODEL, API), ready

clear = call("/predict", {"text": "My mortgage company lost my escrow payment and charged a late fee."})
assert clear["predicted_department"] == "mortgage" and clear["routed_automatically"], clear

call("/feedback", {"complaint_id": clear["id"], "department": "bank_account"})
stored = next(c for c in call("/complaints") if c["id"] == clear["id"])
assert stored["final_department"] == "bank_account", stored

print(f"API {API} with model version {MODEL}: prediction, correction and storage work")
