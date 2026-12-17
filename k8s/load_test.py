"""Send predictions from inside the cluster and count failures. See README.md."""

import json
import sys
import threading
import time
import urllib.request

URL = "http://api/predict"
TEXT = "The bank charged me a fee twice and nobody can explain why. " * 10
seconds, workers = int(sys.argv[1]), int(sys.argv[2])
results: list[tuple[bool, float]] = []
end = time.monotonic() + seconds


def work() -> None:
    body = json.dumps({"text": TEXT}).encode()
    while time.monotonic() < end:
        start = time.monotonic()
        request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                ok = response.status == 201
        except OSError:
            ok = False
        results.append((ok, time.monotonic() - start))


threads = [threading.Thread(target=work) for _ in range(workers)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()

times = sorted(duration for _, duration in results)
failed = sum(not ok for ok, _ in results)
print(f"{len(results)} requests, {failed} failed, {len(results) / seconds:.0f} per second")
print(f"median {times[len(times) // 2] * 1000:.0f} ms, 95% under {times[int(len(times) * 0.95)] * 1000:.0f} ms")
