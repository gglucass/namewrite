"""Records an AI call your app made, as one line of JSON.

In an eval run, tinyeval sets TINYEVAL_CALLS to a file and the call goes there, so a failing eval shows every call
it made. Elsewhere, with TINYEVAL_CALLS_URL set, the call is posted there in the background, with
TINYEVAL_CALLS_KEY as a bearer token. With neither set, it does nothing.

Copy this file into your app: it needs only Python's standard library. The fields:
https://github.com/evalship-hq/tinyeval/blob/main/formats.md
"""

import json
import os
import sys
import threading
import urllib.error
import urllib.request

USER_AGENT = "tinyeval-record/1"


def record(call, url=None, key=None, **fields):
    """Records the AI call named `call`, with fields such as input, output, context, model, duration_ms or cost.

    Returns the thread that posts it, to join where the process may stop first (a serverless function), or None.
    """
    line = {"call": call}
    line.update((k, v) for k, v in fields.items() if v is not None)
    path = os.environ.get("TINYEVAL_CALLS")
    if path:
        # An eval run: its calls stay out of production's.
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
        return None
    url = url or os.environ.get("TINYEVAL_CALLS_URL")
    if not url:
        return None
    if key is None:
        key = os.environ.get("TINYEVAL_CALLS_KEY")
    thread = threading.Thread(target=_post_quietly, args=(url, key, line), daemon=True)
    thread.start()
    return thread


def post(url, key, body, timeout=5):
    """Posts body as JSON and returns the reply. Raises on a network error or an error status, with its body."""
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise RuntimeError("%s: %s" % (e.code, e.read().decode("utf-8", "replace")[:500])) from None


def _post_quietly(url, key, line):
    try:
        post(url, key, line)
    except Exception as e:  # never in the app's way
        print("tinyeval: couldn't send the call %s: %s" % (line["call"], e), file=sys.stderr)
