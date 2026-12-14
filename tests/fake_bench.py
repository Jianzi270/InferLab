"""Test-only subprocess. Invoked in a temporary directory, never for real results."""

import json
import sys
from pathlib import Path

args = sys.argv[1:]
if args == ["--help"]:
    print("-m -ngl -t -b -p -n -r -dev --no-warmup")
    print("-o, --output <json|jsonl>")
    sys.exit()

params = dict(zip(args[::2], args[1::2]))
threads = int(params["-t"])
assert params == {
    "-m": params["-m"], "-ngl": "0", "-dev": "none", "-t": str(threads),
    "-p": "512", "-n": "128", "-b": "2048", "-o": "json", "-r": "1",
}
mode = Path(params["-m"]).stem
if mode == "fail" and threads == 2:
    print("partial data", flush=True)
    print("error: model load failed", file=sys.stderr)
    sys.exit(7)

rows = [
    dict(n_prompt=0, n_gen=128, samples_ts=[10 * threads]),
    dict(n_prompt=512, n_gen=0, avg_ts=80 * threads),
]
for row in rows:
    row.update(n_threads=threads, n_gpu_layers=0, build_commit="test")
if mode == "missing":
    del rows[0]["samples_ts"]
print(json.dumps(rows))
