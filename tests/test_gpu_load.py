"""Exercise the temporary service, stream accounting and cleanup without CUDA."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from unittest.mock import patch

from backend import gpu_load as load


# Spawn a local process rather than mocking the socket owner or streaming client.
_FAKE_SERVER = """
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
def arg(name):
    # sys.argv[0] is Python's "-c", also the llama-server context flag.
    return sys.argv[sys.argv.index(name, 1) + 1]
class Service(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
    def do_POST(self):
        assert self.headers['Authorization'] == 'Bearer ' + os.environ['LLAMA_API_KEY']
        assert self.path == '/completion'
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body['stream'] and not body['cache_prompt'] and body['return_tokens']
        if '--custom' in sys.argv:
            assert arg('-ub') == '64' and arg('-c') == '4096'
            assert arg('-ctk') == arg('-ctv') == 'q8_0' and arg('-fa') == 'on'
            assert len(body['prompt']) == 117 and all(type(x) is int for x in body['prompt'])
            assert body['n_predict'] == 7
        else:
            assert isinstance(body['prompt'], str)
            assert arg('-c') == '1024' and arg('-ub') == '512'
        self.send_response(200)
        self.end_headers()
        if '--stall' in sys.argv:
            time.sleep(30)
        for _ in range(body['n_predict']):
            self.wfile.write(b'data: {"tokens":[23]}\\n\\n')
        if '--partial' not in sys.argv:
            result = dict(stop=True)
            if '--custom' in sys.argv:
                result['tokens_evaluated'] = 116 if '--short' in sys.argv else len(body['prompt'])
                result['timings'] = dict(cache_n=int('--cached' in sys.argv))
            self.wfile.write(b'data: ' + json.dumps(result).encode() + b'\\n\\n')
print('offloaded 3/3 layers to GPU')
print('CUDA0 model buffer size = 50.00 MiB', flush=True)
ThreadingHTTPServer((arg('--host'), int(arg('--port'))), Service).serve_forever()
"""


class MetricsTests(unittest.TestCase):
    def test_percentiles_from_requests_not_individual_token_delays(self):
        # Overlapping requests, each 2 output tokens, response ends after the last token.
        m = load._metrics([(0, 0.1, 0.2, i, 2) for i in range(1, 101)])
        self.assertEqual(m["generated_tokens"], 200)
        self.assertEqual(m["decode"], 2)
        self.assertAlmostEqual(m["ttft_ms"], 100)
        self.assertAlmostEqual(m["itl_ms"], 100)
        self.assertEqual(m["p95_ms"], 95000)
        self.assertEqual(m["p99_ms"], 99000)


@unittest.skipUnless(load.psutil, "psutil required to verify socket ownership")
class LoadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bench = Path(tmp.name) / "llama-bench"
        self.server = self.bench.with_name("llama-server.exe" if os.name == "nt" else "llama-server")
        self.server.touch()
        self.cancel = Event()
        self.children = []
        self.flags = []
        original = subprocess.Popen

        def spawn(args, **options):
            self.assertEqual(args[0], str(self.server))
            self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
            self.assertNotIn(options["env"]["LLAMA_API_KEY"], args)
            self.assertEqual(options["env"]["CUDA_VISIBLE_DEVICES"], "GPU-A")
            p = original([sys.executable, "-c", _FAKE_SERVER, *args[1:], *self.flags], **options)
            self.children.append(p)
            return p

        for replacement in (patch.object(subprocess, "Popen", side_effect=spawn),
                            patch("backend.gpu_monitor.sample", return_value=[])):
            replacement.start()
            self.addCleanup(replacement.stop)

    def tearDown(self):
        for p in self.children:
            self.assertIsNotNone(p.poll(), "load test leaked a service")

    def run_level(self, **kwargs):
        return load.run_load(self.bench, Path("a.gguf"), "CUDA0", 2, 512, [2], self.cancel,
                             lambda _: None, "GPU-A", **kwargs)[0]

    def test_no_service_does_not_contact_a_running_server(self):
        self.server.unlink()
        with self.assertRaisesRegex(ValueError, "llama-server"):
            self.run_level()
        self.assertFalse(self.children)

    def test_three_measured_waves_exclude_warmup(self):
        row = self.run_level()
        self.assertIsNone(row["error"], row["error"])
        self.assertEqual(row["request_count"], 6)
        self.assertEqual(row["generated_tokens"], 192)
        self.assertEqual(row["offloaded"], 3)
        self.assertGreater(row["decode"], 0)
        self.assertGreaterEqual(row["p99_ms"], row["ttft_ms"])
        self.assertIsNone(row["peak_mib"])

    def test_partial_response_is_not_a_measurement(self):
        self.flags = ["--partial"]
        row = self.run_level()
        self.assertIn("提前中断", row["error"])
        self.assertIsNone(row["decode"])

    def test_custom_lengths_context_per_slot_and_repeats(self):
        self.flags = ["--custom"]
        row = self.run_level(prompt=117, generation=7, context=2048, repeats=2, ubatch=64, kv_cache="q8_0")
        self.assertIsNone(row["error"], row["error"])
        self.assertEqual(row["request_count"], 4)
        self.assertEqual(row["generated_tokens"], 28)
        self.assertEqual(row["context_tokens"], 2048)

    def test_cached_or_short_prompts_are_not_measurements(self):
        for flag in ("--short", "--cached"):
            self.flags = ["--custom", flag]
            row = self.run_level(prompt=117, generation=7, context=2048, ubatch=64, kv_cache="q8_0")
            self.assertIn("117", row["error"])
            self.assertIsNone(row["decode"])

    def test_context_cannot_be_smaller_than_workload(self):
        with self.assertRaisesRegex(ValueError, "上下文"):
            self.run_level(prompt=127, generation=2, context=128)
        self.assertFalse(self.children)

    def test_timeout_kills_a_stalled_server_before_joining_workers(self):
        self.flags = ["--stall"]
        start = time.monotonic()
        with patch.object(load, "_WAVE_TIMEOUT", 0.5):
            row = self.run_level()
        self.assertTrue(row["error"])
        self.assertLess(time.monotonic() - start, 10)

    def test_cancelled_during_startup(self):
        with patch.object(load, "_ready", side_effect=CancelledError):
            with self.assertRaises(CancelledError):
                self.run_level()
        self.assertEqual(len(self.children), 1)
