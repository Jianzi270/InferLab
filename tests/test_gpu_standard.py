"""The E002 protocol and per-level checkpoints, without a GPU or a server."""

import json
import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from backend import gpu_experiment as gpu


class StandardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.model = self.folder / "model.gguf"
        self.model.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))
        self.bench = self.folder / "llama-bench"
        self.bench.touch()
        self.devices = [dict(uuid="GPU-1", name="Sample")]
        self.cancel = Event()
        self.progress = Mock()
        self.seen = []
        self.args = dict(kind="standard", uuids=["GPU-1"], threads=4, model=str(self.model))
        self.edit = lambda i, rows: None
        self.commands = []
        self.missing_power_at = None
        self.patch("backend.gpu_experiment._resolve_devices", return_value=(["CUDA0"], {}))
        self.patch("backend.gpu_experiment.execute", side_effect=self.fake_run)
        meter = self.patch("backend.gpu_experiment.Measurement")
        meter.return_value.__enter__.return_value.summary.side_effect = self.energy

    def patch(self, name, **kwargs):
        p = patch(name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def fake_run(self, folder, record, cancel, **kwargs):
        argv = record["argv"]
        self.commands.append(argv)
        i = len(self.commands)
        self.assertEqual(record["id"], f"case-{i}")
        for key, value in (("-b", "512"), ("-ub", "512"), ("-p", "512"), ("-n", "128"),
                           ("-dev", "CUDA0"), ("-ngl", "999"), ("-r", "1")):
            self.assertEqual(argv[argv.index(key) + 1], value)
        common = dict(model_filename=str(self.model), devices="CUDA0", backends="CUDA", n_batch=512,
                      n_threads=4, n_gpu_layers=999, n_ubatch=512, type_k="f16", type_v="f16")
        rows = [dict(**common, n_prompt=512, n_gen=0, samples_ts=[[900, 100, 600, 700, 500][i-1]]),
                dict(**common, n_prompt=0, n_gen=128, samples_ts=[[55, 90, 120, 40, 170][i-1]])]
        self.edit(i, rows)
        record.update(stdout=f"raw/case-{i}.stdout", stderr=f"raw/case-{i}.stderr")
        (folder / record["stdout"]).write_text(json.dumps(rows), encoding="utf8")
        (folder / record["stderr"]).write_text("offloaded 25/25 layers to GPU", encoding="utf8")

    def energy(self, tokens):
        self.assertEqual(tokens, 640)
        i = len(self.commands)
        power = None if i == self.missing_power_at else i * 10
        return dict(duration_s=i, avg_power_w=power, peak_power_w=i * 20, peak_mib=500 + i,
                    tokens_per_j=tokens / (power * i) if power else None,
                    per_gpu=[dict(uuid="GPU-1", avg_power_w=power, util_pct=3*i,
                                  throttle_reasons=["限制"] if i == 2 else [])])

    def run_test(self, **changes):
        return gpu.experiment(gpu.RunRequest(**{**self.args, **changes}), self.bench, self.folder,
                              self.devices, self.cancel, self.progress, self.seen.append)

    def test_five_processes_and_independent_phase_medians(self):
        result = self.run_test()
        self.assertEqual(result["kind"], "standard")
        self.assertEqual(result["repeats"], 5)
        self.assertEqual(len(self.commands), 5)
        self.assertEqual(result["samples"], self.seen)
        self.assertEqual([r["sample"] for r in self.seen], [1, 2, 3, 4, 5])
        self.assertTrue(all((self.folder / r["raw"]["stdout"]).is_file() for r in self.seen))
        row, = result["rows"]
        self.assertEqual((row["prefill_min"], row["prefill"], row["prefill_max"]), (100, 600, 900))
        self.assertEqual((row["decode_min"], row["decode"], row["decode_max"]), (40, 90, 170))
        self.assertEqual((row["duration_s"], row["peak_mib"], row["peak_power_w"]), (15, 505, 100))
        self.assertAlmostEqual(row["avg_power_w"], 550 / 15)
        self.assertAlmostEqual(row["tokens_per_j"], 3200 / 550)
        self.assertEqual(row["per_gpu"][0]["util_pct"], 11)
        self.assertEqual(row["per_gpu"][0]["throttle_reasons"], ["限制"])
        self.assertEqual(set(row["costs"]), {"decode", "prefill"})
        json.dumps(result, allow_nan=False)

    def test_missing_power_does_not_inflate_efficiency(self):
        self.missing_power_at = 3
        row, = self.run_test()["rows"]
        self.assertIsNone(row["tokens_per_j"])
        self.assertIsNone(row["avg_power_w"])

    def test_invalid_request_rejected(self):
        for change in (dict(uuids=["GPU-1", "GPU-2"]), dict(batch=16), dict(levels=[512]), dict(repeats=0),
                       dict(repeats=21), dict(ubatch=1024), dict(context=512)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_test(**change)
        self.assertFalse(self.commands)

    def test_custom_standard_workload_options(self):
        def custom_run(folder, record, cancel, **kwargs):
            argv = record["argv"]
            self.commands.append(argv)
            i = len(self.commands)
            for key, value in (("-b", "1024"), ("-ub", "256"), ("-p", "2048"), ("-n", "64"),
                               ("-d", "1024"), ("-ctk", "q8_0"), ("-ctv", "q8_0"), ("-fa", "on")):
                self.assertEqual(argv[argv.index(key) + 1], value)
            common = dict(model_filename=str(self.model), devices="CUDA0", backends="CUDA", n_batch=1024,
                          n_threads=4, n_gpu_layers=999, n_ubatch=256, n_depth=1024,
                          type_k="q8_0", type_v="q8_0", flash_attn=1)
            rows = [dict(**common, n_prompt=2048, n_gen=0, samples_ts=[800.0]),
                    dict(**common, n_prompt=0, n_gen=64, samples_ts=[80.0])]
            record.update(stdout=f"raw/case-{i}.stdout", stderr=f"raw/case-{i}.stderr")
            (folder / record["stdout"]).write_text(json.dumps(rows), encoding="utf8")
            (folder / record["stderr"]).write_text("offloaded 25/25 layers to GPU", encoding="utf8")

        def custom_energy(tokens):
            self.assertEqual(tokens, 2048 + 64)
            return dict(duration_s=2, avg_power_w=50, peak_power_w=60, peak_mib=600,
                        tokens_per_j=tokens / 100, per_gpu=[dict(uuid="GPU-1", avg_power_w=50, util_pct=50,
                                                                 throttle_reasons=[])])

        with patch("backend.gpu_experiment.execute", side_effect=custom_run), \
             patch("backend.gpu_experiment.Measurement") as meter:
            meter.return_value.__enter__.return_value.summary.side_effect = custom_energy
            result = self.run_test(prompt=2048, generation=64, depth=1024, batch=1024,
                                   ubatch=256, repeats=2, kv_cache="q8_0")
        self.assertEqual(len(self.commands), 2)
        self.assertEqual(result["repeats"], 2)
        self.assertEqual(result["prompt_tokens"], 2048)
        self.assertEqual(result["generated_tokens"], 64)
        self.assertEqual(result["config"]["kv_cache"], "q8_0")
        self.assertEqual(result["rows"][0]["batch"], 1024)

    def test_invalid_microbatch_is_not_scored(self):
        self.edit = lambda i, rows: [r.update(n_ubatch=256) for r in rows] if i == 2 else None
        with self.assertRaisesRegex(ValueError, "微批"):
            self.run_test()
        self.assertEqual(len(self.seen), 2)
        self.assertTrue(self.seen[-1]["error"])

    def test_backend_change_invalidates_repeats(self):
        self.edit = lambda i, rows: [r.update(build_commit=str(i)) for r in rows]
        with self.assertRaisesRegex(ValueError, "后端"):
            self.run_test()
        self.assertEqual(len(self.seen), 2)

    def test_model_file_replacement_invalidates_repeats(self):
        self.edit = lambda i, rows: self.model.write_bytes(b"replaced") if i == 2 else None
        with self.assertRaisesRegex(ValueError, "模型文件"):
            self.run_test()
        self.assertEqual(len(self.seen), 2)

    def test_cancel_after_sample(self):
        self.edit = lambda i, rows: self.cancel.set()
        with self.assertRaises(CancelledError):
            self.run_test()
        self.assertEqual(len(self.seen), 1)

    def test_hybrid_and_batch_emit_each_level_including_failed(self):
        for kind, levels in (("hybrid", [0, 12]), ("single", [128, 512])):
            self.seen.clear()
            with patch.object(gpu, "_measure", side_effect=[
                dict(error="out of memory", decode=None),
                dict(error=None, decode=80, prefill=900, batch=512, backend=dict(n_ubatch=512)),
            ]):
                result = self.run_test(kind=kind, levels=levels)
            self.assertEqual(len(self.seen), 2)
            self.assertEqual(self.seen, result["rows"])
            self.assertNotIn("samples", result)

    def test_load_emits_before_starting_next_level(self):
        def run_load(bench, model, device, threads, batch, levels, *args, **kwargs):
            self.assertEqual(len(self.seen), levels[0] - 1)
            self.assertEqual(kwargs["context"], 512)
            return [dict(concurrency=levels[0], decode=80)]

        with patch("backend.gpu_load.run_load", side_effect=run_load):
            self.run_test(kind="load", levels=[1, 2])
        self.assertEqual([r["concurrency"] for r in self.seen], [1, 2])
