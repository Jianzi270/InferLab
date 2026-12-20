"""Search policy tests. No inference executable or model weights required."""

import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from backend.optimizer import Search, decide, evaluate, plan, search


def request(**kwargs):
    defaults = dict(models=["base"], threads=[1], batches=[512], gpu_layers=[0], caches=["f16"])
    return Search(**(defaults | kwargs))


def sample(decode, prefill=100, peak=400):
    return dict(status="completed", decode=decode, prefill=prefill, peak_mib=peak)


class PlanTests(unittest.TestCase):
    def setUp(self):
        cpu_count = patch("backend.optimizer.os.cpu_count", return_value=8)
        cpu_count.start()
        self.addCleanup(cpu_count.stop)
        self.flags = dict(ngl=True, batch=True, json_output=True, device=True, cache_type_k=True,
                          cache_type_v=True, flash_attn=True, depth=True, ubatch=True)
        self.caps = dict(exists=True, supported_flags=self.flags, gpu_devices=["GPU0"])
        self.model = dict(name="Example", architecture="test", total_params=100, n_layers=4)
        self.models = {"base": self.model}

    def test_budget_is_deterministic_without_replacement_and_preserves_baseline(self):
        models = self.models | {"quant": self.model | {"quant_type": "Q4_K_M"}}
        axes = dict(models=["base", "quant"], threads=[4, 1, 8], batches=[512, 256],
                    gpu_layers=[0, 5], caches=["f16", "q4_0"])
        for budget in (2, 3, 8, 47, 48, 49):
            with self.subTest(budget=budget):
                req = request(**axes, budget=budget)
                total, rows = plan(req, models, self.caps)
                self.assertEqual(total, 48)
                self.assertEqual((total, rows), plan(req, models, self.caps))
                self.assertEqual(len(rows), min(budget, total))
                self.assertEqual(len({frozenset(row.items()) for row in rows}), len(rows))
                self.assertEqual(rows[0], dict(model="base", threads=4, batch=512,
                                               gpu_layers=0, kv_cache="f16"))
                if budget >= 3:
                    for field, values in zip(("model", "threads", "batch", "gpu_layers", "kv_cache"),
                                             axes.values()):
                        self.assertEqual({r[field] for r in rows}, set(values))

    def test_invalid_values_and_capabilities(self):
        invalid = [
            dict(threads=[True]), dict(threads=[1, 1]), dict(threads=[0]), dict(threads=[9]),
            dict(batches=[]), dict(batches=[8193]), dict(batches=[-1]), dict(gpu_layers=[-1]),
            dict(gpu_layers=[6]), dict(caches=["q9"]), dict(caches=["f16", "f16"]),
            dict(models=["base", "base"]), dict(threads=[1, 2], budget=1), dict(budget=129),
            dict(repeats=1), dict(min_decode=float("nan")), dict(min_prefill=-1), dict(max_rss_mib=0),
            dict(prompt=0), dict(generation=0), dict(depth=-1), dict(ubatch=1024),
            dict(objective="unsupported"), dict(unexpected=True),
        ]
        for args in invalid:
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(request(**args), self.models, self.caps)
        for caps, args in [
            (dict(exists=False), {}),
            (dict(gpu_devices=[]), dict(gpu_layers=[2])),
            (dict(supported_flags=self.flags | {"json_output": False}), {}),
            (dict(supported_flags=self.flags | {"flash_attn": False}), dict(caches=["q4_0"])),
            (dict(supported_flags=self.flags | {"depth": False}), dict(depth=256)),
            (dict(supported_flags=self.flags | {"ubatch": False}), dict(ubatch=128)),
        ]:
            with self.subTest(caps=caps), self.assertRaises(ValueError):
                plan(request(**args), self.models, self.caps | caps)
        with self.assertRaises(ValueError):
            plan(request(models=["base", "other"]),
                 self.models | {"other": self.model | {"total_params": 200}}, self.caps)

    def test_budget_includes_cpu_gpu_pair_with_identical_other_settings(self):
        req = request(threads=[8, 4], batches=[512, 256], gpu_layers=[0, 5],
                      caches=["f16", "q8_0"], budget=6)
        _, rows = plan(req, self.models, self.caps)
        self.assertIn(rows[0] | {"gpu_layers": 5}, rows)
        self.assertIn(rows[0] | {"kv_cache": "q8_0"}, rows)


class ScoringTests(unittest.TestCase):
    def test_constraints_use_max_memory_and_median_rates(self):
        samples = [sample(10, 80, 500), sample(20, 90, 410), sample(50, 100, 410)]
        limits = dict(min_prefill=90, min_decode=20, max_rss_mib=500)
        score = evaluate(samples, request(**limits))
        self.assertTrue(score["eligible"])
        self.assertEqual((score["score"], score["low"], score["high"]), (20, 10, 50))
        for limit in (dict(min_prefill=91), dict(min_decode=21), dict(max_rss_mib=499)):
            with self.subTest(limit=limit):
                rejected = evaluate(samples, request(**(limits | limit)))
                self.assertFalse(rejected["eligible"])
                self.assertTrue(rejected["reason"])
        samples[1]["peak_mib"] = None
        self.assertFalse(evaluate(samples, request(**limits))["eligible"])
        self.assertTrue(evaluate(samples, request())["eligible"])

    def test_objectives_use_paired_measurements(self):
        samples = [sample(128, 512), sample(64, 1024), sample(256, 256)]
        self.assertAlmostEqual(evaluate(samples, request(objective="balanced"))["score"], 1 / 2.5)
        self.assertAlmostEqual(
            evaluate(samples, request(objective="balanced", prompt=1024, generation=64))["score"],
            1 / 2.5,
        )
        self.assertEqual(evaluate(samples, request(objective="prefill"))["score"], 512)

    def test_only_validation_counts_and_close_ranges_are_reported(self):
        rows = [dict(id="reference", screen={"eligible": True, "score": 300}),
                dict(id="a", validation=evaluate([sample(12), sample(18)], request())),
                dict(id="b", validation=evaluate([sample(17), sample(23)], request())),
                dict(id="excluded", validation={"eligible": False, "score": 500})]
        decision = decide(rows)
        self.assertEqual(decision["ranking"], ["b", "a"])
        self.assertEqual(decision["overlaps"], ["a"])
        self.assertIsNone(decision["gain_pct"])
        self.assertIsNone(decide([rows[0], rows[-1]]))


class SearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "模型.gguf"
        self.path.write_bytes(b"GGUF")
        self.cancel = Event()
        self.publish = Mock()
        mock = patch("backend.optimizer.measure")
        self.measure = mock.start()
        self.addCleanup(mock.stop)

    def run_search(self, ids, **options):
        model = str(self.path)
        stat = self.path.stat()
        info = dict(file_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        req = request(models=[model], batches=[128 * (i + 1) for i in range(len(ids))], **options)
        self.rows = [
            dict(id=name, samples=[], config=dict(model=model, threads=1, gpu_layers=0,
                                                 batch=batch, kv_cache="f16"))
            for name, batch in zip(ids, req.batches)
        ]
        self.record = dict(candidates=self.rows, models={model: info}, done=0)
        search(self.record, req, self.folder, self.folder / "bench.exe", {}, self.cancel, self.publish)
        return self.record

    def test_validation_can_reverse_screen_ranking_and_restores_baseline(self):
        # A is the baseline. B wins screening, C wins validation, D is screened out.
        self.measure.side_effect = [sample(x) for x in (10, 100, 50, 20, 31, 40, 20, 20, 40, 29)]
        record = self.run_search("ABCD", repeats=2)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["finalists"], ["B", "C", "A"])
        self.assertEqual((record["total"], record["done"]), (10, 10))
        self.assertEqual(record["result"]["winner"], "C")
        self.assertEqual(record["result"]["ranking"], ["C", "B", "A"])
        self.assertAlmostEqual(record["result"]["gain_pct"], 100)
        self.assertEqual(self.rows[1]["validation"]["score"], 30)
        self.assertEqual([s["stage"] for s in self.rows[3]["samples"]], ["screen"])
        self.assertEqual([call.args[3].split("-")[0] for call in self.measure.call_args_list],
                         list("ABCDBCAACB"))

    def test_failed_validation_skips_remainder_and_invalidates_gain(self):
        failed = dict(status="failed", error="load error")
        self.measure.side_effect = [sample(50), sample(30), failed, sample(20), sample(23), sample(20)]
        record = self.run_search("AB")
        self.assertEqual((record["done"], record["total"]), (6, 6))
        self.assertEqual(record["result"]["ranking"], ["B"])
        self.assertIsNone(record["result"]["gain_pct"])
        self.assertFalse(self.rows[0]["validation"]["eligible"])
        self.assertEqual(self.rows[0]["validation"]["reason"], "load error")

    def test_no_match_in_screen_or_validation(self):
        self.measure.side_effect = [dict(status="failed", error="failure"), sample(1)]
        self.assertEqual(self.run_search("AB", min_decode=10)["status"], "no_match")
        self.assertEqual(self.measure.call_count, 2)
        self.measure.side_effect = [sample(30), sample(9), sample(7)]
        record = self.run_search("A", min_decode=10, repeats=2)
        self.assertEqual(record["status"], "no_match")
        self.assertIsNone(record["result"])

    def test_pre_cancel_and_interrupted_measurement(self):
        self.cancel.set()
        with self.assertRaises(CancelledError):
            self.run_search("AB")
        self.measure.assert_not_called()
        self.cancel.clear()
        self.measure.side_effect = [sample(5), dict(status="cancelled")]
        with self.assertRaises(CancelledError):
            self.run_search("AB")
        self.assertEqual(self.rows[1]["samples"][0]["status"], "cancelled")
        self.assertNotIn("result", self.record)

    def test_replaced_model_stops_further_samples(self):
        def replace_model(*args):
            self.path.write_bytes(b"GGUF replaced")
            return sample(30)

        self.measure.side_effect = replace_model
        with self.assertRaises(ValueError):
            self.run_search("A")
        self.assertEqual(self.measure.call_count, 1)

    def test_custom_workload_forwarded_to_measure(self):
        self.measure.side_effect = [sample(30), sample(32), sample(31)]
        record = self.run_search("A", repeats=2, prompt=1024, generation=64, depth=512, ubatch=64)
        self.assertEqual(record["status"], "completed")
        for call in self.measure.call_args_list:
            cfg = call.args[2]
            self.assertEqual((cfg["prompt"], cfg["generation"], cfg["depth"], cfg["ubatch"]), (1024, 64, 512, 64))
        self.assertNotIn("prompt", self.rows[0]["config"])
