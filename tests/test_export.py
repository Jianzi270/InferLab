import unittest
from html.parser import HTMLParser

from backend.export import render_html


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.names.append(tag)
        self.links.extend(value for key, value in attrs if key in ("href", "src"))


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.detail = dict(
            status="completed", started="2026-12-14T08:01:00+08:00",
            model=r"C:\Users\private_user\models\Qwen & 本地.gguf",
            model_bytes=12000, threads=[4], repeats=1, peak_mib=100.75,
            environment=dict(cpu="Test CPU", os="Windows", physical_cores=8, logical_threads=16,
                             memory_bytes=16 * 2**30, rss_interval_ms=100),
            backend=dict(build_number=1234, build_commit="abc123"),
            summary=[], samples=[], runs=[{"argv": [r"C:\Users\private_user\bench.exe"]}],
        )
        for phase, speed in (("prefill", 120.9123), ("decode", 34.5678)):
            self.detail["summary"].append(dict(
                threads=4, phase=phase, complete=True, count=1,
                median_tokens_per_s=speed, min_tokens_per_s=speed, max_tokens_per_s=speed,
                speedup_vs_1=None,
            ))
            self.detail["samples"].append(dict(
                threads=4, sample=1, phase=phase, tokens_per_s=speed, process_peak_mib=100.75,
            ))

    def test_charts_raw_samples_and_reproduction(self):
        report = render_html(self.detail)
        for expected in ("120.91–120.91", "34.57–34.57", "120.9123", "34.5678", "100.75",
                         "Test CPU", "16.00 GiB", "100 毫秒", "1234 / abc123",
                         "--threads 4 --repeats 1", "Qwen &amp; 本地.gguf", "@media print"):
            self.assertIn(expected, report)
        self.assertEqual(report.count('class="bar"'), 2)
        self.assertEqual(report.count("<tbody>"), 1)
        self.assertNotIn("private_user", report)

    def test_posix_os_renders_bash_reproduction_command(self):
        self.detail["environment"]["os"] = "Linux-6.8.0-87-generic-x86_64"
        linux_report = render_html(self.detail)
        self.assertIn('python3 -m backend.e001 --bench "$bench" --model "$model" --threads 4 --repeats 1', linux_report)
        self.assertNotIn("PowerShell", linux_report)

        self.detail["environment"]["os"] = "Windows-11-10.0.26100"
        win_report = render_html(self.detail)
        self.assertIn("PowerShell", win_report)
        self.assertIn("python -m backend.e001 --bench $bench --model $model --threads 4 --repeats 1", win_report)

    def test_no_local_paths_or_active_content(self):
        self.detail.update(model="/home/private_user/test/<img onerror=x>.gguf",
                           error="Unredacted error with private_user", id="private_user")
        self.detail["environment"].update(cpu="<script>x", os="/home/private_user",
                                          power_plan="custom plan (private_user)")
        report = render_html(self.detail)
        tags = Tags()
        tags.feed(report)
        self.assertIn("&lt;img onerror=x&gt;.gguf", report)
        self.assertIn("&lt;script&gt;x", report)
        self.assertNotIn("private_user", report)
        self.assertFalse(tags.links)
        self.assertFalse({"script", "img", "iframe"} & set(tags.names))

    def test_cancelled_partial_and_empty_reports(self):
        self.detail.update(status="cancelled", repeats=2, environment={}, backend={})
        self.detail["summary"][0].update(complete=False, speedup_vs_1=9.75)
        report = render_html(self.detail)
        self.assertIn("已取消", report)
        self.assertIn("未测完", report)
        self.assertNotIn("9.75×", report)
        self.detail.update(status="failed", peak_mib=None, samples=[], summary=[])
        report = render_html(self.detail)
        self.assertIn("失败", report)
        self.assertIn("无有效样本", report)
        self.assertNotIn("None", report)
