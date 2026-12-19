import json
import tempfile
import unittest
from pathlib import Path

from quant_research.scripts.check_history_cache import inspect


class CachePreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.state = self.root / "state" / "full_v3"
        self.cache = self.root / "full_cache" / "daily"
        self.state.mkdir(parents=True)
        self.cache.mkdir(parents=True)
        (self.state / "progress.json").write_text(json.dumps({"completed": True, "universe_size": 2}))
        (self.state / "repair_quality_gate.json").write_text(json.dumps({"model_data_gate": "PASS", "universe_size": 2}))
        (self.state / "history_manifest.csv").write_text("code,result\nsh.600000,ok\nsz.000001,ok\n")

    def containers(self):
        # Signature fixture only; not an actual parquet data-quality test.
        for name in ("sh_600000", "sz_000001"):
            (self.cache / (name + ".parquet")).write_bytes(b"PAR1fakePAR1")

    def test_missing_cache_blocks(self):
        result = inspect(self.root)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["missing_count"], 2)

    def test_complete_container_coverage_does_not_claim_freshness(self):
        self.containers()
        result = inspect(self.root)
        self.assertEqual(result["status"], "PASS_CONTAINER_COVERAGE_ONLY")
        self.assertFalse(result["market_freshness_verified"])

    def test_truncated_cache_blocks(self):
        self.containers()
        (self.cache / "sz_000001.parquet").write_bytes(b"PAR1bad")
        self.assertEqual(inspect(self.root)["invalid_count"], 1)

    def test_manifest_failure_blocks(self):
        self.containers()
        (self.state / "history_manifest.csv").write_text("code,result\nsh.600000,ok\nsh.600000,ok\n")
        with self.assertRaises(RuntimeError):
            inspect(self.root)


if __name__ == "__main__":
    unittest.main()
