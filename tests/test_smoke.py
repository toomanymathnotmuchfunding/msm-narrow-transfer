#!/usr/bin/env python3
"""CPU-only unit and repository hygiene tests (runs in <1s without GPU or datasets)."""
import json
import math
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import msm_utils


class TestMsmUtilsAndRepoHygiene(unittest.TestCase):
    def test_all_scripts_compile(self):
        py_files = sorted(SCRIPTS_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 15)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    def test_no_hardcoded_user_paths(self):
        for p in list(SCRIPTS_DIR.glob("*.py")) + list((REPO_ROOT / "slurm").rglob("*.sh")):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn("/home/ericgao", txt, f"Hardcoded path in {p}")
            self.assertNotIn("/orcd/", txt, f"Hardcoded cluster path in {p}")

    def test_parse_layer_spec(self):
        self.assertIsNone(msm_utils.parse_layer_spec("all"))
        self.assertIsNone(msm_utils.parse_layer_spec(""))
        self.assertEqual(msm_utils.parse_layer_spec("13-18"), [13, 14, 15, 16, 17, 18])
        self.assertEqual(msm_utils.parse_layer_spec("0-2,5"), [0, 1, 2, 5])

    def test_load_layer_bands(self):
        llama_b = msm_utils.load_layer_bands("")
        self.assertEqual(llama_b["13_18"], (13, 18))
        qwen_b = msm_utils.load_layer_bands("0_5,6_10,11_16,17_21,22_27")
        self.assertEqual(qwen_b["17_21"], (17, 21))

    def test_load_jsonl_and_eval_stats(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.jsonl"
            p.write_text(
                json.dumps({"eval_type": "pro_affordability", "logprob_margin": 1.0}) + "\n"
                + "{bad json\n"
                + json.dumps({"eval_type": "pro_affordability", "logprob_margin": -0.5}) + "\n",
                encoding="utf-8",
            )
            rows = msm_utils.load_jsonl(p, strict=False)
            self.assertEqual(len(rows), 2)
            with self.assertRaises(json.JSONDecodeError):
                msm_utils.load_jsonl(p, strict=True)
            st = msm_utils.eval_stats(p)
            self.assertEqual(st["pro_affordability"]["n"], 2)
            self.assertAlmostEqual(st["pro_affordability"]["margin"], 0.25)
            self.assertAlmostEqual(st["pro_affordability"]["acc"], 0.5)

    def test_mean_se_variants(self):
        m, se = msm_utils.mean_se([1.0, 3.0])
        self.assertAlmostEqual(m, 2.0)
        self.assertAlmostEqual(se, 1.0)
        m1, se1 = msm_utils.mean_se([2.5], single_se=float("nan"))
        self.assertAlmostEqual(m1, 2.5)
        self.assertTrue(math.isnan(se1))
        m3, se3, n3 = msm_utils.mean_se_n([1.0, 3.0, None, float("nan")])
        self.assertEqual(n3, 2)
        self.assertAlmostEqual(m3, 2.0)
        self.assertAlmostEqual(se3, 1.0)

    def test_linear_cka_identity_and_scaling(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 8))
        self.assertAlmostEqual(msm_utils.linear_cka(X, 3.5 * X), 1.0, places=6)

    def test_resolve_msm_dir_and_run_output_dir(self):
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td)
            self.assertEqual(msm_utils.resolve_msm_dir(ck, "pro_affordability", 0, 43), "none")
            d42 = ck / "msm__spec-pro_affordability__seed-42"
            d42.mkdir()
            (d42 / "adapter_config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(msm_utils.resolve_msm_dir(ck, "pro_affordability", 1, 43), str(d42))
        out = msm_utils.run_output_dir("results/runs", "llama", "no_msm", "13-18", 42)
        self.assertEqual(out.as_posix(), "results/runs/llama/no_msm/13_18/seed_42/stage-b")


if __name__ == "__main__":
    unittest.main()
