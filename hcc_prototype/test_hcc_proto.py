"""Synthetic-oracle unit tests for the HCC prototype (no human data).
Run: /usr/bin/python3 -m unittest -v test_hcc_proto
"""
import json, math, os, tempfile, unittest
import numpy as np
import hcc_proto as H


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = H.make_tasks()
        cls.template = H.make_template()


class TestTasks(Base):
    def test_count_and_size(self):
        self.assertEqual(len(self.tasks), 12)
        for t in self.tasks:
            self.assertTrue(10 <= len(t["features"]) <= 15)

    def test_truth_margin(self):
        # annotator-driven and other features are separated around PSI_MIN
        for t in self.tasks:
            ps = sorted(abs(f["psi"]) for f in t["features"])
            self.assertTrue(all(p >= 0.15 or p <= 0.05 for p in ps))
            self.assertTrue(2 <= len(t["truth_flags"]) <= 4)


class TestMatchedDisplays(Base):
    def test_only_decomposition_differs(self):
        for t in self.tasks:
            d = H.make_displays(t)
            s, c = d["signed"], d["decomposed"]
            for k in ("order", "policy_text", "policy_marked", "response_controls", "strata", "task"):
                self.assertEqual(s[k], c[k], k)
            self.assertEqual([r["name"] for r in s["rows"]], [r["name"] for r in c["rows"]])
            for rs, rc in zip(s["rows"], c["rows"]):
                self.assertAlmostEqual(rs["phi"], rc["theta"] + rc["psi"], places=3)
            self.assertNotIn("psi", s["rows"][0])
            self.assertIn("psi", c["rows"][0])


class TestTemplate(Base):
    def test_balance(self):
        seqs = self.template["sequences"]
        self.assertEqual(len(seqs), 4)
        cnt = {}
        for sq in seqs:
            tr = sq["trials"]
            self.assertEqual(len(tr), 12)
            self.assertEqual(sorted(x["task"] for x in tr), list(range(12)))
            self.assertEqual(sum(x["display"] == "decomposed" for x in tr), 6)
            for x in tr:
                cnt[(x["task"], x["display"])] = cnt.get((x["task"], x["display"]), 0) + 1
        for t in range(12):
            self.assertEqual(cnt[(t, "signed")], 2)
            self.assertEqual(cnt[(t, "decomposed")], 2)


def oracle(task):
    return {"flags": list(task["truth_flags"]), "confidence": 100,
            "allocation": H.optimal_alloc(task["strata"])}


class TestScoringControls(Base):
    def test_positive_control_oracle(self):
        for t in self.tasks:
            s = H.score_trial(t, oracle(t))
            self.assertEqual(s["f1"], 1.0)
            self.assertAlmostEqual(s["regret"], 0.0, places=12)
            self.assertEqual(s["brier"], 0.0)

    def test_negative_control_inverted(self):
        for t in self.tasks:
            inv = [f["name"] for f in t["features"] if f["name"] not in t["truth_flags"]]
            s = H.score_trial(t, {"flags": inv, "confidence": 100,
                                  "allocation": [H.BUDGET, 0, 0, 0]})
            self.assertEqual(s["f1"], 0.0)
            self.assertEqual(s["brier"], 1.0)
            self.assertGreater(s["regret"], 0.0)

    def test_empty_response_rule(self):
        t = self.tasks[0]
        s = H.score_trial(t, {"flags": [], "confidence": 50, "allocation": [50] * 4})
        self.assertEqual(s["f1"], 0.0)
        self.assertIsNone(s["brier"])

    def test_invalid_allocation(self):
        t = self.tasks[0]
        self.assertTrue(math.isnan(H.alloc_regret([10, 10, 10, 10], t["strata"])))
        self.assertTrue(math.isnan(H.alloc_regret([-1, 1, 100, 100], t["strata"])))
        self.assertTrue(math.isnan(H.alloc_regret([100, 100], t["strata"])))            # wrong length
        self.assertTrue(math.isnan(H.alloc_regret([100, 100, 0, 0, 0], t["strata"])))   # wrong length
        self.assertTrue(math.isnan(H.alloc_regret([50.5, 49.5, 50, 50], t["strata"])))  # non-integer
        self.assertTrue(math.isnan(H.alloc_regret([True, 99, 50, 50], t["strata"])))    # bool is not a count
        self.assertFalse(math.isnan(H.alloc_regret([50, 50, 50, 50], t["strata"])))

    def test_confidence_scale(self):
        self.assertEqual(H.confidence_to_prob(0), 0.0)
        self.assertEqual(H.confidence_to_prob(100), 1.0)
        self.assertEqual(H.confidence_to_prob(75), 0.75)
        for bad in (-1, 100.5, float("nan"), "80", None, True):
            with self.assertRaises(ValueError):
                H.confidence_to_prob(bad)
        t = self.tasks[0]
        s = H.score_trial(t, {"flags": list(t["truth_flags"]), "confidence": 80,
                              "allocation": [50] * 4})
        self.assertAlmostEqual(s["brier"], 0.04, places=12)

    def test_partial_and_random_between(self):
        rng = np.random.default_rng(1)
        f1s = []
        for t in self.tasks:
            names = [f["name"] for f in t["features"]]
            for _ in range(50):
                k = int(rng.integers(1, len(names) + 1))
                f1s.append(H.flag_f1(rng.choice(names, k, replace=False).tolist(), t["truth_flags"]))
        m = float(np.mean(f1s))
        self.assertTrue(0.05 < m < 0.6, m)
        t = self.tasks[0]
        half = t["truth_flags"][:1]
        self.assertTrue(0 < H.flag_f1(half, t["truth_flags"]) < 1)

    def test_optimal_beats_all_neighbours(self):
        # local optimality of the greedy allocation (convex loss => global)
        for t in self.tasks:
            x = H.optimal_alloc(t["strata"]); L = H.alloc_loss(x, t["strata"])
            for i in range(4):
                for j in range(4):
                    if i != j and x[i] > 0:
                        y = list(x); y[i] -= 1; y[j] += 1
                        self.assertGreaterEqual(H.alloc_loss(y, t["strata"]) + 1e-15, L)

    def test_policy_heuristic_is_not_oracle(self):
        # flagging guideline-marked features (the signed-display heuristic) is imperfect
        f1 = [H.flag_f1([f["name"] for f in t["features"] if f["policy"]], t["truth_flags"])
              for t in self.tasks]
        self.assertLess(float(np.mean(f1)), 0.95)


class TestDeterminism(unittest.TestCase):
    def test_rebuild_identical(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self.assertEqual(H.build(a), H.build(b))


if __name__ == "__main__":
    unittest.main()
