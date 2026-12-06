import unittest
from visual_quality import METRICS,assess
class VisualTests(unittest.TestCase):
    def test_reject_tradeoff(self):
        base=dict.fromkeys(METRICS,.6)
        self.assertFalse(assess(base,dict(base,anatomy=.8,color=.4))["accepted"])
        self.assertTrue(assess(base,dict(base,anatomy=.8))["accepted"])
    def test_missing_metrics(self):
        with self.assertRaises(ValueError):
            assess({}, {})
