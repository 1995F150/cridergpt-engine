from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.reference import finite_difference, fixtures, loss, reference
from workers import queue


class ComputeTests(unittest.TestCase):
    def test_gradient_matches_finite_difference_and_reduces_loss(self):
        output=reference()
        _,_,params,inputs=fixtures()
        for actual,expected in zip(output["gradient"],finite_difference(),strict=True):
            self.assertAlmostEqual(actual,expected,places=9)
        self.assertLess(loss(output["sgd"],inputs),loss(params,inputs))
        self.assertNotEqual(output["sgd"],params)

    def test_queue_restores_interrupted_job(self):
        with TemporaryDirectory() as tmp:
            state=Path(tmp)
            first=queue.submit(state,"cpu",0)
            self.assertEqual(queue.claim(state)["id"],first)
            second=queue.submit(state,"vulkan",0)
            self.assertEqual(queue.claim(state)["id"],second)
            queue.complete(state,second,"passed",{"verified":True})
            self.assertEqual([row["state"] for row in queue.list_jobs(state)],["passed","interrupted"])
            self.assertTrue(queue.capabilities(state)["vulkan:0"]["report"]["verified"])
            with self.assertRaises(ValueError):
                queue.submit(state,"arbitrary-program",0)
