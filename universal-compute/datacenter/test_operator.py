import tempfile
import unittest
from pathlib import Path
from operator_cli import submit,status,cancel_queued
class OperatorTests(unittest.TestCase):
    def test_shared_queue(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/"jobs.db"
            job=submit(db,{"kind":"train","backend":"cuda","manifest_sha256":"a"*64})
            self.assertEqual(status(db,job["id"])[0]["state"],"queued")
            cancel_queued(db,job["id"])
            self.assertEqual(status(db,job["id"])[0]["state"],"cancelled")
            with self.assertRaises(ValueError):
                cancel_queued(db,job["id"])
