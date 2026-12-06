import tempfile
import unittest
from pathlib import Path
import control

class LedgerTest(unittest.TestCase):
    def test_schedule_and_revocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"jobs.db"
            control.schedule(p,"daily",{"kind":"train","backend":"cpu","manifest_sha256":"a"*64},60,100)
            self.assertEqual(control.tick(p,100),0)
            control.enable(p,"daily",True)
            self.assertEqual(control.tick(p,100),1)
            self.assertEqual(control.tick(p,100),0)
            control.register(p,"pc",["cpu"])
            with self.assertRaises(PermissionError):
                control.claim(p,"pc",100)
            control.authorize(p,"pc",True)
            j=control.claim(p,"pc",100)
            self.assertIsNone(control.claim(p,"pc",100))
            control.heartbeat(p,"pc",j["id"],j["lease"],101)
            control.authorize(p,"pc",False)
            with self.assertRaises(PermissionError):
                control.finish(p,"pc",j["id"],j["lease"],True,{},102)
            self.assertEqual(control.tick(p,160),0)

    def test_report_and_next_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"jobs.db"
            control.schedule(p,"download",{"kind":"download","backend":"cpu","manifest_sha256":"b"*64},60,100)
            control.enable(p,"download",True)
            control.register(p,"server",["cpu"])
            control.authorize(p,"server",True)
            control.tick(p,100)
            j=control.claim(p,"server",100)
            control.finish(p,"server",j["id"],j["lease"],True,{"sha256":"c"*64},101)
            self.assertEqual(control.tick(p,160),1)

if __name__=="__main__":
    unittest.main()
