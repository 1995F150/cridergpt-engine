from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from continuity.agent import advance, heartbeat, initial, run, run_signed
from continuity.controller import Controller
from continuity.protocol import identity_key, packet, sign


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.now=100
        self.controller=Controller(self.root/"state", clock=lambda:self.now, heartbeat_age=10)
        for device,priority in (("primary",10),("standby",5),("outsider",0)):
            identity_key(self.root/device)
            if priority:
                self.controller.enroll(device,self.public(device),priority)
        self.controller.register_job("fixture")

    def public(self,device):
        return (self.root/device/"device.pub.pem").read_bytes()

    def key(self,device):
        return self.root/device/"device.pem"

    def report(self,device,seq):
        self.controller.accept(heartbeat(self.key(device),device,seq))

    def execute(self,device,seq,lease,steps,bundle=None,key=None):
        return run(self.key(device),device,seq,lease,steps,bundle,key,clock=lambda:self.now)

    def test_fenced_migration_matches_uninterrupted_cpu_training(self):
        self.report("primary",1)
        self.report("standby",1)
        first=self.controller.assign("fixture")
        self.assertEqual(first["device"],"primary")
        checkpoint=self.execute("primary",2,first,4)
        self.controller.accept(checkpoint)
        with self.assertRaisesRegex(ValueError,"active fenced lease"):
            self.controller.assign("fixture")
        pending=self.execute("primary",3,first,1,self.controller.restore_bundle("fixture"),self.public("primary")) if False else             self.execute("primary",3,first,5)
        self.now+=16
        self.report("standby",2)
        lease=self.controller.assign("fixture")
        self.assertEqual((lease["device"],lease["epoch"],lease["restore_step"]),("standby",2,4))
        with self.assertRaisesRegex(ValueError,"stale or foreign lease"):
            self.controller.accept(pending)
        bundle=self.controller.restore_bundle("fixture")
        resumed=self.execute("standby",3,lease,3,bundle,self.public("primary"))
        self.controller.accept(resumed)
        self.assertEqual(resumed["payload"]["body"]["state"],advance(initial("fixture"),7))

    def test_replay_unsigned_unknown_revoked_and_corrupt(self):
        with self.assertRaisesRegex(ValueError,"unauthorized"):
            self.report("outsider",1)
        hb=heartbeat(self.key("primary"),"primary",1)
        self.controller.accept(hb)
        with self.assertRaisesRegex(ValueError,"replayed"):
            self.controller.accept(hb)
        lease=self.controller.assign("fixture")
        checkpoint=self.execute("primary",2,lease,4)
        corrupt=deepcopy(checkpoint)
        corrupt["payload"]["body"]["state"]["weights"][0]+=1
        with self.assertRaisesRegex(ValueError,"Signature"):
            self.controller.accept(corrupt)
        corrupt=sign(self.key("primary"),packet("primary",2,"checkpoint",corrupt["payload"]["body"]))
        with self.assertRaisesRegex(ValueError,"checksum"):
            self.controller.accept(corrupt)
        self.controller.accept(checkpoint)
        self.controller.revoke("primary")
        with self.assertRaisesRegex(ValueError,"revoked"):
            self.report("primary",3)
        self.assertEqual(self.controller.restore_bundle("fixture")["envelope"],checkpoint)


    def test_signed_assignment_rejects_tampering_and_recovers_from_failed_signing(self):
        self.report("primary", 1)
        with self.assertRaisesRegex(ValueError, "Signature"):
            self.controller.assign("fixture", signing_key=self.root / "missing", steps=4)
        envelope = self.controller.assign("fixture", signing_key=self.key("outsider"), steps=4)
        wrong = deepcopy(envelope)
        wrong["payload"]["steps"] = 5
        for assignment, trust in ((wrong, self.public("outsider")), (envelope, self.public("standby"))):
            with self.assertRaisesRegex(ValueError, "Signature"):
                run_signed(self.key("primary"), "primary", 2, assignment, trust, clock=lambda: self.now)
        checkpoint = run_signed(self.key("primary"), "primary", 2, envelope,
                                self.public("outsider"), clock=lambda: self.now)
        self.controller.accept(checkpoint)
        self.assertEqual(checkpoint["payload"]["body"]["state"], advance(initial("fixture"), 4))
        self.now += 16
        with self.assertRaisesRegex(ValueError, "active lease"):
            run_signed(self.key("primary"), "primary", 3, envelope,
                       self.public("outsider"), clock=lambda: self.now)
