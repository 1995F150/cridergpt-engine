import unittest
from dataclasses import replace
from policy import ResourceState, may_dispatch, release_allowed

class PolicyTests(unittest.TestCase):
    def test_dispatch(self):
        s=ResourceState(False,True,True,200,100,True,True)
        self.assertTrue(may_dispatch(s))
        for k,v in {"maintenance":True,"authorized":False,"telemetry_fresh":False,
                    "disk_free_bytes":100,"temperature_ok":False,"memory_ok":False}.items():
            self.assertFalse(may_dispatch(replace(s,**{k:v})))
    def test_release(self):
        gates=dict(evaluated=True,compatible=True,public_smoke=True,rollback_ready=True)
        self.assertFalse(release_allowed("3.0.0","3.1.0",**gates))
        self.assertTrue(release_allowed("3.0.0","3.1.0",automation_enabled=True,**gates))
        self.assertFalse(release_allowed("3.0.0","4.0.0",automation_enabled=True,**gates))
        self.assertTrue(release_allowed("3.0.0","4.0.0",operator_approved=True,**gates))
        self.assertFalse(release_allowed("3.0.0","3.1.0",operator_approved=True,**dict(gates,public_smoke=False)))
