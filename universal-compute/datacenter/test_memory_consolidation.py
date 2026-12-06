import unittest
from memory_consolidation import prepare

class MemoryTests(unittest.TestCase):
    def test_scope_and_dedup(self):
        row=dict(source="verified_correction",scope="shared",contains_personal_data=False,training_authorized=True,text="Example fact")
        rows=[row,dict(row,text=" example FACT "),dict(row,source="ai_memory"),dict(row,contains_personal_data=True),dict(row,training_authorized=False)]
        accepted,rejected=prepare(rows,lambda row,digest: True)
        self.assertEqual(len(accepted),1)
        self.assertEqual(sum(rejected.values()),4)
        self.assertEqual(prepare([row],lambda row,digest: False)[0],[])
