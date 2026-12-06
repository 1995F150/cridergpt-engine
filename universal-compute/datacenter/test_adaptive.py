import unittest
from adaptive import Budget, plan, accept
class AdaptiveTests(unittest.TestCase):
    def test_plan(self):
        b=Budget(2,100)
        s={"reasoning":.3,"coding":.6,"knowledge":.7,"language":.8,"vision":.9,"agents":.8}
        self.assertEqual(plan("intelligence",s,b,0,0,{"sft","lora"})["domain"],"reasoning")
        self.assertIsNone(plan("intelligence",s,b,2,0,{"sft"}))
        self.assertIsNone(plan("intelligence",s,b,0,0,set()))
    def test_accept(self):
        b=Budget(2,100)
        self.assertTrue(accept("reasoning",{"reasoning":.3,"coding":.6},{"reasoning":.4,"coding":.6},b))
        self.assertFalse(accept("reasoning",{"reasoning":.3,"coding":.6},{"reasoning":.4,"coding":.4},b))
