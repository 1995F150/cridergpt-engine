import unittest
from reference_compute import matmul,linear_step,benchmark
class ComputeTests(unittest.TestCase):
    def test_matmul(self):
        self.assertEqual(matmul([[1,2]],[[3],[4]]),[[11]])
    def test_gradient(self):
        x=[[1.,2.],[2.,1.]]
        y=[3.,3.]
        w=[0.,0.]
        updated,loss,grad=linear_step(x,y,w,.05)
        self.assertEqual(grad,[-9.,-9.])
        self.assertLess(linear_step(x,y,updated,.05)[1],loss)
    def test_benchmark(self):
        self.assertGreater(benchmark(4)["checksum"],0)
