"""Small bounded CPU reference implementation, not a GPU backend."""
import math
import random
import time

def matmul(a,b):
    if not a or not b or not b[0] or any(len(row)!=len(b) for row in a) or any(len(row)!=len(b[0]) for row in b):
        raise ValueError("Invalid matrix dimensions")
    if len(a)*len(b)*len(b[0])>10000000:
        raise ValueError("Reference workload too large")
    return [[math.fsum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]

def linear_step(x,y,w,lr):
    if not x or len(x)!=len(y) or not w or any(len(row)!=len(w) for row in x) or not math.isfinite(lr) or lr<=0:
        raise ValueError("Invalid training inputs")
    pred=[math.fsum(a*b for a,b in zip(row,w)) for row in x]
    errors=[p-t for p,t in zip(pred,y)]
    loss=math.fsum(e*e for e in errors)/len(x)
    grad=[2*math.fsum(e*row[j] for e,row in zip(errors,x))/len(x) for j in range(len(w))]
    updated=[v-lr*g for v,g in zip(w,grad)]
    if not all(map(math.isfinite,[loss,*grad,*updated])):
        raise ValueError("Nonfinite training result")
    return updated,loss,grad

def benchmark(size=32):
    if type(size) is not int or not 1<=size<=128:
        raise ValueError("Invalid benchmark size")
    rng=random.Random(42)
    a=[[rng.random() for _ in range(size)] for _ in range(size)]
    b=[[rng.random() for _ in range(size)] for _ in range(size)]
    start=time.perf_counter()
    out=matmul(a,b)
    elapsed=time.perf_counter()-start
    return {"backend":"cpu_reference","size":size,"seconds":elapsed,"checksum":math.fsum(map(math.fsum,out))}
