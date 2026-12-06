"""Deterministic FP32-sized fixtures and scalar reference math."""


def fixtures():
    return (
        [(i % 17 - 8) / 16 for i in range(256)],
        [(i % 13 - 6) / 8 for i in range(256)],
        [0.25, -0.125, 0.375, 0.25, 0.5, 0.375, 0.5, -0.25, 0.125],
        [((i - 3) / 8, (i % 3 - 1) / 4) for i in range(8)],
    )


def loss(params, inputs):
    return sum((predict(params, x)[0] - (0.625 + x[0] * 0.5)) ** 2 for x in inputs) / (2 * len(inputs))


def predict(p, x):
    a, b = x
    z = (p[0]*a + p[1]*b + p[4], p[2]*a + p[3]*b + p[5])
    h = tuple(max(0, value) for value in z)
    return p[6]*h[0] + p[7]*h[1] + p[8], z, h


def reference():
    a, b, p, inputs = fixtures()
    target = [0.625 + x[0] * 0.5 for x in inputs]
    outputs, gradients = [], []
    for x, y in zip(inputs, target):
        prediction, z, h = predict(p, x)
        error = prediction - y
        d0, d1 = (error * weight if value > 0 else 0 for weight, value in zip(p[6:8], z))
        gradients.append([d0*x[0], d0*x[1], d1*x[0], d1*x[1], d0, d1, error*h[0], error*h[1], error])
        outputs.append(prediction)
    gradient = [sum(values) / len(inputs) for values in zip(*gradients)]
    update = [value - 0.1 * delta for value, delta in zip(p, gradient)]
    matmul = [sum(a[row*16+k] * b[k*16+col] for k in range(16)) for row in range(16) for col in range(16)]
    return {
        "vector_add": [x+y for x,y in zip(a,b)],
        "vector_multiply": [x*y for x,y in zip(a,b)],
        "matmul": matmul,
        "forward": outputs,
        "sample_gradients": [number for row in gradients for number in row],
        "gradient": gradient,
        "sgd": update,
    }


def finite_difference():
    _, _, p, inputs = fixtures()
    epsilon = 1e-5
    differences = []
    for i in range(len(p)):
        left, right = p.copy(), p.copy()
        left[i] -= epsilon
        right[i] += epsilon
        differences.append((loss(right, inputs)-loss(left, inputs))/(2*epsilon))
    return differences
