"""Gradient checks for engine.Value and nn.MLP.

Every analytic gradient from backward() is compared against a numerical
estimate from central finite differences:  (f(x + h) - f(x - h)) / 2h.

Run:  python3 -m unittest -v
"""
import random
import unittest

from engine import Value
from nn import MLP

H = 1e-6
TOL = 1e-5


def numerical_grad(f, xs, i):
    """d f / d xs[i] for a function f of plain floats."""
    plus = list(xs)
    minus = list(xs)
    plus[i] += H
    minus[i] -= H
    return (f(*plus) - f(*minus)) / (2 * H)


class TestValueGradients(unittest.TestCase):

    def check(self, f, *inputs):
        """Build f with Value objects, backprop, and compare with finite differences."""
        vals = [Value(x) for x in inputs]
        out = f(*vals)
        out.backward()

        def f_float(*xs):
            return f(*[Value(x) for x in xs]).data

        for i, v in enumerate(vals):
            expected = numerical_grad(f_float, inputs, i)
            self.assertAlmostEqual(v.grad, expected, delta=TOL,
                                   msg=f"input {i}: got {v.grad}, expected {expected}")

    def test_add(self):
        self.check(lambda a, b: a + b, 2.0, -3.0)

    def test_mul(self):
        self.check(lambda a, b: a * b, 2.0, -3.0)

    def test_sub(self):
        self.check(lambda a, b: a - b, 2.0, -3.0)

    def test_div(self):
        self.check(lambda a, b: a / b, 2.0, -3.0)

    def test_pow(self):
        self.check(lambda a: a ** 3, 1.5)
        self.check(lambda a: a ** -1, 1.5)

    def test_tanh(self):
        self.check(lambda a: a.tanh(), 0.7)

    def test_with_plain_numbers(self):
        # radd, rmul, rsub, rtruediv
        self.check(lambda a: 2 + a, 1.5)
        self.check(lambda a: 2 * a, 1.5)
        self.check(lambda a: 2 - a, 1.5)
        self.check(lambda a: 2 / a, 1.5)

    def test_reused_node(self):
        # a is used several times: gradients must accumulate (+=), not overwrite
        self.check(lambda a: a * a + a, 3.0)
        self.check(lambda a, b: (a * b + a).tanh() * a, 0.5, -0.4)

    def test_tanh_large_input(self):
        out = Value(400.0).tanh()
        self.assertEqual(out.data, 1.0)
        out = Value(-400.0).tanh()
        self.assertEqual(out.data, -1.0)

    def test_simple_value(self):
        a = Value(3.0)
        b = a * a + a  # db/da = 2a + 1 = 7
        b.backward()
        self.assertEqual(b.data, 12.0)
        self.assertEqual(a.grad, 7.0)


class TestMLPGradients(unittest.TestCase):

    def test_mlp_loss_gradients(self):
        random.seed(0)
        model = MLP(3, [4, 4, 1])
        xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5]]
        ys = [1.0, -1.0]

        def loss_fn():
            return sum((model(x) - y) ** 2 for x, y in zip(xs, ys))

        loss = loss_fn()
        loss.backward()

        for p in model.parameters():
            original = p.data
            p.data = original + H
            plus = loss_fn().data
            p.data = original - H
            minus = loss_fn().data
            p.data = original
            expected = (plus - minus) / (2 * H)
            self.assertAlmostEqual(p.grad, expected, delta=TOL)

    def test_parameter_count(self):
        model = MLP(3, [4, 4, 1])
        # (3*4 + 4) + (4*4 + 4) + (4*1 + 1) = 16 + 20 + 5
        self.assertEqual(len(model.parameters()), 41)


if __name__ == "__main__":
    unittest.main()
