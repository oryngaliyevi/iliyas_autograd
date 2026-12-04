# iliyas_micrograd

A tiny scalar-valued autograd engine with backpropagation, plus a small neural network library on top of it — written from scratch in pure Python, with no dependencies.

Every number is wrapped in a `Value` object that remembers which operation produced it and from which inputs. Calling `.backward()` on the final result walks this computation graph in reverse topological order and applies the chain rule, filling in `.grad` for every node.

> Built while following Andrej Karpathy's lecture [*The spelled-out intro to neural networks and backpropagation: building micrograd*](https://www.youtube.com/watch?v=VMj-3S1tku0). The original project is [karpathy/micrograd](https://github.com/karpathy/micrograd).

## Project structure

| File | What's inside |
|---|---|
| [`engine.py`](engine.py) | `Value` — the autograd engine: operations, their local derivatives, and `backward()` |
| [`nn.py`](nn.py) | `Neuron`, `Layer`, `MLP` built on top of `Value` |
| [`train.py`](train.py) | `train()` — a simple gradient descent loop with squared-error loss |
| [`example.py`](example.py) | Trains a small MLP on a toy dataset |
| [`test_engine.py`](test_engine.py) | Gradient checks against numerical (finite-difference) derivatives |

## Supported operations

`Value` supports:

- `+`, `-`, `*`, `/` — between two `Value`s or a `Value` and a plain number (on either side)
- `**` with an `int` or `float` exponent
- unary `-`
- `.tanh()` activation
- `.backward()` — computes gradients for the whole graph

## Requirements

Python 3 only — nothing to install. Run all commands from the repository root (imports are flat, e.g. `from engine import Value`).

## Usage

### Autograd

```python
from engine import Value

a = Value(2.0)
b = Value(-3.0)
c = a * b + b**2
d = c.tanh()
d.backward()

print(d)               # Value(data = 0.9950547536867305)
print(a.grad, b.grad)  # -0.029598111496320634 -0.039464148661760845
```

### Training a neural network

```python
from nn import MLP
from train import train

xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]  # desired targets

model = MLP(3, [4, 4, 1])  # 3 inputs, two hidden layers of 4 neurons, 1 output
print(train(20, model, xs, ys, 0.05))  # epochs, model, inputs, targets, learning rate
```

Or just run:

```bash
python3 example.py
```

It prints the loss after every epoch, then the final predictions. Weights are initialized randomly, so the numbers differ between runs (and an unlucky initialization may need more epochs). One real run:

```
0 6.372226451083078
1 4.108921531007632
...
18 0.10044054885717359
19 0.09249525329256801
loss: 0.09249525329256801,
ys = [Value(data = 0.8686040829513638), Value(data = -0.8845571842035677), Value(data = -0.8120669389842262), Value(data = 0.8369525003756624)]
```

The predictions move towards the targets `[1, -1, -1, 1]`.

## How it works

1. **Forward pass.** Each operation (`__add__`, `__mul__`, `tanh`, ...) creates a new `Value`, stores its inputs in `_children`, and defines a `_backward` closure with the local derivative of that operation.
2. **Topological sort.** `backward()` builds a topological order of the graph, so every node comes after all nodes it depends on.
3. **Chain rule.** Starting from the output with `grad = 1.0`, the nodes are visited in reverse order and each `_backward` pushes its gradient to its inputs. Gradients are accumulated with `+=`, so a value used several times in the graph gets the sum of all contributions.
4. **Gradient descent.** In `train()`, gradients are reset to zero, `loss.backward()` is called, and each parameter is updated with `p.data -= learning_rate * p.grad`.

## Tests

Every gradient is checked against a numerical estimate `(f(x + h) - f(x - h)) / 2h`, for each operation, for nodes reused several times, and for every parameter of a full MLP:

```bash
python3 -m unittest -v
```

## License

[MIT](LICENSE)
