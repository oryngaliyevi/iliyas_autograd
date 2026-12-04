import random
from engine import Value #tanh inside 
class Neuron: 

    def __init__(self, nInputsNumber):
        self.w = [Value(random.uniform(-1,1)) for i in range (nInputsNumber)]
        self.b = Value(random.uniform(-1,1))

    def parameters(self):
        return self.w + [self.b]

    def __call__(self, x):

        activation = sum((wi * xi for wi, xi in zip(self.w, x)), self.b )
        output = activation.tanh()
        return output 

class Layer:
    def __init__(self, nInputsNumber, nOutputsNumber):
        self.neurons = [Neuron(nInputsNumber) for n in range(nOutputsNumber)]


    def __call__(self,x):
        output = []
        for neuron in self.neurons:
            output.append(neuron(x))

        return output[0] if len(output) == 1 else output

    def parameters(self):
        parameters = []
        for neurons in self.neurons:
            parameters.extend(neurons.parameters())
        return parameters

class MLP: 
    def __init__(self, nInputsNumber, nOutputsNumber):
        size = [nInputsNumber] + nOutputsNumber
        self.layers = [Layer(size[i], size[i+1]) for i in range(len(nOutputsNumber))] # [Layer(2,3), Layer(3,4)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x 

    def parameters (self):
        parameters = []
        for layer in self.layers:
            parameters.extend(layer.parameters())
        return parameters

        








