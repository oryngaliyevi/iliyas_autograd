import math



class Value:
    def __init__(self, data, _children = (), _operation ='', label = '' ):
        self.data = data 
        self._children = _children  #previous nodes
        self._operation = _operation
        self._backward = lambda : None
        self.label = label
        self.grad = 0.0

    def __repr__(self):
        return f"Value(data = {self.data})"

    def __add__(self, other):
        if isinstance(other, Value): #if already other value object leave it like that
            other = other
        else: # convert into other object
            other = Value(other)
        output = Value(self.data + other.data, (self, other), '+')  # plus their data, give them as previous nodes, + operation

        def _backward():
            self.grad += output.grad
            other.grad += output.grad
        output._backward = _backward
        return output

    def __mul__(self, other):
        if isinstance(other, Value): #if already other value object leave it like that
            other = other
        else: # convert into other object
            other = Value(other)

        output = Value(self.data * other.data, (self, other), '*')

        def _backward(): 
            self.grad += other.data *  output.grad
            other.grad += self.data * output.grad
        output._backward = _backward
        return output

    
    def __pow__(self, other):
        assert isinstance(other, (int, float))

        output = Value(self.data**other, (self, ), f'**{other}')
        def _backward():
            self.grad += other * self.data**(other - 1) * output.grad
        output._backward = _backward

        return output
    
    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)
    
    def __rmul__ (self, other, ):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):  # other / self, e.g. 2 / Value(4.0)
        return other * self**-1

    def __neg__(self):
        return self * -1

    def __rsub__(self, other):
        return -self + other
        

    def tanh(self):
        x = self.data 
        tanh = math.tanh(x)  # (e^2x - 1) / (e^2x + 1), but math.tanh doesn't overflow for large x
        output = Value(tanh, (self, ), 'tanh')  #return as value object
        

        def _backward():
            self.grad += (1 - tanh ** 2) * output.grad
        output._backward = _backward
        return output

            

    def backward(self):
        topo = [] # topological order
        visited = set()

        def build_topo(vis):
            if vis not in visited:
                visited.add(vis)
                for child in vis._children:       
                    build_topo(child)
                topo.append(vis)
        build_topo(self)
        topo = reversed(topo)
        self.grad = 1.0 # first element is output and gradient 1 
        for node in topo:
            node._backward()



