import numpy as np
print(np.__version__)
import os
import time
import torch
print(torch.__version__)

def numpy2tensor(x):
    """
    Creates a torch.Tensor from a numpy.ndarray.

    Parameters:
    x (numpy.ndarray): 1-dimensional numpy array.

    Returns:
    torch.Tensor: 1-dimensional torch tensor.
    """

    return  torch.from_numpy(x)
'''
X = np.random.randint(-1000, 1000, size=3000)
print(type(numpy2tensor(X)))
#<class 'torch.Tensor'>
'''
def tensor2numpy(x):
    """
    Creates a numpy.ndarray from a torch.Tensor.

    Parameters:
    x (torch.Tensor): 1-dimensional torch tensor.

    Returns:
    numpy.ndarray: 1-dimensional numpy array.
    """

    return x.numpy()

# X = np.random.randint(-1000, 1000, size=3000)
# X = torch.from_numpy(X)
# print(type(tensor2numpy(X)))
# #<class 'numpy.ndarray'>

def PYTORCH_dot(x, y):
    """
    Dot product of two tensors.

    Parameters:
    x (torch.Tensor): 1-dimensional torch tensor.
    y (torch.Tensor): 1-dimensional torch tensor.

    Returns:
    torch.int64: scalar quantity.
    """

    return torch.dot(x, y)
'''
np.random.seed(0)
X = np.random.randint(-1000, 1000, size=3000)
Y = np.random.randint(-1000, 1000, size=3000)
X = numpy2tensor(X)
Y = numpy2tensor(Y)

print(PYTORCH_dot(X,Y))
'''

def PYTORCH_outer(x, y):
    """
    Compute the outer product of two vectors.

    Parameters:
    x (torch.Tensor): 1-dimensional torch tensor.
    y (torch.Tensor): 1-dimensional torch tensor.

    Returns:
    torch.Tensor: 2-dimensional torch tensor.
    """

    return torch.outer(x, y)

'''
np.random.seed(0)
X = np.random.randint(-1000, 1000, size=3000)
Y = np.random.randint(-1000, 1000, size=3000)


X = numpy2tensor(X)
Y = numpy2tensor(Y)
#[[  59092 -144096  136512 ...  -53088  -86268   53404]
# [  82467 -201096  190512 ...  -74088 -120393   74529]
# [-122111  297768 -282096 ...  109704  178269 -110357]
# ...
# [-144551  352488 -333936 ...  129864  211029 -130637]
# [-179707  438216 -415152 ...  161448  262353 -162409]
# [  88825 -216600  205200 ...  -79800 -129675   80275]]
'''

def PYTORCH_multiply(x, y):
    """
    Multiply arguments element-wise.

    Parameters:
    x (torch.Tensor): 1-dimensional torch tensor.
    y (torch.Tensor): 1-dimensional torch tensor.

    Returns:
    torch.Tensor: 1-dimensional torch tensor.
    """

    return x * y
'''
np.random.seed(0)
X = np.random.randint(-1000, 1000, size=3000)
Y = np.random.randint(-1000, 1000, size=3000)


X = numpy2tensor(X)
Y = numpy2tensor(Y)

print(PYTORCH_multiply(X,Y))
# [  59092 -201096 -282096 ...  129864  262353   80275]
'''
def PYTORCH_sumproduct(x, y):
    """
    Sum over all the dimensions of the outer product of two vectors.

    Parameters:
    x (torch.Tensor): 1-dimensional torch tensor.
    y (torch.Tensor): 1-dimensional torch tensor.

    Returns:
    torch.int64: scalar quantity.
    """

    return torch.sum(torch.outer(x, y))
'''
np.random.seed(0)
X = np.random.randint(-1000, 1000, size=3000)
Y = np.random.randint(-1000, 1000, size=3000)

X = numpy2tensor(X)
Y = numpy2tensor(Y)

print(PYTORCH_sumproduct(X,Y))
# tensor(265421520)
'''
def PYTORCH_ReLU(x):
    """
    Applies the rectified linear unit function element-wise.

    Parameters:
    x (torch.Tensor): 2-dimensional torch tensor.

    Returns:
    torch.Tensor: 2-dimensional torch tensor.
    """
    # torch.tensor(0.0) creates 0-dim tensor with value 0.0, by default requires_grad=False
    # torch.maximum() perform element-wise comparison between two tensors(scalars), broadcastable
    return torch.maximum(torch.tensor(0.0), x)
'''
np.random.seed(0)
X = np.random.randint(-1000, 1000, size=(3000,3000))


X = numpy2tensor(X)

print(PYTORCH_ReLU(X))
#tensor([[  0.,   0., 653.,  ..., 773., 961.,   0.],
#        [  0., 456.,   0.,  ..., 168., 273.,   0.],
#        [936., 475.,   0.,  ..., 408.,   0.,   0.],
#        ...,
#        [  0., 396., 457.,  ..., 646.,   0.,   0.],
#        [645., 943.,   0.,  ..., 863.,   0., 790.],
#        [641.,   0., 379.,  ..., 347.,   0.,   0.]])
'''
def PYTORCH_PrimeReLU(x):
    """
    Applies the derivative of the rectified linear unit function
    element-wise.

    Parameters:
    x (numpy.ndarray): 2-dimensional torch tensor.

    Returns:
    numpy.ndarray: 2-dimensional torch tensor.
    """
    out = torch.zeros(x.shape, dtype=float)
    out = out.masked_fill(x >= 0.0, 1.0)

    return out
'''
np.random.seed(0)
X = np.random.randint(-1000, 1000, size=(3000,3000))

X = numpy2tensor(X)

print(PYTORCH_PrimeReLU(X))
#[[0 0 1 ... 1 1 0]
# [0 1 0 ... 1 1 0]
# [1 1 0 ... 1 0 0]
# ...
# [0 1 1 ... 1 0 0]
# [1 1 0 ... 1 0 1]
# [1 0 1 ... 1 0 0]]
'''

def PYTORCH_flatten(input_tensor):
    """
    Reshapes a tensor into a 1-dimensional array while maintaining the order of elements.

    Parameters:
    x (torch.Tensor): 3-dimensional torch tensor.

    Returns:
    torch.Tensor: 1-dimensional torch tensor.
    """
    return input_tensor.flatten()
'''
np.random.seed(0)
X = np.random.randint(-10, 10, size=(100,100,100))

X = numpy2tensor(X)

print(PYTORCH_flatten(X))
#[ 2, 5, -10, ..., 1, 3, -3]
'''

def PYTORCH_unsqueeze(X,dim):
    """
    Adds a new dimension to a tensor at the specified position 'dim'.

    Parameters:
    x (torch.Tensor): 2-dimensional torch tensor.

    dim (int): scalar.

    Returns:
    torch.Tensor: 3-dimensional torch tensor.
    """

    return X.unsqueeze(dim)
'''
np.random.seed(0)
X = np.random.randint(0, 5, size=(100,100))

X = numpy2tensor(X)

print(PYTORCH_unsqueeze(X,0))
print("\n")

print("Shape before unsqueeze: ",X.shape)
print("Shape after unsqueeze: ",PYTORCH_unsqueeze(X,0).shape)
# [[[4 0 3 ... 2 2 3]
#  [2 3 2 ... 2 3 3]
#  [1 3 4 ... 0 2 4]
#  ...,
#  [2 0 1 ... 4 4 3]
#  [2 4 3 ... 3 0 0]
#  [2 3 4 ... 4 3 1]]]

#Shape before unsqueeze: torch.Size([100, 100])
#Shape after unsqueeze: torch.Size([1, 100, 100])

X = np.array([[1,2,3],[4,5,6]])
X = numpy2tensor(X)
'''
