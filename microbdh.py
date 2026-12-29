"""
The most atomic way to train and run inference for a BDH (Dragon Hatchling) in pure, dependency-free Python.
This file is the graph form of BDH: neurons, synapses, and local rules (Eq. 6 of https://arxiv.org/abs/2509.26507).
Everything else is just efficiency.

Everything that is not BDH comes from microgpt by @karpathy
https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95
"""

import os       # os.path.exists
import math     # math.log, math.exp
import random   # random.seed, random.choices, random.gauss, random.shuffle
random.seed(42) # Let there be order among chaos

# Let there be a Dataset `docs`: list[str] of documents (e.g. a list of names)
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# Let there be a Tokenizer to translate strings to sequences of integers ("tokens") and back
uchars = sorted(set(''.join(docs))) # unique characters in the dataset become token ids 0..n-1
BOS = len(uchars) # token id for a special Beginning of Sequence (BOS) token
vocab_size = len(uchars) + 1 # total number of unique tokens, +1 is for BOS
print(f"vocab size: {vocab_size}")

# Let there be Autograd to recursively apply the chain rule through a computation graph
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads') # Python optimization for memory usage

    def __init__(self, data, children=(), local_grads=()):
        self.data = data                # scalar value of this node calculated during forward pass
        self.grad = 0                   # derivative of the loss w.r.t. this node, calculated in backward pass
        self._children = children       # children of this node in the computation graph
        self._local_grads = local_grads # local derivative of this node w.r.t. its children

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# Initialize the parameters, to store the knowledge of the model
n_neuron = 64   # number of neurons
n_synapse = 16  # number of outgoing synapses of each neuron (n_synapse = n_neuron gives the full graph)
n_layer = 2     # number of layers, all layers use the same synapses and the same memory
decay = 0.5     # how much of the memory stays after each token (0 = no memory, 1 = no forgetting)
block_size = 16 # maximum number of tokens for each name (note: the longest name is 15 characters)
# directly assume sparsity: each neuron gets a few random synapses
synapses = [(j, i) for j in range(n_neuron) for i in random.sample(range(n_neuron), n_synapse)] # from neuron j to neuron i
matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]
# Gx and Gy start larger than the other weights, because with small values many neurons become silent in the first steps
state_dict = {
    'wte': [[Value(abs(random.gauss(0, 0.08))) for _ in range(n_neuron)] for _ in range(vocab_size)], # starts positive, because relu blocks learning for negative values
    'lm_head': matrix(vocab_size, n_neuron),
    'Gx': matrix(1, len(synapses), std=0.3), # for each synapse: does neuron j excite (> 0) or inhibit (< 0) neuron i?
    'Gy': matrix(1, len(synapses), std=0.3), # for each synapse: the same question, but for signals that come from the memory
    'Gs': [[Value(1.0) for _ in synapses]], # for each synapse: how strongly does it write to the memory?
}
params = [p for mat in state_dict.values() for row in mat for p in row] # flatten params into a single list[Value]
print(f"num params: {len(params)}")
print(f"num neurons: {n_neuron}, num synapses: {len(synapses)} of {n_neuron**2} possible")

# Define the model architecture: a function mapping a token and the memory to logits over what comes next
# sigma is the memory: one value for each synapse. X and Y are the activity of the neurons, always >= 0 and mostly 0
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def propagate(signal, weights): # active neurons send signals through their synapses, silent neurons do nothing
    out = [Value(0)] * n_neuron
    for (j, i), w in zip(synapses, weights):
        if signal[j].data > 0:
            out[i] = out[i] + w * signal[j]
    return out

def bdh(token_id, sigma):
    Gx, Gy, Gs = [state_dict[name][0] for name in ('Gx', 'Gy', 'Gs')]
    Y = rmsnorm([w.relu() for w in state_dict['wte'][token_id]]) # the token activates some neurons
    X = [x.relu() for x in propagate(Y, Gx)] # they send signals to other neurons
    new = [Value(0)] * len(synapses) # what this token adds to the memory

    for _ in range(n_layer):
        # 1) Read: this is attention, past tokens with an X similar to this X give back their Y
        A = propagate(X, sigma)
        # 2) Write: Hebbian learning, the synapse from j to i gets stronger if X[j] and Y[i] are active together
        for s, (j, i) in enumerate(synapses):
            if X[j].data > 0 and Y[i].data > 0:
                new[s] = new[s] + X[j] * Y[i] * Gs[s].relu()
        # 3) Select: the memory proposes neurons, but only neurons that are active in X can fire
        Y = rmsnorm([a.relu() * x for a, x in zip(propagate(rmsnorm(A), Gy), X)])
        # 4) Send: the selected neurons activate more neurons
        X = [x + r.relu() for x, r in zip(X, propagate(Y, Gx))]

    sigma = [(s + n) * decay for s, n in zip(sigma, new)] # only the next token sees the new memory, and old memories fade
    logits = linear(rmsnorm(X), state_dict['lm_head'])
    return logits, sigma, Y

# Let there be Adam, the blessed optimizer and its buffers
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params) # first moment buffer
v = [0.0] * len(params) # second moment buffer

# Repeat in sequence
num_steps = 1000 # number of training steps
for step in range(num_steps):

    # Take single document, tokenize it, surround it with BOS special token on both sides
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)

    # Forward the token sequence through the model, building up the computation graph all the way to the loss
    sigma = [Value(0)] * len(synapses) # the memory is empty at the start of each document
    losses, n_active = [], 0
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits, sigma, Y = bdh(token_id, sigma)
        probs = softmax(logits)
        loss_t = -probs[target_id].log()
        losses.append(loss_t)
        n_active += sum(y.data > 0 for y in Y)
    loss = (1 / n) * sum(losses) # final average loss over the document sequence. May yours be low.

    # Backward the loss, calculating the gradients with respect to all model parameters
    loss.backward()

    # Adam optimizer update: update the model parameters based on the corresponding gradients
    lr_t = learning_rate * (1 - step / num_steps) # linear learning rate decay
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
        p.grad = 0

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f} | active neurons {n_active / n / n_neuron:4.0%}", end='\r')

# Inference: may the model babble back to us
temperature = 0.5 # in (0, 1], control the "creativity" of generated text, low to high
print("\n--- inference (new, hallucinated names) ---")
for sample_idx in range(20):
    sigma = [Value(0)] * len(synapses)
    token_id = BOS
    sample = []
    for pos_id in range(block_size):
        logits, sigma, _ = bdh(token_id, sigma)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
