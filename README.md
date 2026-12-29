# microbdh
microgpt for BDH

A minimal implementation of the graph form of BDH (Eq. 6 of [the paper](https://arxiv.org/abs/2509.26507)), with a few random synapses for each neuron and RMSNorm added so it trains well. The paper's experiments use BDH-GPU, a low-rank version that scales to far more neurons. This is for understanding the mechanism, not for reproducing those results.

The model, the training, and the sampling are in one file, [`microbdh.py`](microbdh.py), which has no dependencies. All parts that are not BDH come from [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) by Andrej Karpathy.

## Run

```bash
python microbdh.py
```

The script downloads a list of names, trains on 1,000 of them in one to two minutes, and then invents 20 new names:

```
num params: 6528
num neurons: 64, num synapses: 1024 of 4096 possible
step 1000 / 1000 | loss 2.3322 | active neurons  14%
--- inference (new, hallucinated names) ---
sample  1: shaylon
sample  2: alana
sample  3: kalan
sample  4: miora
```

## How it works

BDH is a graph. The nodes are neurons, and the edges are synapses. Each synapse goes from one neuron `j` to one neuron `i`, and it has:

- **Three weights, `Gx`, `Gy`, and `Gs`.** Training changes them. They stay the same from name to name.
- **One memory value, `sigma`.** The model changes it while it reads. It starts at zero for each name.

`X` and `Y` hold the activity of the neurons. The values are never negative, and most of them are zero. Neurons with a zero value send nothing.

For each token, the token first activates some neurons (`Y`), and these neurons send signals to others (`X`). Then each layer does four steps:

| Step | Code | In Eq. 6 |
|---|---|---|
| **Read** the memory | `A = sigma · X` | σ<sub>t-1</sub> x<sub>t,l</sub> |
| **Write** to the memory | `new += X[j] * Y[i] * Gs` | (y<sub>t,l-1</sub> x<sub>t,l</sub><sup>T</sup>) ⊙ G<sub>s</sub> |
| **Select** neurons | `Y = relu(Gy · A) * X` | y<sub>t,l</sub> = (G<sub>y</sub> σ<sub>t-1</sub> x<sub>t,l</sub>)<sub>+</sub> ⊙ x<sub>t,l</sub> |
| **Send** signals | `X += relu(Gx · Y)` | x<sub>t,l+1</sub> = x<sub>t,l</sub> + (G<sub>x</sub> y<sub>t,l</sub>)<sub>+</sub> |

After the last layer, `sigma = (sigma + new) * decay`. Thus a token reads only what earlier tokens wrote. The table omits `rmsnorm` and the `relu` that keeps `Gs` positive.

The write step is Hebbian learning: a synapse gets stronger when the neurons at its two ends are active together.

### The read step is attention

Suppose that all neurons are connected and that `Gs = 1`. With one layer, `sigma` is then a sum over the past tokens `s`:

```
sigma     = sum over s of  decay^(t-s) * Y_s X_s^T
sigma · X = sum over s of  decay^(t-s) * Y_s * (X_s · X)
```

The dot product `X_s · X` measures how similar a past token is to the current token. Each past token gives back its `Y_s` in proportion to this similarity. This is attention without softmax: `X` is the query and the key, and `Y` is the value. With sparse synapses, each neuron `i` sees only the part of `X` that its synapses carry.

### From microgpt to microbdh

| microgpt | microbdh |
|---|---|
| a list of keys and values that grows with each token | `sigma`, which has a fixed size |
| query, key, and value from three weight matrices | query and key are `X`, value is `Y` |
| softmax | no softmax |
| position embedding `wpe` | `decay`: recent tokens count more |
| MLP | signals between neurons, through `Gx` and `Gy` |

### The connection to BDH-GPU

BDH-GPU uses the same steps, but it does not store the synapses:

- `Gx = Dx·E` and `Gy = Dy·E`, where `E`, `Dx`, and `Dy` are small matrices. All neurons are connected, but the weights are low-rank.
- BDH-GPU sets `Gs = 1` for all pairs. Here, each synapse learns its own `Gs`.
- Because `Gs = 1`, BDH-GPU can store the smaller matrix `E·sigma` in place of `sigma`.

## Differences from the paper

- **Sparse graph:** each neuron gets 16 random synapses, and they do not change. In the paper, training would also select the edges. Set `n_synapse = n_neuron` for the full graph.
- **One set of synapses:** `Gx`, `Gy`, `Gs`, and `sigma` use the same connections. In the paper, each one can have its own graph.
- **One memory:** all layers use the same `sigma`. In Eq. 6, each layer has its own. The paper says that one memory "does not fundamentally change the operation".
- **Signed weights:** one signed weight replaces the separate excitatory and inhibitory weights. The calculation is the same.
- **`rmsnorm`:** Eq. 6 has no normalization. `rmsnorm` is also not a local rule, because it needs the activity of all neurons.
- **Decay:** `sigma` fades by a constant factor. The code in the paper uses RoPE.
- **Token input:** tokens enter through `Y`, so that the first layer has something to write. In Table 1 of the paper, they enter through `X`.
- **Write rule:** Table 1 and Eq. 6 of the paper disagree on the direction of the write and on the order of write and decay. This code follows Eq. 6.

## Results

Loss on 1,000 names that the models did not see in training (mean of 8 seeds, with the lowest and highest in brackets):

| Model | 1,000 steps | 4,000 steps |
|---|---|---|
| microgpt | 2.38 [2.38, 2.39] | 2.30 [2.29, 2.31] |
| **microbdh** | 2.38 [2.37, 2.40] | 2.31 [2.31, 2.32] |
| microbdh without memory (`decay = 0`) | 2.53 [2.53, 2.53] | 2.50 [2.49, 2.50] |
| microbdh without `rmsnorm` | 2.46 [2.45, 2.49] | 2.36 [2.34, 2.39] |
| counts of letter pairs in all 31,033 training names | 2.46 | 2.46 |

- **The memory is useful:** without it, microbdh is worse than the counts of letter pairs.
- **Few neurons are active:** after 1,000 steps, 26% to 44% of `X` and 12% to 19% of `Y` are active, depending on the layer.
- **The memory is not precise:** the `X` of a token and the `X` of the token before it have a cosine similarity of 0.55 in layer 1 and 0.73 in layer 2. Thus the read step is nearer to a fading sum of the past than to an exact lookup.

## Checks

The checks need PyTorch, which [uv](https://docs.astral.sh/uv/) installs automatically:

```bash
uv run checks/gradients.py
```

```bash
uv run checks/compare.py
```

- `gradients.py` compares `microbdh.py` with a calculation by hand, and with a separate matrix version of Eq. 6. The loss and all gradients agree to about 1e-15.
- `compare.py` makes the results table. Add `4000` to the command for the longer training.
