# microbdh: microgpt for bdh

A minimal implementation of the graph form of BDH (Eq. 6 of [the original paper](https://arxiv.org/abs/2509.26507)), with a few random synapses for each neuron and RMSNorm added so it trains well.

The paper's experiments use BDH-GPU, a low-rank version that scales to far more neurons. This is for understanding the mechanism, not for reproducing those results.

The model, the training, and the sampling are in one file, [`microbdh.py`](microbdh.py), which has no dependencies. The comments in the code explain how the model works.

Based on [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) by Andrej Karpathy.

## Run

```bash
python microbdh.py
```

The script downloads a list of first names, trains on 1,000 of them, and then generates 20 names:

```
num params: 6528
num neurons: 64, num synapses: 1024 of 4096 possible
step 1000 / 1000 | loss 2.4191 | active neurons  12%
--- generated names ---
sample  1: sodyn
sample  2: cadamian
sample  3: aman
sample  4: miora
```

## Results

Loss on 1,000 names that the models did not see in training (mean of 8 seeds, with the lowest and highest in brackets):

| Model | 1,000 steps | 4,000 steps |
|---|---|---|
| microgpt | 2.381 [2.375, 2.389] | 2.301 [2.295, 2.307] |
| **microbdh** | 2.404 [2.387, 2.421] | 2.316 [2.302, 2.329] |
| microbdh without memory (`decay = 0`) | 2.530 [2.528, 2.532] | 2.497 [2.494, 2.500] |
| microbdh without `rmsnorm` | 2.453 [2.436, 2.474] | 2.366 [2.352, 2.377] |
| counts of letter pairs in all 30,881 training names | 2.463 | 2.463 |

- **The memory is useful:** without it, microbdh is worse than the counts of letter pairs.
- **Few neurons are active:** after 1,000 steps, 26% to 42% of `X` and 12% to 16% of `Y` are active, depending on the layer.
- **The keys overlap:** the `X` of a token and the `X` of the token before it have a cosine similarity of 0.57 in layer 1 and 0.67 in layer 2. Attention can select one past token only if the keys are different, so a large overlap makes the attention step less selective.

### Recall

Names do not show what attention can do, because the last few letters are sufficient there. These two tasks need it. The model sees 4 random pairs of a letter and a digit, then one of the letters again, and must answer with its digit:

- **One step:** each pair is one token (`a3 b7 c1 d4 b` → `7`). Attention must find the token that contains the letter.
- **Two steps:** each pair is two tokens (`a 3 b 7 c 1 d 4 b` → `7`). The model must also connect each digit to the letter before it.

Correct answers (mean of 5 seeds, with the lowest and highest in brackets, a random guess gives 12%):

| Model | One step | Two steps |
|---|---|---|
| microgpt (1 layer) | 100% [100%, 100%] | 40% [40%, 41%] |
| **microbdh** | 96% [95%, 98%] | 85% [70%, 97%] |
| microbdh, same decay in both layers (0.5) | 100% [100%, 100%] | 43% [36%, 55%] |
| microbdh without similarity | 76% [75%, 77%] | 55% [45%, 66%] |

- **Attention finds the correct token:** without similarity, past tokens count only by how recent they are, and the model makes many more mistakes.
- **The two layers need different decays:** layer 1 forgets fast, so it can connect a digit to the letter just before it. Layer 2 forgets slowly, so it can find this pair later.

## Differences from the paper

- **Fixed topology:** to keep the code simple, the connections between neurons are random, do not change in training, and are the same for `Gx`, `Gy`, `Gs`, and `sigma`. In the paper, `Gx`, `Gy`, and `Gs` can each have different connections, and training would also select them.
- **Signed weights:** one signed weight replaces the separate excitatory and inhibitory weights. The calculation is the same.
- **`rmsnorm`:** Eq. 6 has no normalization, but the model trains better with it. BDH-GPU uses LayerNorm, which also subtracts the mean. We use `rmsnorm` because it keeps silent neurons at zero.
- **Decay:** each layer has its own fixed `decay`. In the paper, all layers use the same rule (`U` in Eq. 6). We changed this because of the two-step [recall test](#recall): with the same decay in both layers, our small model gives only 43% correct answers, and with different decays it gives 85%. Layer 1 then sees mainly the last few tokens, and layer 2 can find older ones. BDH-GPU solves this with RoPE and ALiBi.
- **Token input:** tokens enter through `Y`, as in BDH-GPU. In Table 1 of the paper, they enter through `X`, but then `Y` is zero in the first layer, and nothing is written to the memory.
- **Write rule:** Table 1 and Eq. 6 of the paper disagree on the direction of the write and on the order of write and decay. This code follows Eq. 6.

## Checks

The checks need PyTorch, which [uv](https://docs.astral.sh/uv/) installs automatically:

```bash
uv run checks/gradients.py
```

```bash
uv run checks/compare.py
```

```bash
uv run checks/recall.py
```

- `gradients.py` compares `microbdh.py` with a calculation by hand, and with a separate matrix version of Eq. 6. The loss and all gradients agree to about 1e-15.
- `compare.py` makes the results table for names. Add `4000` to the command for the longer training.
- `recall.py` makes the results table for the recall tasks.
