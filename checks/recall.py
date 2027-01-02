# /// script
# dependencies = ["torch", "numpy"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""
Check that attention can find earlier tokens. Names do not show this, because the last few letters are sufficient there.
Run it with `uv run checks/recall.py`.

Each sequence has 4 pairs of a letter and a digit, and then one of the letters again. The model must answer with its digit.
- One step: each pair is one token (a3 b7 c1 d4 b -> 7). Attention must find the token that contains the letter.
- Two steps: each pair is two tokens (a 3 b 7 c 1 d 4 b -> 7). The model must also connect each digit to the letter before it.
The pairs are random, so the model cannot learn the answers in training.
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1') # the runs are parallel, so more threads for each run make them slower

from concurrent.futures import ProcessPoolExecutor

import torch
import torch.nn.functional as F

import compare

N_LETTER, N_DIGIT, N_PAIR = 8, 8, 4
TASKS = {'one step': N_LETTER * N_DIGIT + N_LETTER, 'two steps': N_LETTER + N_DIGIT} # name: number of unique tokens

def make_batch(task, size, generator):
    """Random sequences (batch, time) and the correct digit for each of them."""
    letters = torch.rand(size, N_LETTER, generator=generator).argsort(1)[:, :N_PAIR] # all different
    digits = torch.randint(N_DIGIT, (size, N_PAIR), generator=generator)
    asked = torch.randint(N_PAIR, (size, 1), generator=generator)
    question, answer = letters.gather(1, asked), digits.gather(1, asked)[:, 0]
    if task == 'one step':
        return torch.cat([letters * N_DIGIT + digits, N_LETTER * N_DIGIT + question], 1), answer
    pairs = torch.stack([letters, N_LETTER + digits], 2).flatten(1)
    return torch.cat([pairs, question], 1), answer

VARIANTS = { # name: (model, parameter init, options)
    'microgpt': (compare.gpt, compare.init_gpt, {}),
    'microbdh': (compare.bdh, compare.init_bdh, {}),
    'microbdh, same decay in both layers': (compare.bdh, compare.init_bdh, {'decay': (0.5, 0.5)}),
    'microbdh without similarity': (compare.bdh, compare.init_bdh, {'key': torch.ones_like}), # only decay sets the weights
}

def run(task, name, seed, num_steps=2000):
    """Train one model, then return the part of its answers that is correct."""
    torch.set_num_threads(1)
    torch.set_flush_denormal(True) # old memories become extremely small numbers, which are slow
    torch.manual_seed(seed)
    model, init, options = VARIANTS[name]
    P, generator = init(TASKS[task]), torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.Adam([p.requires_grad_() for key, p in P.items() if key != 'mask'], lr=0.01, betas=(0.85, 0.99))
    for step in range(num_steps):
        opt.param_groups[0]['lr'] = 0.01 * (1 - step / num_steps)
        x, answer = make_batch(task, 32, generator)
        opt.zero_grad()
        F.cross_entropy(model(P, x, **options)[:, -1], answer).backward()
        opt.step()
    x, answer = make_batch(task, 4000, torch.Generator().manual_seed(0))
    with torch.no_grad():
        return (model(P, x, **options)[:, -1].argmax(-1) == answer).float().mean().item()

if __name__ == '__main__':
    n_seed = 5
    print(f"correct answers: mean [min, max] of {n_seed} seeds, a random guess gives {1 / N_DIGIT:.0%}")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        jobs = {(task, name): [pool.submit(run, task, name, seed) for seed in range(n_seed)]
                for task in TASKS for name in VARIANTS}
        for (task, name), futures in jobs.items():
            correct = [f.result() for f in futures]
            print(f"{task:10s} {name:36s} {sum(correct) / n_seed:4.0%} [{min(correct):.0%}, {max(correct):.0%}]", flush=True)
