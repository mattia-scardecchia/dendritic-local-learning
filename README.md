# Dendritic local learning

[![arXiv:2612.30184](https://img.shields.io/badge/arXiv-2612.30184-b31b1b.svg)](https://arxiv.org/abs/2612.30184)

Official implementation of the learning experiments in *Dendritic gating and persistent activity enable local learning in recurrent neural networks* by Mattia Scardecchia and Riccardo Zecchina.

![A dendritic neuron, a chain of recurrent modules, and the timing of supervision and plasticity in the coordinated, delayed and distributed protocols.](model.png)

## Quick start

From the repository root, in a Python 3.11+ environment, run

```sh
python -m pip install .
dendritic-train benchmark --n 32 --r 4 --k 8 --limit 128 --epochs 1
```

This trains a small network on the first 128 CIFAR-10 images and evaluates it on the first 128 test images.
Images come from Hugging Face. Each input feature is standardized using the training split.
The command prints the configuration, then the fraction of misclassified test images.
For local learning, `test_error` uses the trained readout and `frozen_error` uses the class prototypes.
For full runs use a GPU with a compatible JAX installation.

## Reading the code

Start with `step` in [model.py](src/model.py) to follow one minibatch through the local learning rule.
In the benchmark, `_supervised_state` runs the dynamics with the teacher signal.
Then `local_grad` computes the gradients of the two margin losses and `_update` applies them to the synapses.
The readout learns to classify the same state.
`infer` runs the dynamics without the teacher and returns each module's state and class scores.

[config.py](src/config.py) defines the presets and learning rates.
[train.py](src/train.py) calls `step` for each minibatch and evaluates the trained network.

## Using the model in Python

The output loop lets the network feed a mixture of class prototypes back to the neurons after supervision ends.
Here we train one small network and evaluate it with two different inference step sizes.

```python
from dataclasses import replace

from dendritic_local_learning import preset
from dendritic_local_learning.train import evaluate, load_data, train

(x, y), test = load_data("cifar10", limit=128)
config = preset("output-loop", n=32, r=4, k=8, epochs=1)
net = train(config, x, y)
for steps, dt in [(10, 0.5), (5, 1.0)]:
    inference = replace(config, steps=steps, dt=dt)
    print(dt, evaluate(inference, net, *test))
```

For your own data, pass feature vectors of shape `(batch, features)` and integer labels starting at zero.
Set `classes` in the preset to the number of classes.

To follow individual steps in [model.py](src/model.py), use `init` to create the network and `project` to get its initial potentials.
Pass `visible(config, net)` to `advance` so binary synapses use their signed weights.
For the output loop, use `advance_output` with the output potentials initialized to zero and the step index starting at zero.

Use `--save network.npz` to save a trained model.
`load` in [train.py](src/train.py) returns its configuration and weights.

## Experiments

For Fig. 2A–D, compare the local rule, backpropagation through time (BPTT) and a readout trained on the initial state.

```sh
dendritic-train benchmark --method local --n 4096 --r 256 --seed 0
dendritic-train benchmark --method bptt --n 4096 --r 256 --seed 0
dendritic-train benchmark --method random --n 4096 --r 256 --seed 0
```

By default, BPTT uses eight steps of size 0.25 for both training and evaluation.
Use `--state sign` or `--state tanh` and `--dataset cifar10` or `--dataset fashion-mnist`.
Here `n` is the number of neurons, `r` the branches per neuron and `k` the synapses per branch (default 62).
For each setting, run seeds 0, 1 and 2 for 50 epochs and report the mean and standard error across seeds.

```sh
# Fig. 3 · Rectifiers, the linear limit and gates frozen after training
dendritic-train gating --endpoints --save network.npz
dendritic-train gating --slope 1 --endpoints
dendritic-train gating --gates-from network.npz

# Fig. 4 · Timing of supervision and plasticity
dendritic-train coordinated
dendritic-train delayed --delay 10 --schedule first
dendritic-train distributed --delay 10

# Fig. 5 · Input gates, depth and binary synapses
dendritic-train chain --layers 4
dendritic-train binary --bits 4

# Appendix · Output feedback, error-based supervision and binary readout
dendritic-train output-loop
dendritic-train error-delayed
dendritic-train binary --bits 4 --binary-readout
```

Use `dendritic-train --help` for overrides. To run the local source with the same arguments, use `python train.py` from the repository root.

- **Supervision.** For local learning in one module without the output loop, `--teacher error` replaces the prototype signal while keeping the timing and rates fixed. The presets `error`, `error-delayed` and `error-distributed` also select the corresponding protocol and parameters. The `output-loop` preset uses prototype supervision and replaces self-coupling with output feedback during training and inference.
- **Frozen gates.** Use `--frozen initial`, `--frozen random` or `--gates-from` with matching sizes and seed.
- **Binary synapses.** Presets cover 3, 4, 6 or 8 bits and `--bits unbounded`. At precisions other than four bits, supply `--readout-width` and `--readout-factor` for a binary readout, plus `--readout-spacing` for finite precision. The spacing and width are in units of 1/√N, and the factor multiplies the readout learning rate.

## License

The code is available under the [PolyForm Noncommercial License 1.0.0](LICENSE.md).
Research, teaching and other noncommercial uses are free. For commercial use, please contact the authors.
