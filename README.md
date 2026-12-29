# Does one distributed training step match a full batch?

This PyTorch DistributedDataParallel (DDP) experiment compares the weights and bias after a synchronized SGD update on two CPU workers with the result from a single process using all 16 examples.

**Both workers matched within `1e-12`.** The control repeats the update on each worker’s eight examples without synchronizing gradients. Both local updates differed from the full-batch result.

| Update | Maximum absolute parameter difference from the full batch |
| --- | ---: |
| Two workers with Gloo | 6.94 × 10⁻¹⁸ |
| Local update on either shard | 3.84 × 10⁻² |

## Reproduce the check

From the repository root on macOS or Linux with Python 3.12 and loopback networking enabled, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: torch==2.16.0 numpy==2.5.5
python experiments/ddp_step.py
```

The [standalone experiment](experiments/ddp_step.py) generates synthetic data and a four-input linear model with seed 42. Each process starts from the same parameters and uses float64, mean squared error and a learning rate of 0.05. With equal shard sizes, averaging the two local mean gradients gives the full-batch mean gradient.

The script exits with an error if either worker misses the absolute tolerance or either control falls within it. Three runs on Apple silicon produced the rounded values above. This checks one update on one fixture. A training speed or convergence comparison would require a separate benchmark.

## POSTECH coursework

The CPU experiment above is a follow-up to my CSED490F lab at POSTECH. The [course staff’s starter](https://github.com/Postech-25F-CSED490F/CSED490F_DDP_DALI_Training/tree/919496a1) supplied the CIFAR training scaffold. My lab contributions included

- [Worker spawning and process-group initialization](CSED490F_DDP_DALI_Training-main/handler/DDP/utils.py)
- [Wrapping the model on each worker’s CUDA device](CSED490F_DDP_DALI_Training-main/handler/DDP/model.py)
- [Checks for launching workers and initializing the group](CSED490F_DDP_DALI_Training-main/tests)

The CPU experiment runs independently of the lab. The CUDA path remains unverified here, and the course DALI loader is incomplete.
