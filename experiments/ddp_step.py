"""Compare one full-batch SGD update with two synchronized CPU workers."""

import os
import sys
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import parameters_to_vector

WORLD_SIZE = 2
ATOL = 1e-12


def step(model, x, y):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    optimizer.zero_grad()
    nn.functional.mse_loss(model(x), y, reduction="mean").backward()
    optimizer.step()
    return parameters_to_vector(model.parameters()).detach()


def worker(rank, rendezvous, expected):
    initial, x, y = fixture()
    reference = torch.tensor(expected, dtype=torch.float64)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=WORLD_SIZE, init_method=rendezvous,
        timeout=timedelta(seconds=30),
    )
    try:
        # Equal shard sizes give each example the same weight after averaging.
        local_x = x.chunk(WORLD_SIZE)[rank]
        local_y = y.chunk(WORLD_SIZE)[rank]
        local_only = step(deepcopy(initial), local_x, local_y)
        synced = step(DistributedDataParallel(initial), local_x, local_y)

        torch.testing.assert_close(synced, reference, rtol=0, atol=ATOL)
        control_error = (local_only - reference).abs().max().item()
        if not control_error > ATOL:
            raise AssertionError("Local-only control did not distinguish synchronization")
        error = (synced - reference).abs().max().item()
        print(f"rank {rank} | DDP max error {error:.6e} | local-only {control_error:.6e}")
    finally:
        dist.destroy_process_group()


def fixture():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    x = torch.randn(16, 4, dtype=torch.float64)
    y = torch.randn(16, 1, dtype=torch.float64)
    initial = nn.Linear(4, 1, dtype=torch.float64)
    return initial, x, y


def main():
    # Pass plain numbers so workers never share parameter storage.
    reference = step(*fixture()).tolist()

    # Keep both workers on this host and avoid a fixed rendezvous port.
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    with TemporaryDirectory() as directory:
        rendezvous = (Path(directory).resolve() / "store").as_uri()
        mp.spawn(worker, args=(rendezvous, reference), nprocs=WORLD_SIZE)
    print("PASS | both ranks match the full batch and both controls differ")


if __name__ == "__main__":
    main()
