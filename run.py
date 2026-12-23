"""all_gather returns wrong values when the 8 ranks sit on two chips that are not directly linked.

On a trn2.48xlarge (16 chips, 4 logical cores each), `neuron-ls` shows which chips are
connected. Devices 11 and 12 are not; devices 10 and 11 are.

    NEURON_RT_VISIBLE_CORES=40-47 torchrun --nproc_per_node=8 run.py   # devices 10+11: correct
    NEURON_RT_VISIBLE_CORES=44-51 torchrun --nproc_per_node=8 run.py   # devices 11+12: all_gather wrong
"""
import os

import torch
import torch.distributed as dist
import torch_neuronx  # noqa: F401

dist.init_process_group("neuron")
rank, world = dist.get_rank(), dist.get_world_size()
dev = torch.device(f"neuron:{int(os.environ['LOCAL_RANK'])}")
lines = []
ok = True
for dtype in (torch.float32, torch.int64):
    x = torch.full((4,), rank + 1, dtype=dtype, device=dev)
    dist.all_reduce(x)
    reduce_ok = x.cpu()[0].item() == world * (world + 1) // 2

    out = [torch.zeros(2, dtype=dtype, device=dev) for _ in range(world)]
    dist.all_gather(out, torch.full((2,), rank + 1, dtype=dtype, device=dev))
    got = [int(t.cpu()[0]) for t in out]
    gather_ok = got == list(range(1, world + 1))

    b = torch.full((3,), rank + 7, dtype=dtype, device=dev)
    dist.broadcast(b, 0)
    broadcast_ok = int(b.cpu()[0]) == 7
    ok = ok and reduce_ok and gather_ok and broadcast_ok
    lines.append(f"{str(dtype):14s} all_reduce {'ok' if reduce_ok else 'WRONG'} | broadcast {'ok' if broadcast_ok else 'WRONG'} | all_gather {'ok' if gather_ok else 'WRONG'} {got}")
dist.barrier()
print(f"rank {rank} cores {os.environ.get('NEURON_RT_VISIBLE_CORES')}\n  " + "\n  ".join(lines) + f"\n  RESULT rank {rank}: {'all correct' if ok else 'BUG REPRODUCED'}", flush=True)
dist.destroy_process_group()
