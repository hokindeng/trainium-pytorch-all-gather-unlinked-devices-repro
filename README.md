# all_gather returns wrong data for 8 ranks on two devices that are not directly connected

**Area:** collectives · wrong result, no error · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** under a minute per run

On a trn2.48xlarge, `neuron-ls` reports each device connected to four others: the 16 devices form a 4x4 torus, with rings inside the rows `0-3`, `4-7`, `8-11`, `12-15` and between rows. Devices with consecutive numbers across a row boundary, such as 3 and 4 or 11 and 12, are not connected. With 8 ranks on the 8 logical cores of two such devices, `all_gather` returns each rank its own device's four values and zeros or garbage for the other device:

```
$ NEURON_RT_VISIBLE_CORES=40-47 torchrun --nproc_per_node=8 run.py   # devices 10 and 11, linked
rank 0 cores 40
  torch.float32  all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]

$ NEURON_RT_VISIBLE_CORES=44-51 torchrun --nproc_per_node=8 run.py   # devices 11 and 12, not linked
rank 0 cores 44
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [1, 2, 3, 4, 0, 0, 0, 0]
rank 4 cores 48
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [36, 36, 0, 0, 5, 6, 7, 8]
```

No error is raised, and `all_reduce` and `broadcast` on the same ranks are correct. A DDP run with a contrastive loss, which gathers embeddings from all ranks, trains on wrong negatives while everything else looks healthy. With Lightning the first symptom was "DDP expects same model across all ranks".

We ran the script on 27 two-device combinations ([table](https://github.com/hokindeng/trainium-pytorch-all-gather-unlinked-devices-repro/blob/main/results/device_pairs.md)): all 20 pairs that `neuron-ls` lists as connected are correct, and all 7 pairs that are not connected (0+2, 0+5, 0+15, 3+4, 5+10, 7+8, 11+12) are wrong on every rank. Sixteen ranks on four devices that include such a pair (for example devices 2 to 5), 32 ranks and 64 ranks are correct, as are 2 and 4 ranks on one device. Only the 8-rank, two-device case is affected. Seen on two trn2.48xlarge instances, in every run.

Workaround: choose `NEURON_RT_VISIBLE_CORES` so that the two devices are linked (for 8 ranks, start at a core number that is a multiple of 8).

## Expected

Either correct data, or an error from `init_process_group` for a set of cores the collectives cannot serve.

## Why it matters

Eight cores is a natural DDP size, and whether it is correct depends on which eight cores are visible. Contrastive losses gather embeddings from all ranks, so they train on wrong negatives while gradients (`all_reduce`) and everything else look healthy.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses 8 ranks on 8 logical NeuronCores of a trn2.48xlarge. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
NEURON_RT_VISIBLE_CORES=40-47 torchrun --nproc_per_node=8 run.py
NEURON_RT_VISIBLE_CORES=44-51 torchrun --nproc_per_node=8 run.py
```

Every rank prints `ok` or `WRONG` for each collective, then a `RESULT rank N:` line. To pick the cores: set `NEURON_RT_VISIBLE_CORES` as in the commands above.

Files: `run.py` (`all_reduce`, `broadcast` and `all_gather` checked on every rank); [`results/device_pairs.md`](results/device_pairs.md) (the table referred to above).

## Output on trn2

```
$ NEURON_RT_VISIBLE_CORES=40-47 torchrun --nproc_per_node=8 run.py   # devices 10 and 11, linked
rank 0 cores 40
  torch.float32  all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  RESULT rank 0: all correct
rank 1 cores 41
  torch.float32  all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  RESULT rank 1: all correct
rank 2 cores 42
  torch.float32  all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  RESULT rank 2: all correct
rank 3 cores 43
  torch.float32  all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  RESULT rank 3: all correct
rank 4 cores 44
  torch.float32  all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  RESULT rank 4: all correct
rank 5 cores 45
  torch.float32  all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  RESULT rank 5: all correct
rank 6 cores 46
  torch.float32  all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  RESULT rank 6: all correct
rank 7 cores 47
  torch.float32  all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather ok [1, 2, 3, 4, 5, 6, 7, 8]
  RESULT rank 7: all correct

$ NEURON_RT_VISIBLE_CORES=44-51 torchrun --nproc_per_node=8 run.py   # devices 11 and 12, not linked
rank 0 cores 44
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [1, 2, 3, 4, 0, 0, 0, 0]
  torch.int64    all_reduce ok | broadcast ok | all_gather WRONG [1, 2, 3, 4, 0, 0, 0, 0]
  RESULT rank 0: BUG REPRODUCED
rank 1 cores 45
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [1, 2, 3, 4, 0, 0, 0, 0]
  torch.int64    all_reduce ok | broadcast ok | all_gather WRONG [1, 2, 3, 4, 0, 0, 0, 0]
  RESULT rank 1: BUG REPRODUCED
rank 2 cores 46
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [1, 2, 3, 4, 0, 0, 0, 0]
  torch.int64    all_reduce ok | broadcast ok | all_gather WRONG [1, 2, 3, 4, 0, 0, 0, 0]
  RESULT rank 2: BUG REPRODUCED
rank 3 cores 47
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [1, 2, 3, 4, 0, 0, 0, 0]
  torch.int64    all_reduce ok | broadcast ok | all_gather WRONG [1, 2, 3, 4, 0, 0, 0, 0]
  RESULT rank 3: BUG REPRODUCED
rank 4 cores 48
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [36, 36, 0, 0, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather WRONG [154618822692, 0, 4656722015785320448, 4674736414298996736, 5, 6, 7, 8]
  RESULT rank 4: BUG REPRODUCED
rank 5 cores 49
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [36, 36, 0, 0, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather WRONG [154618822692, 0, 4656722015785320448, 4674736414298996736, 5, 6, 7, 8]
  RESULT rank 5: BUG REPRODUCED
rank 6 cores 50
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [36, 36, 0, 0, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather WRONG [154618822692, 0, 4656722015785320448, 4674736414298996736, 5, 6, 7, 8]
  RESULT rank 6: BUG REPRODUCED
rank 7 cores 51
  torch.float32  all_reduce ok | broadcast ok | all_gather WRONG [36, 36, 0, 0, 5, 6, 7, 8]
  torch.int64    all_reduce ok | broadcast ok | all_gather WRONG [154618822692, 0, 4656722015785320448, 4674736414298996736, 5, 6, 7, 8]
  RESULT rank 7: BUG REPRODUCED
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1072](https://github.com/aws-neuron/torch-neuronx/issues/1072).

Author: Hokin Deng · License: Apache-2.0
