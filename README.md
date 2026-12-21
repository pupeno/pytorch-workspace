# Pablo's PyTorch Contributing Workspace

This repository is Pablo's development workspace for contributing to [PyTorch](https://github.com/pytorch/pytorch).

It keeps the devcontainer configuration, experiments, useful scripts, documentation, and useful links together.

## Work overview

### Open pull requests

- [#196242 - Fix learning rate calculations in nested `SequentialLR` schedulers](https://github.com/pytorch/pytorch/pull/196242): fixes [#196243](https://github.com/pytorch/pytorch/issues/196243).
- [#195633 - Minimal way to make `ReduceLROnPlateau` composable with `SequentialLR` and `ChainedScheduler`](https://github.com/pytorch/pytorch/pull/195633): fixes [#68978](https://github.com/pytorch/pytorch/issues/68978) and [#110761](https://github.com/pytorch/pytorch/issues/110761).

### Actioned pull requests

- [#195634 - Make `PlateauLR` composable](https://github.com/pytorch/pytorch/pull/195634) closed without merging on 2026-11-27. It proposed a fix for [#68978](https://github.com/pytorch/pytorch/issues/68978) and [#110761](https://github.com/pytorch/pytorch/issues/110761).

### Open issues

- [#196243 - `SequentialLR` changes the schedule of nested composite schedulers](https://github.com/pytorch/pytorch/issues/196243).

### Closed issues

- [#176069 - `posix_fallocate` error handling reads stale `errno` instead of return value](https://github.com/pytorch/pytorch/issues/176069).

## Setup

Complete NVIDIA's [host driver and container-toolkit setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) to expose the GPU.

Clone the workspace and run its setup script:

```bash
mkdir pytorch
git clone https://github.com/pupeno/pytorch-workspace.git pytorch/workspace
pytorch/workspace/setup.sh
```

Open the outer `pytorch/` directory in an editor with devcontainer support, then reopen it in its devcontainer.

Build PyTorch:

```bash
build-pytorch.sh
```

## Common Commands

Pull PyTorch:

```bash
cd /workspaces/pytorch/pytorch
git pull --recurse-submodules
```

Run all tests:

```bash
cd /workspaces/pytorch/pytorch
python test/run_test.py
```

Run a specific test:

```bash
cd /workspaces/pytorch/pytorch
python test/optim/test_lrscheduler.py
```

Run local experiments:

```bash
cd /workspaces/pytorch/workspace
python nested_lr_scheduler_initial_step/experiment.py
```
