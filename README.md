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

## Initial setup

Set up the NVIDIA driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the host so the container can use the GPU.

With Git and Python 3 installed on the host, clone the workspace and set up the `pytorch/` checkout.

```bash
mkdir pytorch
git clone https://github.com/pupeno/pytorch-workspace.git pytorch/workspace
./pytorch/workspace/setup_third_party_workspace.py
```

Open the outer `pytorch/` directory in your editor and reopen it in its dev container.

## Development

In each dev container shell, enter the source checkout. Bash and Zsh activate its Python environment automatically.

```bash
cd /workspaces/pytorch/pytorch
```

Pull PyTorch and update its submodules.

```bash
git pull --recurse-submodules
```

Build PyTorch before the first test run and rebuild after changing compiled code.

```bash
build-pytorch.sh
```

Compare nested learning rate schedules using the workspace experiment.

```bash
../workspace/196242_nested_lr_scheduler_initial_step/experiment.py
```

## Tests and checks

Run the full test suite.

```bash
python test/run_test.py
```

Run the learning rate scheduler tests.

```bash
python test/optim/test_lrscheduler.py
```
