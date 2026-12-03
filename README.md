# Stochastic Equilibrium Propagation for Spiking Neural Networks

This repository contains research code for training spiking neural networks (SNNs) with stochastic equilibrium propagation (EP). The method combines probabilistic spiking neurons with EP to support spatially and temporally local learning. The accompanying work studies CIFAR-10, DVS Gesture, and IMDB, alongside MNIST experiments and local-learning baselines.

## Repository structure

- `Image classification/` — image-classification experiments, including CIFAR-10 and MNIST.
- `DVS_gesture/` — DVS Gesture experiments.
- `HopfieldAttention/` — IMDB experiments using an attention-based network.
- `Best_Results/` — example commands for reported configurations.
- `local-learning-baselines/` — implementations of comparison methods; see their individual READMEs for attribution and setup.

Each experiment directory contains its own `main.py`, `Network.py`, and `Tools.py`. Run commands from the corresponding directory so that local imports and dataset paths resolve correctly.

## Environment

The code uses Python, PyTorch, torchvision, SciPy, NumPy, and tqdm. The DVS Gesture loader also uses `tonic`; the IMDB pipeline uses `torchtext`, `torchdata`, Beautiful Soup, and scikit-learn. The exported [`HopfieldAttention/environment.yml`](HopfieldAttention/environment.yml) records one Linux/Python 3.11 and CUDA 12.1 environment with package versions. It is platform-specific and may need adaptation, including access to the appropriate PyTorch CUDA wheels. The older `requirements.txt` files do not list all dependencies and should not be treated as a complete environment specification.

A CUDA-capable GPU is recommended for the full experiments. The examples below use GPU 0; adjust `--device` to the GPU available on your system, or use `--device -1` for CPU execution. Full training may be slow. The environment and commands have not been independently tested on a fresh installation.

## Datasets

- **MNIST and CIFAR-10:** the torchvision loaders request downloads when the datasets are not already present.
- **DVS Gesture:** the code uses `tonic.datasets.DVSGesture` and caches processed events locally.
- **IMDB:** the preprocessing pipeline uses the torchtext IMDB dataset and GloVe embeddings, and creates a local feature cache. The initial download and preprocessing can take time and disk space.

Datasets, trained model checkpoints, and experiment logs are not included in this repository. Follow the dataset providers' access and usage terms.

## Running experiments

The following examples use configurations from `Best_Results/`. From the repository root, run each in a separate shell, or return to the root before switching experiments.

### CIFAR-10

```bash
cd "Image classification"
python main.py --device 0 --dataset cifar10 --optim ep --archi conv --binary_settings bin_crn --layersList 500 --convList 256 256 128 64 3 --expand_output 50 --padding 2 --kernelSize 5 --Fpool 2 --activationFun hardsigm --T 250 --Kmax 50 --beta 0.15 --random_beta 0 --lambda_decay 0.3 --lr 1e-4 1e-4 1e-4 1e-4 1e-4 --batchSize 100 --test_batchSize 256 --epochs 200 --third_phase --optimizer adamw --lr-decay
```

### DVS Gesture

```bash
cd DVS_gesture
python main.py --device 0 --dataset dvsgesture --optim ep --archi conv --binary_settings bin_crn --layersList 550 --convList 256 128 64 2 --expand_output 50 --padding 1 --kernelSize 5 --Fpool 2 --activationFun hardsigm --T 150 --Kmax 35 --beta 0.25 --random_beta 0 --lambda_decay 0.25 --lr 1e-4 1e-4 1e-4 1e-4 --batchSize 64 --test_batchSize 256 --epochs 200 --optimizer adamw --lr-decay --third_phase
```

### IMDB

```bash
cd HopfieldAttention
python main.py --device 0 --dataset imdb --optim ep --archi att --binary_settings bin_crn --layersList 300 300 200 --expand_output 100 --activationFun hardsigm --T 150 --Kmax 50 --beta 0.5 --random_beta 0 --lambda_decay 0.5 --lr 1e-5 1e-5 1e-5 1e-5 --batchSize 10 --test_batchSize 50 --epochs 200 --optimizer adamw --lr-decay --seq_len 256
```

The scripts directly under `Best_Results/` provide additional configurations. Run each script from its corresponding experiment directory: use `Image classification/` for MNIST and CIFAR-10, `DVS_gesture/` for DVS Gesture, and `HopfieldAttention/` for IMDB. For example, from `Image classification/`, run `bash ../Best_Results/cifar10_conv.sh`. Adjust the GPU numbers in the scripts for your system; some scripts write logs with `tee`. Because training involves stochastic spiking, results can vary between runs. This repository does not currently provide a tested, pinned setup or all seeds and saved results needed to guarantee exact reproduction.

## License

The project is distributed under the [MIT License](LICENSE). See the baseline directories for their associated attribution.
