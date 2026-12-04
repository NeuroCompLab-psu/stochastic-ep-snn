# Stochastic Equilibrium Propagation for Spiking Convergent Recurrent Neural Networks

Codebase for training spiking convergent recurrent neural networks using stochastic equilibrium propagation (StochEP). The framework combines probabilistic spiking neurons with equilibrium propagation to support spatially and temporally local learning.

**Paper:** [Stochastic Equilibrium Propagation for Spiking Convergent Recurrent Neural Networks](https://openreview.net/forum?id=eAfflo9Uoo) (TMLR submission on OpenReview).

## Setup

Create a Python environment (Python 3.11 or 3.12) and install the Python dependencies for all four datasets from the repository root. For a CPU installation:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The MNIST CPU quick start was checked on Windows with Python 3.12 before Tonic was added to the requirements. Installation of the complete requirements, CUDA, and real-data DVS Gesture and IMDB runs have not yet been verified end to end. For CUDA 12.1 on a compatible Linux or Windows system, replace the CPU index URL with `https://download.pytorch.org/whl/cu121`; the pinned PyTorch, torchvision, and torchtext versions need matching builds. See the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/) for other platforms and GPU configurations. The root `environment.yml` is the original Linux/CUDA environment export and is provided as a reference, rather than a portable setup.

The requirements include Tonic for DVS Gesture and torchtext, torchdata, Beautiful Soup, and scikit-learn for IMDB. On Windows, installing Tonic may require Microsoft C++ Build Tools to build its `expelliarmus` dependency.

## Quick start: small MNIST run

From the repository root, run the following CPU smoke test. It trains for one epoch on 64 training and 32 test examples; it checks the pipeline and is **not** a paper-result configuration. MNIST is downloaded on first use.

```bash
cd "Image classification"
python main.py --device -1 --dataset mnist --optim ep --archi fc --binary_settings bin_W_N --layersList 784 32 10 --expand_output 1 --T 4 --Kmax 2 --beta 0.5 --lr 0.001 0.001 --batchSize 16 --test_batchSize 16 --epochs 1 --optimizer none --max-train-samples 64 --max-test-samples 32
```

## Repository structure

| Path | Purpose |
| --- | --- |
| `Image classification/` | MNIST and CIFAR-10 experiments |
| `DVS_gesture/` | DVS Gesture experiments |
| `HopfieldAttention/` | IMDB attention experiments |
| `experiment_commands/` | Training scripts for the experiment configurations |
| `requirements.txt` | Python dependencies for all datasets |
| `environment.yml` | Original Linux/CUDA environment export |

Each experiment directory has its own `main.py`, `Network.py`, and `Tools.py`. Run a Python entry point from its experiment directory; the scripts in `experiment_commands/` switch to the appropriate directory automatically.

## Run experiments

From the repository root, run a script with Bash. `DEVICE` selects the PyTorch GPU index; use `-1` for CPU. The default is GPU 0 if CUDA is available, otherwise CPU. Full runs can take substantial time and memory.

```bash
DEVICE=0 bash experiment_commands/cifar10_conv.sh
DEVICE=0 bash experiment_commands/dvs_gesture_conv_ts_decay.sh
DEVICE=0 bash experiment_commands/imdb_attention.sh
DEVICE=0 bash experiment_commands/mnist_1h.sh
```

Other configurations are in `experiment_commands/`. For the CIFAR-10 Poisson variant, append `--spike_dist poisson` to `cifar10_conv.sh`. The scripts pass extra arguments to `main.py`; for example, append `--epochs 1` for a shorter run. To keep a log, append `2>&1 | tee run.log` to the shell command. These scripts use their documented hyperparameters, but exact reproduction is not guaranteed: saved model checkpoints, original logs, and all random seeds are not included.

MNIST and CIFAR-10 are downloaded by torchvision. DVS Gesture is loaded and cached by Tonic. The IMDB pipeline downloads IMDB and GloVe data and builds a local feature cache. Initial downloads may require significant time and disk space. Follow each dataset's access and usage terms.

### Key parameters

| Argument | Meaning |
| --- | --- |
| `--T` | Number of free-phase time steps. |
| `--Kmax` | Number of nudged-phase time steps. |
| `--beta` | Strength of the nudging signal. |
| `--lambda_decay` | Weight of the new pre-activation in the state update. |
| `--binary_settings` | Selects the network implementation, such as `bin_W_N` or `bin_crn`. |
| `--expand_output` | Number of output units assigned to each class. |
| `--max-train-samples`, `--max-test-samples` | Optional MNIST/CIFAR-10 sample limits for quick checks; omit for full datasets. |

Use `python main.py --help` from an experiment directory for its options.

## Paper and citation

See the [OpenReview paper](https://openreview.net/forum?id=eAfflo9Uoo) for the reported experimental results. This provisional citation identifies the TMLR submission; use the citation exported from its OpenReview record when the author, year, and publication details are available.

```bibtex
@misc{stochep_tmlr,
  title        = {Stochastic Equilibrium Propagation for Spiking Convergent Recurrent Neural Networks},
  howpublished = {OpenReview},
  note         = {Submitted to Transactions on Machine Learning Research},
  url          = {https://openreview.net/forum?id=eAfflo9Uoo}
}
```

## License

The project is distributed under the [MIT License](LICENSE).
