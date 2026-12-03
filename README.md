# StochEP: Stochastic Equilibrium Propagation for Spiking Neural Networks

Research code for training spiking convergent recurrent neural networks using stochastic equilibrium propagation (StochEP). The framework combines probabilistic spiking neurons with equilibrium propagation to support spatially and temporally local learning.

**Paper:** Jiaqi Lin, Yi Jiang, and Abhronil Sengupta, *StochEP: Stochastic Equilibrium Propagation for Spiking Convergent Recurrent Neural Networks*. [arXiv](https://arxiv.org/abs/2511.11320) · [OpenReview](https://openreview.net/forum?id=eAfflo9Uoo)

## Setup

Create a Python environment (Python 3.11 or 3.12) and install the core dependencies from the repository root. For a CPU installation:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The CPU setup and quick start were checked on Windows with Python 3.12. CUDA, DVS Gesture, and IMDB have not yet been tested with this consolidated setup. For CUDA 12.1 on a compatible Linux or Windows system, replace the CPU index URL with `https://download.pytorch.org/whl/cu121`; the pinned PyTorch, torchvision, and torchtext versions need matching builds. See the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/) for other platforms and GPU configurations. The root `environment.yml` is the original Linux/CUDA environment export and is provided as a reference, rather than a portable setup.

For DVS Gesture, also install `python -m pip install tonic==1.6.0`. Some platforms may require a C/C++ compiler to build Tonic dependencies. IMDB uses the `torchtext`, `torchdata`, Beautiful Soup, and scikit-learn packages listed in `requirements.txt`.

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
| `requirements.txt` | Core Python dependencies |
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

## Reported results

Test accuracies from [Table 1 of the arXiv preprint](https://arxiv.org/html/2511.11320v2), for the authors' StochEP models. Parentheses give the reported standard deviation; the table caption describes five independent runs. These are paper results, not results newly run from this repository.

| Dataset | Model | Test accuracy (%) |
| --- | --- | ---: |
| MNIST | 1FC / 2FC / 2C | 97.46 / 98.05 / 98.99 |
| CIFAR-10 | 5C (Bernoulli) | 81.33 (0.18) |
| CIFAR-10 | 5C (Poisson) | 81.73 (0.19) |
| DVS Gesture | 3C | 89.92 (0.74) |
| IMDB | 1HA1FC | 80.99 (0.30) |

## Citation

```bibtex
@misc{lin2025stochep,
  title         = {StochEP: Stochastic Equilibrium Propagation for Spiking Convergent Recurrent Neural Networks},
  author        = {Lin, Jiaqi and Jiang, Yi and Sengupta, Abhronil},
  year          = {2025},
  eprint        = {2511.11320},
  archivePrefix = {arXiv},
  primaryClass  = {cs.ET},
  url           = {https://arxiv.org/abs/2511.11320}
}
```

## License

The project is distributed under the [MIT License](LICENSE).
