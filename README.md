# Stochastic Equilibrium Propagation for Spiking Convergent Recurrent Neural Networks

Codebase for training spiking convergent recurrent neural networks with stochastic equilibrium propagation.

**Paper:** [Stochastic Equilibrium Propagation for Spiking Convergent Recurrent Neural Networks](https://openreview.net/forum?id=eAfflo9Uoo), accepted by TMLR.

## Quick start

The following setup uses CUDA 12.1 and Python 3.12:
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`.

The following command runs a small test on GPU 0 using 64 training examples and 32 test examples for one epoch.
```bash
cd "image_tasks"
python main.py --device 0 --dataset mnist --optim ep --archi fc --binary_settings bin_W_N --layersList 784 32 10 --expand_output 1 --T 4 --Kmax 2 --beta 0.5 --lr 0.001 0.001 --batchSize 16 --test_batchSize 16 --epochs 1 --optimizer none --max-train-samples 64 --max-test-samples 32
cd ..
```

## Repository structure

| Path | Contents |
| --- | --- |
| `image_tasks/` | MNIST and CIFAR-10 experiments |
| `dvs_gesture/` | DVS Gesture experiments |
| `hop_attention/` | IMDB attention experiments |
| `scripts/` | Training scripts for the experiment configurations |
| `requirements.txt` | Dependencies for all datasets |
| `environment.yml` | Original Linux/CUDA environment export |

## Running experiments

Run the experiment scripts from the repository root using the following commands:

```bash
DEVICE=0 bash scripts/cifar10_conv.sh
DEVICE=0 bash scripts/dvs_gesture_conv_ts_decay.sh
DEVICE=0 bash scripts/imdb_attention.sh
DEVICE=0 bash scripts/mnist_1h.sh
```
For the CIFAR-10 Poisson variant, pass `--spike_dist poisson` to `cifar10_conv.sh`.

### Key parameters

| Argument | Description |
| --- | --- |
| `--T` | Number of time steps in the free phase |
| `--Kmax` | Number of time steps in the nudged phase |
| `--beta` | Strength of the nudging signal |
| `--lambda_decay` | Weight given to the new pre-activation during the state update |
| `--binary_settings` | Network implementation to use, such as `bin_W_N` or `bin_crn` |
| `--expand_output` | Number of output units assigned to each class |
| `--max-train-samples`, `--max-test-samples` | Optional sample limits for quick MNIST or CIFAR-10 checks; omit these to use the full datasets |

Run `python main.py --help` from that experiment’s directory for help.

## Paper and citation

```bibtex
@article{lin_stochep,
  title   = {Stochastic Equilibrium Propagation for Spiking Convergent Recurrent Neural Networks},
  author  = {Jiaqi Lin and Yi Jiang and Abhronil Sengupta},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  issn    = {2835-8856},
  url     = {https://openreview.net/forum?id=eAfflo9Uoo}
}
```

## License

This project is released under the [MIT License](LICENSE).
