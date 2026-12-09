# SRM-DINO Fusion
A dual-branch framework for real and fake image detection, combining learnable Spatial Rich Model (SRM) filters, ResNet-50, and DINOv3.

## Dependency

- Python 3.10+
- PyTorch
- torchvision
- transformers
- numpy
- pillow
- opencv-python
- tqdm

## Installation

Clone this repository:

```bash
git clone https://github.com/yzhai50/Srm-Dino-Fusion.git
cd Srm-Dino-Fusion
```

Install the required dependencies:

```bash
pip install torch torchvision transformers numpy pillow opencv-python tqdm
```

Please ensure that the installed PyTorch version is compatible with your CUDA environment.

## Dataset

The training dataset is based on [AlignedForensics](https://github.com/AniSundar18/AlignedForensics).

Please download and organize the dataset according to the directory structure specified in `dataset_srm_dino.py`.

## Pretrained Weights

Download the pretrained weights from Baidu Netdisk:

- **File:** SrmDino
- **Link:** [Baidu Netdisk](https://pan.baidu.com/s/1ZpGIk2A0CF65xbyspR_0gQ)
- **Extraction Code:** `mxyy`

Please configure the checkpoint path in `test.py` before evaluation.

## Usage

**Training:**

Configure the dataset and model paths in `train.py`, then run:

```bash
python train.py
```

**Testing:**

Download the pretrained weights and configure the checkpoint path in `test.py`, then run:

```bash
python test.py
```

## Citation

If you use this code in your research, please cite this repository:

```bibtex
@misc{srmdinofusion,
  title={SRM-DINO Fusion},
  author={Zhai, Yuhang},
  year={2026},
  url={https://github.com/yzhai50/Srm-Dino-Fusion}
}
```

## License

Please contact the repository author for licensing and commercial use permissions.
