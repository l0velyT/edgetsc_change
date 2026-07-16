# EdgeMTSC
AAAI'26: EdgeMTSC: A Lightweight Large-Kernel ConvNet for Multivariate Time Series Classification


# Project Structure
- **appendix.pdf: the additional Appendix of our paper**
- data/: the root dir of the datasets
- data/*/*_TRAIN.ts: the samples for training
- data/*/*_TEST.ts: the samples for evaluation
- conf.py: a script for stable configurations
- dataloaders.py: a script for data preprocessing and data loading 
- model.py: a script holding the Pytorch models
- utils.py: a script holding project construction tools 


# Main Parameters
Input ```python main.py --help```, then you will get the following output.
``` 
usage: main.py [-h] [--ablation ABLATION] [--dataset DATASET] [--if-valid IF_VALID] [--num-workers NUM_WORKERS] [--batch-size BATCH_SIZE] [--dropout DROPOUT] [--epochs EPOCHS] [--checkpoint-dir CHECKPOINT_DIR] [--device DEVICE]

optional arguments:
  -h, --help            show this help message and exit
  --ablation ABLATION
  --dataset DATASET
  --if-valid IF_VALID
  --num-workers NUM_WORKERS
  --batch-size BATCH_SIZE
  --dropout DROPOUT
  --epochs EPOCHS
  --checkpoint-dir CHECKPOINT_DIR
  --device DEVICE
```

# Run EdgeMTSC

```shell 
python main.py --dataset ArticularyWordRecognition
```

## Run Paderborn bearing classification

```shell
python prepare_paderborn.py
python main.py --dataset Paderborn --if-valid 1 --ablation "EdgeMTSC#K=5"
```

The training defaults are tuned for the folder-held-out Paderborn task:
20 epochs, batch size 32, learning rate 0.001, and validation every 5 epochs.
They can be overridden with `--epochs`, `--batch-size`, `--learning-rate`, and
`--val-interval`. Validation logs include a confusion matrix and per-class
recall, and final testing uses the checkpoint with the best validation
accuracy.

The preprocessing uses all seven `Y` signals as input channels. Each class has
four bearing folders per class. The fixed split uses K001/K003, KA01/KA03, and
KI01/KI07 for training; K004, KA05, and KI05 for validation; and K002, KA06,
and KI08 for testing. The fault-bearing choices match artificial damage method
and severity across outer- and inner-ring classes. No folder or MAT recording
is shared between splits. This produces folder-level 50/25/25 splits and saves
`Paderborn_0.25.npy` plus an auditable
`Paderborn_0.25.split.json` manifest. Signals with different sampling rates
are resampled to the `vibration_1` time axis before windowing.

# Requirements
```text
nvidia-cublas-cu12          12.1.3.1
nvidia-cuda-cupti-cu12      12.1.105
nvidia-cuda-nvrtc-cu12      12.1.105
nvidia-cuda-runtime-cu12    12.1.105
nvidia-cudnn-cu12           8.9.2.26
nvidia-cufft-cu12           11.0.2.54
nvidia-curand-cu12          10.3.2.106
nvidia-cusolver-cu12        11.4.5.107
nvidia-cusparse-cu12        12.1.0.106
nvidia-nccl-cu12            2.20.5
nvidia-nvjitlink-cu12       12.4.127
nvidia-nvtx-cu12            12.1.105

scikit-base                 0.7.8
scikit-image                0.19.3
scikit-learn                1.3.0
scipy                       1.10.1
numpy                       1.23.4
pandas                      2.0.3

timm                        1.0.9
torch                       2.3.0
torch_cluster               1.6.3+pt23cu121
torch_geometric             2.5.3
torch-geometric-temporal    0.54.0
torch_scatter               2.1.2+pt23cu121
torch_sparse                0.6.18+pt23cu121
torch_spline_conv           1.2.2+pt23cu121
```


# If you find it is useful, please cite our paper:
```bibtex
@inproceedings{EdgeMTSC,
  title={EdgeMTSC: A Lightweight Large-Kernel ConvNet for Multivariate Time Series Classification},
  author={Zhou, Xueyi and Li, Zhenyu and Chae, Dong-Kyu},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={19},
  pages={16531--16539},
  year={2026}
}
```

python export_executorch.py ^
  --dataset ArticularyWordRecognition ^
  --ablation EdgeMTSC#K=5 ^
  --checkpoint D:\learn_code\EdgeMTSC\checkpoints\EdgeMTSC#K=5-1782810220.021243\ArticularyWordRecognition-best.pth ^
  --output edgemtsc_articulary_k5.pte
