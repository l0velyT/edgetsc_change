import argparse
import torch

from model import EdgeMTSC
from conf import (
    UCR_UEA_MULTIVARIATE_NVARS,
    UCR_UEA_MULTIVARIATE_LABELS,
    UCR_UEA_MULTIVARIATE_SEQ_LENGTH,
)

from torch.nn.utils import remove_weight_norm
from torch.export import export

from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower


def remove_all_weight_norm(model):
    """
    EdgeMTSC 里很多 Conv1d / Linear 使用了 weight_norm。
    训练时可以保留，部署导出前建议去掉。
    """
    for module in model.modules():
        try:
            remove_weight_norm(module)
        except ValueError:
            pass


def build_model(dataset, ablation, dropout=0.2):
    in_channels = UCR_UEA_MULTIVARIATE_NVARS[dataset]
    num_classes = UCR_UEA_MULTIVARIATE_LABELS[dataset]
    seq_len = UCR_UEA_MULTIVARIATE_SEQ_LENGTH[dataset]

    kernel_map = {
        "EdgeMTSC#K=5": 5,
        "EdgeMTSC#K=7": 7,
        "EdgeMTSC#K=9": 9,
        "EdgeMTSC#K=11": 11,
        "EdgeMTSC#K=13": 13,
        "EdgeMTSC#K=15": 15,
        "EdgeMTSC#K=17": 17,
        "EdgeMTSC#K=47": 47,
    }

    model = EdgeMTSC(
        seq_len=seq_len,
        in_channels=in_channels,
        num_classes=num_classes,
        dropout=dropout,
        widthwise_kernel_size=kernel_map[ablation],
        hidden_channels=[256, 64],
        cls_type="all",
    )

    return model, in_channels, seq_len


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ArticularyWordRecognition")
    parser.add_argument("--ablation", default="EdgeMTSC#K=5")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="edgemtsc.pte")
    args = parser.parse_args()

    device = torch.device("cpu")

    model, in_channels, seq_len = build_model(args.dataset, args.ablation)

    state_dict = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state_dict)

    model.eval()
    model.to(device)

    # 1. 去掉训练辅助结构 weight_norm
    remove_all_weight_norm(model)

    # 2. 结构重参数化，把多分支结构合并成部署友好的卷积结构
    model.merge(device)

    model.eval()

    # EdgeMTSC 输入格式是 [B, C, L]
    example_input = (torch.randn(1, in_channels, seq_len),)

    # 先测试 PyTorch 模型能不能正常前向传播
    with torch.no_grad():
        eager_output = model(*example_input)
    print("PyTorch output shape:", eager_output.shape)

    # 3. torch.export 导出
    exported_program = export(model, example_input)

    # 4. 转为 ExecuTorch 程序
    executorch_program = to_edge_transform_and_lower(
        exported_program,
        partitioner=[XnnpackPartitioner()]
    ).to_executorch()

    # 5. 保存成 .pte 文件
    with open(args.output, "wb") as f:
        f.write(executorch_program.buffer)

    print(f"Exported ExecuTorch model to: {args.output}")


if __name__ == "__main__":
    main()