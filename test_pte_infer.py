import argparse
import json
import numpy as np
import torch


def load_executorch_model(pte_path):
    """
    不同 ExecuTorch 版本的 Python 运行接口可能略有差异。
    这里优先使用常见的 portable_lib 加载方式。
    """
    from executorch.extension.pybindings.portable_lib import _load_for_executorch
    return _load_for_executorch(pte_path)


def run_forward(module, x):
    """
    尝试兼容几种常见调用形式。
    """
    try:
        out = module.forward((x,))
    except TypeError:
        try:
            out = module.forward(x)
        except TypeError:
            out = module.run_method("forward", (x,))

    if isinstance(out, (tuple, list)):
        out = out[0]

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy-dir", default="deploy_articulary_k5")
    args = parser.parse_args()

    with open(f"{args.deploy_dir}/meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    with open(f"{args.deploy_dir}/classes.json", "r", encoding="utf-8") as f:
        classes = json.load(f)

    pte_path = f"{args.deploy_dir}/{meta['model_file']}"

    x_np = np.load(f"{args.deploy_dir}/sample_input.npy").astype(np.float32)
    y_true = int(np.load(f"{args.deploy_dir}/sample_label.npy")[0])

    x = torch.from_numpy(x_np).contiguous()

    print("PTE model:", pte_path)
    print("input shape:", tuple(x.shape))
    print("true label:", y_true, classes[y_true])

    module = load_executorch_model(pte_path)

    with torch.no_grad():
        logits = run_forward(module, x)

    if isinstance(logits, torch.Tensor):
        logits_np = logits.detach().cpu().numpy()
    else:
        logits_np = np.array(logits)

    pred = int(np.argmax(logits_np, axis=1)[0])

    print("logits shape:", logits_np.shape)
    print("pred label:", pred, classes[pred])
    print("correct:", pred == y_true)


if __name__ == "__main__":
    main()