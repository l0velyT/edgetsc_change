import argparse
import json
import os
import shutil
from functools import partial

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sktime.datasets import load_from_tsfile_to_dataframe

from conf import UCR_UEA_MULTIVARIATE_DATA_ROOT
from dataloaders import process_ts_data, mean_std, mean_std_transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ArticularyWordRecognition")
    parser.add_argument("--pte", required=True)
    parser.add_argument("--out-dir", default="deploy_articulary_k5")
    parser.add_argument("--sample-index", default=0, type=int)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    path_generator = partial(os.path.join, UCR_UEA_MULTIVARIATE_DATA_ROOT, args.dataset)

    train_file = path_generator(f"{args.dataset}_TRAIN.ts")
    test_file = path_generator(f"{args.dataset}_TEST.ts")

    print("Loading:")
    print(train_file)
    print(test_file)

    train_df, y_train_raw = load_from_tsfile_to_dataframe(train_file)
    test_df, y_test_raw = load_from_tsfile_to_dataframe(test_file)

    # 类别编码：部署时必须知道 0/1/2/... 对应原始哪个类别
    label_encoder = LabelEncoder()
    label_encoder.fit(y_train_raw)

    y_test = label_encoder.transform(y_test_raw)

    # 计算最大序列长度，和原仓库 dataloader 保持一致
    train_lengths = train_df.applymap(lambda x: len(x)).values
    test_lengths = test_df.applymap(lambda x: len(x)).values

    train_max_seq_len = int(np.max(train_lengths[:, 0]))
    test_max_seq_len = int(np.max(test_lengths[:, 0]))
    max_seq_len = int(np.max([train_max_seq_len, test_max_seq_len]))

    # 转成 [N, C, L]
    X_train = process_ts_data(train_df, max_seq_len, normalise=False)
    X_test_raw = process_ts_data(test_df, max_seq_len, normalise=False)

    # 和原仓库保持一致：用训练集算 mean/std
    mean, std = mean_std(X_train)

    # 原代码会把 [C] 扩展到 [C, L]
    mean = np.repeat(mean, max_seq_len).reshape(X_train.shape[1], max_seq_len)
    std = np.repeat(std, max_seq_len).reshape(X_train.shape[1], max_seq_len)

    # 防止极端情况下除 0
    std = np.where(std == 0, 1e-8, std)

    X_test_norm = mean_std_transform(X_test_raw, mean, std).astype(np.float32)

    sample_index = args.sample_index
    sample_input = X_test_norm[sample_index:sample_index + 1]  # [1, C, L]
    sample_label = np.array([y_test[sample_index]], dtype=np.int64)

    # 复制 pte
    pte_name = os.path.basename(args.pte)
    target_pte = os.path.join(args.out_dir, pte_name)
    shutil.copyfile(args.pte, target_pte)

    # 保存部署资产
    np.save(os.path.join(args.out_dir, "mean.npy"), mean.astype(np.float32))
    np.save(os.path.join(args.out_dir, "std.npy"), std.astype(np.float32))
    np.save(os.path.join(args.out_dir, "sample_input.npy"), sample_input)
    np.save(os.path.join(args.out_dir, "sample_label.npy"), sample_label)

    classes = [str(x) for x in label_encoder.classes_]
    with open(os.path.join(args.out_dir, "classes.json"), "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)

    meta = {
        "dataset": args.dataset,
        "model_file": pte_name,
        "input_shape": list(sample_input.shape),
        "num_classes": len(classes),
        "sample_index": sample_index,
        "sample_true_label_index": int(sample_label[0]),
        "sample_true_label_name": classes[int(sample_label[0])],
    }

    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("Saved deploy assets to:", args.out_dir)
    print("sample input shape:", sample_input.shape)
    print("sample true label:", int(sample_label[0]), classes[int(sample_label[0])])


if __name__ == "__main__":
    main()