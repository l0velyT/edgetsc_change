# @author: Hokyee Jau
# @date: 2025/11/16

import os.path as osp
import sys
import json
import random
import argparse
from datetime import datetime
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import warnings
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

warnings.filterwarnings(action='ignore')

from conf import UCR_UEA_MULTIVARIATE_NVARS, UCR_UEA_MULTIVARIATE_LABELS, UCR_UEA_MULTIVARIATE_SEQ_LENGTH
from dataloaders import UCRUEAMultivariateDataset, ucr_uea_multivariate_npy_loader
from utils import ensure_dir, get_logger
from model import EdgeMTSC


def load_multivariate_dataloaders(args):
    ds = args.dataset
    in_channel_size = UCR_UEA_MULTIVARIATE_NVARS[ds]
    num_classes = UCR_UEA_MULTIVARIATE_LABELS[ds]
    seq_length = UCR_UEA_MULTIVARIATE_SEQ_LENGTH[ds]
    valid_ratio = 0
    if args.if_valid:
        valid_ratio = 0.25 if ds == "Paderborn" else 0.2

    data = ucr_uea_multivariate_npy_loader(
        args.dataset,
        valid_ratio=valid_ratio
    )

    train_size = data['train_data'].shape[0] if data['train_data'].shape[0] % args.batch_size != 1 else \
    data['train_data'].shape[0] - 1
    if args.if_valid:
        valid_size = data['val_data'].shape[0] if data['val_data'].shape[0] % args.batch_size != 1 else \
        data['val_data'].shape[0] - 1
        test_size = data['test_data'].shape[0] if data['test_data'].shape[0] % args.batch_size != 1 else \
        data['test_data'].shape[0] - 1
    else:
        test_size = data['test_data'].shape[0] if data['test_data'].shape[0] % args.batch_size != 1 else \
        data['test_data'].shape[0] - 1
        valid_size = test_size

    train_dataloader = DataLoader(
        UCRUEAMultivariateDataset(
            data=data['train_data'][:train_size, :], label=data['train_label'][:train_size]
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if args.if_valid:
        valid_dataloader = DataLoader(
            UCRUEAMultivariateDataset(
                data=data['val_data'][:valid_size, :], label=data['val_label'][:valid_size]
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
    else:
        valid_dataloader = None

    test_dataloader = DataLoader(
        UCRUEAMultivariateDataset(
            data=data['test_data'][:test_size, :], label=data['test_label'][:test_size]
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if not args.if_valid:
        valid_dataloader = test_dataloader

    dataset_config = dict(
        num_classes=num_classes,
        input_size=in_channel_size,
        train_size=train_size,
        valid_size=valid_size,
        test_size=test_size,
        seq_length=seq_length,
    )

    return train_dataloader, valid_dataloader, test_dataloader, dataset_config


def get_logger_checkpoint_dir_timestamp(args):
    timestamp = datetime.now().timestamp()
    experiment_name = f'{args.ablation}-{timestamp}'
    experiment_dir = osp.join(args.checkpoint_dir, experiment_name)
    ensure_dir(experiment_dir)

    log_file = osp.join(experiment_dir, f'{timestamp}.log')
    logger = get_logger(input_file=log_file, name=experiment_name + "_" + str(timestamp))
    return logger, experiment_dir, timestamp


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_model(args, dataset_config, logger):
    model_config = dict(
        num_classes=dataset_config['num_classes'],
        seq_len=dataset_config['seq_length'],
        in_channels=dataset_config['input_size'],
        dropout=0.2,
        widthwise_kernel_size=13,
        cls_type="all",
        hidden_channels=[256, 64],
    )

    if args.ablation == 'EdgeMTSC#K=5':
        model_config['widthwise_kernel_size'] = 5
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=7':
        model_config['widthwise_kernel_size'] = 7
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=9':
        model_config['widthwise_kernel_size'] = 9
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=11':
        model_config['widthwise_kernel_size'] = 11
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=13':
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=15':
        model_config['widthwise_kernel_size'] = 15
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=17':
        model_config['widthwise_kernel_size'] = 17
        model = EdgeMTSC(**model_config)

    if args.ablation == 'EdgeMTSC#K=47':
        model_config['widthwise_kernel_size'] = 47
        model = EdgeMTSC(**model_config)

    logger.info(model_config)
    return model


def log_information(logger, result_dict, **kwargs):
    logging_info = dict(**kwargs, **{key: np.round(np.mean(value), 4) for key, value in result_dict.items()})
    logger.info(json.dumps(logging_info))


def calc_loss(loss_func, metrics_func, output, target):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Loss = loss_func(input=output, target=target.to(torch.int64))
        metrics = {'loss': Loss.item()}

        true_array = target.detach().numpy()
        prob_array = nn.functional.softmax(output, dim=1).cpu().detach().numpy().reshape(true_array.shape[0], -1)
        pred_array = np.argmax(prob_array, axis=1)

        for key, func in metrics_func.items():
            __value = func(true_array, pred_array)
            metrics[key] = __value
        return Loss, metrics


def train_epoch(train_dataloader, device, model, optimizer, num_iter, logger, loss_func, metrics_func, **kwargs):
    for idx, batch in enumerate(train_dataloader):
        X = batch['X'].to(device, non_blocking=True)
        y = batch['y'].to(device, dtype=torch.long, non_blocking=True)
        output = model(X)

        optimizer.zero_grad(set_to_none=True)
        loss = loss_func(output, y)
        loss.backward()
        optimizer.step()
    return model


def valid_epoch(valid_dataloader, device, model, loss_func, metrics_func, num_iter, logger,
                round_name='valid-iter', **kwargs):
    predictions = []
    ground_truths = []
    with torch.no_grad():
        for idx, batch in enumerate(valid_dataloader):
            X = batch['X'].to(device, non_blocking=True)
            y = batch['y']
            output = model(X)

            predictions.append(output.cpu())
            ground_truths.append(y.cpu())

    predictions = torch.concat(predictions, dim=0)
    ground_truths = torch.concat(ground_truths, dim=0)

    _loss, _metrics = calc_loss(loss_func, metrics_func,
                                output=predictions, target=ground_truths.type(torch.LongTensor))

    true_array = ground_truths.numpy()
    pred_array = predictions.argmax(dim=1).numpy()
    labels = list(range(predictions.shape[1]))
    diagnostics = {
        'round': f'{round_name}-diagnostics',
        'idx': num_iter,
        'per_class_recall': np.round(
            recall_score(true_array, pred_array, labels=labels, average=None, zero_division=0), 4
        ).tolist(),
        'confusion_matrix': confusion_matrix(true_array, pred_array, labels=labels).tolist(),
    }
    log_information(logger, _metrics, round=round_name, idx=num_iter)
    logger.info(json.dumps(diagnostics))
    return model, _metrics


def apply_training_defaults(args):
    """Apply conservative defaults for held-out Paderborn folders only."""
    if args.dataset == 'Paderborn':
        defaults = {'batch_size': 32, 'epochs': 20, 'learning_rate': 1e-3, 'val_interval': 5}
    else:
        defaults = {'batch_size': 16, 'epochs': 200, 'learning_rate': 1e-2, 'val_interval': 1}
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('--ablation', default='EdgeMTSC#K=5', type=str)
    arg_parser.add_argument('--seed', default=42, type=int)

    # dataset
    arg_parser.add_argument('--dataset', default="ArticularyWordRecognition", type=str)
    arg_parser.add_argument('--if-valid', default=0, type=int)

    # dataloader
    arg_parser.add_argument('--num-workers', default=1, type=int)
    arg_parser.add_argument('--batch-size', default=None, type=int)

    # models
    arg_parser.add_argument('--dropout', default=0.2, type=float)

    # training hyperparams
    arg_parser.add_argument('--epochs', default=None, type=int)
    arg_parser.add_argument('--learning-rate', default=None, type=float)
    arg_parser.add_argument('--val-interval', default=None, type=int)
    arg_parser.add_argument('--checkpoint-dir', default='checkpoints', type=str)
    arg_parser.add_argument('--device', default='cuda:0', type=str)

    args = arg_parser.parse_args()
    args = apply_training_defaults(args)
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0 or args.val_interval <= 0:
        arg_parser.error('epochs, batch-size, learning-rate, and val-interval must be positive')

    logger, exp_dir, timestamp = get_logger_checkpoint_dir_timestamp(args)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(timestamp)
    if not sys.platform.startswith('linux'):
        args.num_workers = 0
    set_seed(args.seed)

    train_dataloader, valid_dataloader, test_dataloader, dataset_config = load_multivariate_dataloaders(args)
    model = get_model(args, dataset_config, logger)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_func = nn.CrossEntropyLoss()

    metrics_func = {}
    metrics_func['acc'] = accuracy_score
    metrics_func['bacc'] = balanced_accuracy_score
    metrics_func['f1_macro'] = partial(f1_score, zero_division=1.0, average='macro')
    metrics_func['f1_micro'] = partial(f1_score, zero_division=1.0, average='micro')
    metrics_func['prec_macro'] = partial(precision_score, average='macro')
    metrics_func['prec_micro'] = partial(precision_score, average='micro')
    metrics_func['rec_macro'] = partial(recall_score, average='macro')
    metrics_func['rec_micro'] = partial(recall_score, average='micro')

    logger.info(
        f"Start training Task#{args.dataset}: epochs={args.epochs}, batch_size={args.batch_size}, "
        f"learning_rate={args.learning_rate}, val_interval={args.val_interval}, seed={args.seed}"
    )
    model.to(device)
    max_acc = -np.inf
    best_checkpoint = osp.join(exp_dir, f"{args.dataset}-best.pth")
    for e in range(args.epochs):
        epoch = e + 1
        model.train()
        model = train_epoch(train_dataloader=train_dataloader, device=device, model=model, optimizer=optimizer,
                            num_iter=epoch, logger=logger, loss_func=loss_func, metrics_func=metrics_func)

        should_validate = epoch == 1 or epoch % args.val_interval == 0 or epoch == args.epochs
        if should_validate:
            model.eval()
            model, metrics = valid_epoch(
                valid_dataloader=valid_dataloader, device=device, model=model, optimizer=optimizer,
                num_iter=epoch, logger=logger, loss_func=loss_func, metrics_func=metrics_func
            )
            if max_acc < metrics['acc']:
                max_acc = metrics['acc']
                torch.save(model.state_dict(), best_checkpoint)

    model.load_state_dict(torch.load(best_checkpoint, map_location=device, weights_only=True))
    model.eval().merge(device)
    logger.info(f"Test best checkpoint after SRP: validation_acc={max_acc:.4f}")
    model = valid_epoch(valid_dataloader=test_dataloader, device=device, model=model,
                        optimizer=optimizer, num_iter=args.epochs, logger=logger, loss_func=loss_func,
                        metrics_func=metrics_func, round_name='test')


if __name__ == '__main__':
    main()
