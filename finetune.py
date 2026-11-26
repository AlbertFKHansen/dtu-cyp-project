#!/usr/bin/env python3
"""Fine-tune one model (Atom-JEPA or a baseline) for regression OR classification.

Configured with Hydra (conf/), e.g. python finetune.py model=morgan_mlp task=classification"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random

import hydra
from hydra.core.hydra_config import HydraConfig
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import matthews_corrcoef, mean_absolute_error, r2_score, roc_auc_score, average_precision_score
from models import MODELS
from models.gbm import LightGBMModel
from prepare_data import REG, CLS


def masked_loss(pred, y, task, mean, std):
    mask = torch.isfinite(y)
    if not mask.any():
        return None
    # Index BEFORE applying the loss: multiplying NaN losses by zero is not safe.
    if task == 'regression':
        return nn.functional.mse_loss(pred[mask], ((y - mean) / std)[mask])
    return nn.functional.binary_cross_entropy_with_logits(pred[mask], y[mask])


def metrics(frame, predictions, targets, task):
    result = {}
    for j, target in enumerate(targets):
        y = frame[target].to_numpy(dtype=float)
        mask = np.isfinite(y)
        y, pred = y[mask], predictions[mask, j]
        if not len(y):
            result[target] = {'n': 0, ('ST-RAE' if task == 'regression' else 'MCC'): None}
            continue
        if task == 'regression':
            low = frame[target + '_conf_low'].to_numpy(dtype=float)[mask]
            high = frame[target + '_conf_high'].to_numpy(dtype=float)[mask]
            if not (np.isfinite(low).all() and np.isfinite(high).all() and (low <= high).all()):
                raise ValueError(f'Invalid credible intervals for {target}')
            distance = lambda p: np.maximum(low - p, 0) + np.maximum(p - high, 0)
            denom = distance(y.mean()).sum()
            result[target] = {'MAE': float(mean_absolute_error(y, pred)),
                              'R2': float(r2_score(y, pred)) if len(y) > 1 else None,
                              'ST-RAE': float(distance(pred).sum() / denom) if denom > 0 else None,
                              'n': len(y)}
        else:
            both = len(np.unique(y)) == 2
            result[target] = {'MCC': float(matthews_corrcoef(y, pred >= .5)),
                              'AUROC': float(roc_auc_score(y, pred)) if both else None,
                              'AP': float(average_precision_score(y, pred)) if both else None,
                              'n': len(y), 'positive_fraction': float(y.mean())}
    primary = 'ST-RAE' if task == 'regression' else 'MCC'
    scores = [result[t][primary] for t in targets]
    # Do not silently omit an endpoint when reporting a macro score.
    result['macro_' + primary] = (float(np.mean(scores))
        if all(s is not None and np.isfinite(s) for s in scores) else None)
    return result


@torch.no_grad()
def predict(model, loader, task, mean, std):
    model.eval()
    out = []
    for batch in loader:
        p = model(batch)
        p = p * std + mean if task == 'regression' else p.sigmoid()
        out.append(p.float().cpu().numpy())
    values = np.concatenate(out)
    if not np.isfinite(values).all():
        raise RuntimeError('Nonfinite predictions')
    return values

def train_torch(cfg, train, val, targets, task, data, out, on_epoch=None):
    """Trains a torch model with the epoch loop; returns a function frame -> predictions.

    on_epoch(epoch, primary_validation_score) is called after every epoch (used for pruning)."""
    if cfg.train.epochs < 1 or cfg.train.batch_size < 1:
        raise ValueError('epochs and batch_size must be positive')

    warmup = 0
    if cfg.model.type == "atom_jepa":
        warmup = cfg.model.freeze_encoder_epochs
    if not 0 <= warmup < cfg.train.epochs:
        raise ValueError("Frozen warm-up must leave at least one joint-training epoch")
    if warmup and cfg.model.freeze_encoder:
        raise ValueError("Choose EITHER permanent freezing OR frozen warm-up")

    patience = cfg.train.get("patience", 0)
    stale = 0

    model = MODELS[cfg.model.type](cfg.model, cfg.readout, len(targets), data, cfg.device)
    model.fit_preprocessing(train)  # Feature scaling etc. is fitted on the training split ONLY.
    mean = torch.zeros(len(targets), device=model.device)
    std = torch.ones_like(mean)
    if task == 'regression':
        # Fit scaling on the training fold ONLY, separately for each observed endpoint.
        mean = torch.tensor(train[targets].mean().to_numpy(), dtype=torch.float32, device=model.device)
        std = torch.tensor(train[targets].std(ddof=0).to_numpy(), dtype=torch.float32,
                           device=model.device).clamp_min(1e-6)
    batch_size = cfg.train.batch_size
    train_loader = model.loader(train, targets, batch_size, shuffle=True)

    max_conformers = cfg.model.eval_conformers if cfg.model.type == 'atom_jepa' else 1
    if max_conformers < 1:
        raise ValueError('eval_conformers must be positive')

    metric_key = 'macro_ST-RAE' if task == 'regression' else 'macro_MCC'

    # Generator for iterating over num val conformers, yielding (count, predictions) for each count.
    def predictions_by_count(frame, limit):
        if limit == 1:
            loader = model.loader(frame, targets, batch_size)
            yield 1, predict(model, loader, task, mean, std)
            return

        total = None
        for index in range(limit):
            loader = model.loader(
                frame, targets, batch_size,
                conformer_index=index, conformer_count=limit,
            )
            prediction = predict(model, loader, task, mean, std)
            total = prediction.copy() if total is None else total + prediction
            count = index + 1
            yield count, total / count

    optimizer = torch.optim.AdamW(model.param_groups(), weight_decay=cfg.train.weight_decay)

    best_by_count = {}
    best_selection = None
    def selection_key(entry):
        score = entry["score"]
        return (score if task == "regression" else -score, entry["eval_conformers"])

    for epoch in range(1, cfg.train.epochs + 1):
        # Checks
        if cfg.model.type == 'atom_jepa':
            train_loader.dataset.set_epoch(epoch - 1)
        if warmup and epoch == warmup + 1:
            model.set_encoder_frozen(False)
            optimizer.add_param_group(model.encoder_param_group())
            print(f"Unfroze encoder at epoch {epoch}", flush=True)
        # Enter train mode
        model.train()
        loss_sum, observed = 0., 0
        # Training loop
        for batch in train_loader:
            y = batch['y'].to(model.device)
            loss = masked_loss(model(batch).float(), y, task, mean, std)
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']],
                                     cfg.train.grad_clip)
            optimizer.step()
            n = int(torch.isfinite(y).sum())
            loss_sum += loss.item() * n
            observed += n

        # Validation
        scores_by_count = {}
        for count, predictions in predictions_by_count(val, max_conformers):
            score = metrics(val, predictions, targets, task)
            value = score[metric_key]
            if value is None or not np.isfinite(value):
                raise ValueError(f"Undefined {metric_key} for {count} conformers")

            scores_by_count[count] = score
            candidate = {
                "epoch": epoch,
                "score": value,
                "eval_conformers": count,
            }
            previous = best_by_count.get(count)
            if previous is None or selection_key(candidate) < selection_key(previous):
                best_by_count[count] = candidate

        # Write line to history.jsonl, and save best.pt if this epoch is the best so far.
        epoch_count = min(
            scores_by_count,
            key=lambda count: selection_key({
                "score": scores_by_count[count][metric_key],
                "eval_conformers": count,
            }),
        )
        primary_score = scores_by_count[epoch_count]
        epoch_selection = {
            "epoch": epoch,
            "score": primary_score[metric_key],
            "eval_conformers": epoch_count,
        }
        if cfg.model.type == "atom_jepa":
            epoch_selection["encoder_frozen"] = model.encoder_frozen

        previous_best = best_selection
        if previous_best is None or selection_key(epoch_selection) < selection_key(previous_best):
            best_selection = epoch_selection
            torch.save({
                "model": model.state_dict(),
                "mean": mean,
                "std": std,
                "config": cfg_dict(cfg),
                **best_selection,
            }, out / "best.pt")

        # Patience tracks strict score improvement, so only 0-index used.
        score_improved = (
            previous_best is None
            or selection_key(epoch_selection)[0] < selection_key(previous_best)[0]
        )
        if epoch > warmup:
            stale = 0 if score_improved else stale + 1

        record = {
            "epoch": epoch,
            "train_loss": loss_sum / observed,
            **primary_score,
            "selected_eval_conformers": epoch_count,
            "validation_by_conformer_count": scores_by_count,
        }
        if cfg.model.type == "atom_jepa":
            record["encoder_frozen"] = model.encoder_frozen
        with (out / "history.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

        if on_epoch is not None:
            on_epoch(epoch, primary_score[metric_key])
        if patience and stale >= patience and epoch > warmup:
            print(f"Early stopping at epoch {epoch} after {stale} stale epochs", flush=True)
            break

    saved = torch.load(out / "best.pt", map_location=model.device, weights_only=True)
    model.load_state_dict(saved["model"])
    mean, std = saved["mean"], saved["std"]
    selected_count = saved["eval_conformers"]
    print(f'Best epoch: {saved["epoch"]}, validation conformers: {selected_count}', flush=True)

    (out / "best_by_conformer_count.json").write_text(json.dumps(best_by_count, indent=2), encoding="utf-8")
    (out / "best_selection.json").write_text(json.dumps(best_selection, indent=2), encoding="utf-8")

    def predict_frame(frame):
        return list(predictions_by_count(frame, selected_count))[-1][1]

    return predict_frame

def cfg_dict(cfg):
    return OmegaConf.to_container(cfg, resolve=True)

def run(cfg, out, on_epoch=None):
    """Train and evaluate one configuration, writing all artifacts to `out`.

    With evaluate_test=False (hyperparameter tuning) the test split is never loaded and the
    best-epoch validation score (macro ST-RAE or macro MCC) is returned."""
    out = Path(out)
    (out / 'history.jsonl').unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.task not in ('regression', 'classification'):
        raise ValueError(f'Unknown task {cfg.task!r}')
    data = Path(cfg.data)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    task = cfg.task
    targets = REG if task == 'regression' else CLS
    train_all = pd.read_csv(data / task / 'train.csv')
    val_all = pd.read_csv(data / task / 'val.csv')
    frame = pd.concat([train_all, val_all], ignore_index=True)
    train = train_all[train_all[targets].notna().any(axis=1)].copy()
    val = val_all[val_all[targets].notna().any(axis=1)].copy()
    if not len(train) or not len(val):
        raise ValueError('Empty train or validation set')
    if set(train_all.canonical_smiles) & set(val_all.canonical_smiles):
        raise ValueError('Exact molecule leakage between train and validation')
    for t in targets:
        if not train[t].notna().any() or not val[t].notna().any():
            raise ValueError(f'Missing train/validation labels for {t}')
        if task == 'classification':
            if not set(frame[t].dropna()).issubset({0, 1}):
                raise ValueError(f'Nonbinary labels: {t}')
            if train[t].nunique() != 2 or val[t].nunique() != 2:
                raise ValueError(f'{t} needs both classes in train and validation; revise split')
    config = cfg_dict(cfg)
    packages = ['torch', 'atom-jepa', 'rdkit', 'numpy', 'pandas', 'scikit-learn', 'hydra-core',
                'descriptastorus', 'lightgbm']
    config.update(targets=targets, output_dir=str(out),
                  versions={k: importlib.metadata.version(k) for k in packages},
                  preparation=json.loads((data / 'manifest.json').read_text()),
                  split_sha256={name: hashlib.sha256((data / task / f'{name}.csv').read_bytes()).hexdigest()
                                for name in ['train', 'val', 'test']})
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    frame[['Molecule_Name', 'key', 'split']].to_csv(out / 'split.csv', index=False)

    # Sanity baseline fitted on training labels only.
    baseline = np.tile(train[targets].mean().to_numpy(), (len(val), 1))
    (out / 'baseline_metrics.json').write_text(json.dumps(metrics(val, baseline, targets, task), indent=2))
    if cfg.model.type == 'lightgbm':
        model = LightGBMModel(cfg.model, data, cfg.seed)
        best = model.fit(train, val, targets, task, out)
        (out / 'best_iterations.json').write_text(json.dumps(best, indent=2))
        predict_frame = model.predict
    else:
        predict_frame = train_torch(cfg, train, val, targets, task, data, out, on_epoch)

    validation_predictions = predict_frame(val)
    val_scores = metrics(val, validation_predictions, targets, task)
    (out / 'validation_metrics.json').write_text(json.dumps(val_scores, indent=2))
    vp = val[['SMILES', 'Molecule_Name']].copy()
    vp[targets] = validation_predictions
    vp.to_csv(out / 'validation_predictions.csv', index=False)

    if not cfg.evaluate_test:
        return val_scores['macro_' + ('ST-RAE' if task == 'regression' else 'MCC')]

    # Only now load and evaluate the held-out labelled test split.
    test = pd.read_csv(data / task / 'test.csv')
    if not len(test):
        raise ValueError('Empty test set')
    if set(frame.canonical_smiles) & set(test.canonical_smiles):
        raise ValueError('Exact molecule leakage into the test split')
    predictions = predict_frame(test)
    test_scores = metrics(test, predictions, targets, task)
    (out / 'test_metrics.json').write_text(json.dumps(test_scores, indent=2))
    # Classification exports probabilities; metrics use a fixed 0.5 threshold.
    output = test[['SMILES', 'Molecule_Name']].copy()
    output[targets] = predictions
    output.to_csv(out / 'test_predictions.csv', index=False)
    print(f'Held-out test metrics: {test_scores}')


@hydra.main(config_path='conf', config_name='config', version_base='1.3')
def main(cfg):
    run(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == '__main__':
    main()
