"""Optuna hyperparameter search over the Hydra-configured fine-tuning pipeline.

One study per (task, model, epoch); tuning uses validation scores only (the test split is never loaded).
The study lives in persistent storage, so re-running the same command continues the same study.

    python tune.py --model atom_jepa --task regression --trials 50 --epochs 20
    optuna-dashboard sqlite:///runs/optuna/regression_atom_jepa_e20.db

    To run a final evaluation on the test set with the best hyperparameters, add --final to the command line.
    Uou can also run the final evaluation in a separate invocation, e.g. after tuning is complete:
    python tune.py --model atom_jepa --task regression --trials 0 --epochs 20 --final

    Give the study a name with --name. You can combine studies later with the combine.py script.
    Very usefiull for running multiple studies in parallel on a cluster to explore more "ground".
"""
import argparse
import json
from pathlib import Path

from hydra import compose, initialize
import optuna
from optuna.storages import RDBStorage
try:  # Optuna >= 4.9
    from optuna.storages import RetryHeartbeatStaleTrialCallback as Retry
    RETRY = {'heartbeat_stale_trial_callback': Retry(max_retry=1)}
except ImportError:
    from optuna.storages import RetryFailedTrialCallback as Retry
    RETRY = {'failed_trial_callback': Retry(max_retry=1)}

# The previous main of finetune. But it now has on_epoch as an input for reporting validation scores to Optuna
from finetune import run

p = argparse.ArgumentParser()
p.add_argument('--model', required=True, choices=['atom_jepa', 'atom_jepa_bio', 'morgan_mlp', 'rdkit_mlp', 'morgan_rdkit_mlp'])
p.add_argument('--task', required=True, choices=['regression', 'classification'])
p.add_argument('--trials', type=int, default=50, help='Trials to run in THIS invocation')
p.add_argument('--epochs', type=int, default=20)
p.add_argument('--sampler-seed', type=int, help='Seed for the Optuna sampler. Random/unseeded when not specified')
p.add_argument('--device', default='cuda')
p.add_argument('--final', action='store_true', help='Use the hyperparameters with the highest validation score on the test set for a final evaluation.')
p.add_argument('--eval-conformers', type=int, choices=[1, 5], default=1)
p.add_argument('--name', default=None, help='Optional name for the study. If not specified, a name is generated from the task, model, and epochs.')
p.add_argument("--patience", type=int, default=10, help="Patience for early stopping. 0 disables early stopping.")
p.add_argument('--focused-jepa', action='store_true', help='Focus search space for JEPA fine tuning.')
p.add_argument('--precision', choices=['bf16', 'fp32', 'auto'], help='Override Atom-JEPA precision.')
p.add_argument('--timeout-hours', type=float)

args = p.parse_args()
is_jepa = args.model in ('atom_jepa', 'atom_jepa_bio')
if args.focused_jepa and (not is_jepa or args.task != 'classification'):
    p.error('focused-jepa requires an Atom-JEPA model and the classification task')
if args.precision is not None and not is_jepa:
    p.error('precision is only supported for Atom-JEPA')

if args.name:
    name = args.name
else:
    name = f'{args.task}_{args.model}_e{args.epochs}'
    if args.focused_jepa:
        name += '_focused'

out = Path('runs/optuna')

out.mkdir(parents=True, exist_ok=True)
initialize(config_path='conf', version_base='1.3')

storage = RDBStorage(f'sqlite:///{out / name}.db', heartbeat_interval=60, grace_period=300, **RETRY)


def make_cfg(trial, evaluate_test=False):
    readout = trial.suggest_categorical('readout', ['mlp']) # We have decided to only use mlp and not linear
    cfg = compose('config', overrides=[f'model={args.model}', f'task={args.task}',
                                       f'readout={readout}', f'train.epochs={args.epochs}',
                                       f'device={args.device}', f'train.patience={args.patience}',
                                       'seed=42'])
    cfg.evaluate_test = evaluate_test

    # morgan fingerprints have a few parameters to tune
    if 'morgan' in cfg.model.get('featurizers', []):
        cfg.model.morgan.radius = trial.suggest_categorical('morgan_radius', [0,1,2,3]) # Per atom neighbourhood radius (how many bonds out to include in the fingerprint)
        cfg.model.morgan.n_bits = trial.suggest_categorical('morgan_n_bits', [128, 256, 512, 1024, 2048]) # length of hash encodings from neighbourhood. Effectively the same as onehot encoding but with hashes
        cfg.model.morgan.use_counts = trial.suggest_categorical('morgan_use_counts', [True, False]) # count vs existence (e.g. if there are 3 Carbon in neighbourhood, its either 3 or 1 in the encoding)

    # MLP options exist only when the MLP readout is chosen. (the alternative is a linear readout, which has no hyperparameters to tune)
    if readout == 'mlp' and not args.focused_jepa:
        cfg.readout.hidden_dim = trial.suggest_int('hidden_dim', 256, 2048)
        cfg.readout.num_layers = trial.suggest_categorical('num_layers', [1,2,3,4,5])
        cfg.readout.dropout = trial.suggest_float('dropout', 0.3, 0.9)

    if is_jepa:
        if args.precision is not None:
            cfg.model.precision = args.precision
        cfg.model.eval_conformers = args.eval_conformers
        if args.focused_jepa:
            cfg.model.freeze_encoder_epochs = trial.suggest_categorical(
                'freeze_encoder_epochs', [epochs for epochs in (0, 2, 5) if epochs < args.epochs])
            cfg.model.train_conformers = trial.suggest_categorical('train_conformers', [1, 2, 3])
            cfg.model.encoder_lr = trial.suggest_float('encoder_lr', 3e-6, 3e-5, log=True)
            cfg.model.readout_lr = trial.suggest_float('readout_lr', 3e-4, 3e-3, log=True)
            cfg.readout.dropout = trial.suggest_float('dropout', 0.05, 0.4)
            cfg.train.weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
            return cfg

        # Atom-JEPA has a separate encoder learning rate, while the readout is always trained with the readout_lr.
        cfg.model.encoder_lr = trial.suggest_float('encoder_lr', 1e-7, 1e-4, log=True)
        cfg.model.freeze_encoder = False # For now..
        cfg.model.freeze_encoder_epochs = trial.suggest_int('freeze_encoder_epochs', 0, min(10, args.epochs - 1)) # Frozen warmup before joint training, 0 = disabled
        # For Atom-JEPA, we can also tune train and eval conformer counts.
        cfg.model.train_conformers = trial.suggest_categorical('train_conformers', [1,2,3,4,5])

    # Batch size, readout learning rate, gradient clip, and weight decay are always tuned.
    sizes = [2, 16] if is_jepa else [8, 64]
    cfg.train.batch_size = trial.suggest_int('batch_size', sizes[0], sizes[1])
    cfg.train.grad_clip = trial.suggest_float('grad_clip', 0.1, 100.0, log=True)
    cfg.model.readout_lr = trial.suggest_float('readout_lr', 1e-6, 1e-1, log=True)
    cfg.train.weight_decay = trial.suggest_float('weight_decay', 1e-7, 1e-0, log=True)

    return cfg


def objective(trial):
    # Define a callback to report the validation score to Optuna after each epoch.
    def on_epoch(epoch, score):
        trial.report(score, epoch)
        # Trial numbers are unique across jobs, so concurrent workers never share an output directory.
    return run(make_cfg(trial), out / name / f'trial_{trial.number:04d}',
            on_epoch=on_epoch)


# Defines which hyperparameter optimizer to use, if we should maximize or minimize the score, and hwhere to save/load the study.
study = optuna.create_study(
    study_name=name,
    direction='minimize' if args.task == 'regression' else 'maximize',
    storage=storage, load_if_exists=True,
    sampler=optuna.samplers.TPESampler(seed=args.sampler_seed, n_startup_trials=6 if args.focused_jepa else 10))

# Diverged runs become failed trials. Reclaim Python objects between trials.
timeout = args.timeout_hours * 3600 if args.timeout_hours is not None else None
study.optimize(objective, n_trials=args.trials, timeout=timeout,
               catch=(RuntimeError,), gc_after_trial=True)

done = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
if args.trials and not done:
    raise SystemExit('No trial completed. Check the training log before resuming.')

# Use the best trial to run a final evaluation on the test set
if args.final:
    best = study.best_trial
    cfg = make_cfg(optuna.trial.FixedTrial(best.params), evaluate_test=True)
    run(cfg, out / name / f'final_trial_{best.number:03d}')

print(f'{len(study.trials)} trials in study, {len(done)} completed')
if done:
    print('Best value:', study.best_value)
    print('Best params:', json.dumps(study.best_params, indent=2))
if len(done) >= 2:
    importances = optuna.importance.get_param_importances(study)
    (out / f'{name}_importances.json').write_text(json.dumps(importances, indent=2))
    print('Parameter importance:', json.dumps(importances, indent=2))
