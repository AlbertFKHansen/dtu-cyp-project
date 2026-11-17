#!/bin/bash
#BSUB -q gpuv100
#BSUB -J cyp_tune
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 08:00
#BSUB -o outputs/tune_%J.out
#BSUB -e outputs/tune_%J.err
set -euo pipefail

# Choose the model, task and budget at submission (LSF only passes variables given with -env):
#   bsub -env "MODEL=morgan_rdkit_mlp, TASK=classification, TRIALS=100" < tune.sh
# MODEL: atom_jepa | morgan_mlp | rdkit_mlp | morgan_rdkit_mlp   (LightGBM is not supported by tune.py)
# TASK: regression | classification
# TRIALS: trials to run in THIS job (default 50). Submitting the same MODEL/TASK/EPOCHS again
#         continues the same study and extends the study where it left off.
# EPOCHS: epochs per trial (default 20). This will be included in the study name as "e20".
# EXTRA: extra tune.py arguments, e.g. EXTRA="--sampler-seed 1". There is also --final (for using the best trial on the test split) ,and --device cuda|cpu.
MODEL="${MODEL:-atom_jepa}"
TASK="${TASK:-regression}"
TRIALS="${TRIALS:-50}"
EPOCHS="${EPOCHS:-20}"
EXTRA="${EXTRA:-}"

# Submit from the starter directory. Set up this venv BEFORE submitting.
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
# Keep Hugging Face cache consistent with the pre-download command in README.
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
case "$MODEL" in atom_jepa | morgan_mlp | rdkit_mlp | morgan_rdkit_mlp) ;; *)
    echo "Unknown or unsupported MODEL=$MODEL" >&2
    exit 2
    ;;
esac
case "$TASK" in regression | classification) ;; *)
    echo "Invalid TASK=$TASK" >&2
    exit 2
    ;;
esac
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"; print(torch.__version__, torch.version.cuda)'

# Data must be prepared first with: bsub < prepare_data.sh
for f in train val test; do
    [[ -f "data/$TASK/$f.csv" ]] || {
        echo "Missing data/$TASK/$f.csv; run prepare_data.sh first" >&2
        exit 2
    }
done
# The study is saved in runs/optuna/<task>_<model>_e<epochs>.db; trials go to runs/optuna/<study>/trial_XXXX/.
python -u tune.py --model "$MODEL" --task "$TASK" --trials "$TRIALS" --epochs "$EPOCHS" $EXTRA
