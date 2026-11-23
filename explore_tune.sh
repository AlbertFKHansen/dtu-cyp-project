#BSUB -q gpua100
#BSUB -J explore_tune
#BSUB -n 6
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -M 3GB
##BSUB -R "select[gpu32gb]"
#BSUB -gpu "num=1:mode=shared"
#BSUB -W 16:00
#BSUB -o outputs/explore_tune_%J.out
#BSUB -e outputs/explore_tune_%J.err
set -euo pipefail

MODEL="${MODEL:-atom_jepa}"
TASK="${TASK:-regression}"
TRIALS="${TRIALS:-10}"
EPOCHS="${EPOCHS:-20}"
WORKERS=5

# Submit from the starter directory. Set up this venv BEFORE submitting.
cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"

# 6 cores / 5 workers -> 1 thread each, avoids oversubscription.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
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

# Resource logging (GPU memory/utilisation every 30 s) for sizing future runs.
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
    --format=csv -l 30 >"outputs/gpu_${LSB_JOBID:-local}.csv" &
MON=$!
trap 'kill "$MON" 2>/dev/null || true' EXIT

# Parallel exploration: one process per core, all sharing the GPU.
pids=()
for k in $(seq 1 "$WORKERS"); do
    python -u tune.py --model "$MODEL" --task "$TASK" --trials "$TRIALS" --epochs "$EPOCHS" --name "${TASK}_${MODEL}_explore_${k}" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

python combine.py --pattern "runs/optuna/${TASK}_${MODEL}_explore_*.db" --output "runs/optuna/${TASK}_${MODEL}_all.db"

python tune.py --model "$MODEL" --task "$TASK" --trials "$TRIALS" --epochs "$EPOCHS" --final --name "${TASK}_${MODEL}_all"
