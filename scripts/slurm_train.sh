#!/usr/bin/zsh
############################################################
### Slurm flags
############################################################

#SBATCH --partition=c23g            # request partition with GPU nodes
#SBATCH --nodes=1                   # request desired number of nodes
#SBATCH --ntasks-per-node=1         # request desired number of processes (or MPI tasks)

#SBATCH --cpus-per-task=24          # request desired number of CPU cores or threads per process (default: 1)
                                    # Note: available main memory is also scaling with
                                    #       number of cores if not specified otherwise
                                    # Note: On CLAIX-2023 each GPU can be used with 24 cores

#SBATCH --gres=gpu:1                # specify desired number of GPUs per node
#SBATCH --time=2:00:00             # max. run time of the job
#SBATCH --job-name=gsod             # set the job name
#SBATCH -A thes2497
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=yi.bu@rwth-aachen.de
#SBATCH --output=stdout_%j.txt      # redirects stdout and stderr to stdout.txt

cd $SLURM_SUBMIT_DIR
source scripts/hpc_env.sh  # modules, compilers, conda env
export WANDB_MODE=offline  # compute nodes have no internet; `wandb sync` from a login node later
export WANDB_DIR=$HPCWORK/wandb
export TMPDIR=$TMP

DATASETS=(${=DATASETS:-room_texture})
BASE=$HPCWORK/runs/$SLURM_JOB_ID
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / ${#DATASETS} ))

typeset -A PID
for d in $DATASETS; do
    mkdir -p $BASE/$d
    python -u train.py --dataset $d --out $BASE/$d "$@" > $BASE/$d/train.log 2>&1 &
    PID[$d]=$!
    echo "started $d -> $BASE/$d"
done

FAIL=0
for d in $DATASETS; do
    if wait ${PID[$d]}; then
        echo "$d: training done, exporting"
        python -m gsod.eval.export --dataset $d --checkpoint $BASE/$d --scenes 5 \
            >> $BASE/$d/train.log 2>&1 || { echo "$d: export FAILED"; FAIL=1; }
    else
        echo "$d: training FAILED (see $BASE/$d/train.log)"; FAIL=1
    fi
done
exit $FAIL
