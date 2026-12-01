module purge
module load GCC/13.3.0 CUDA/12.4.0
export CC=gcc CXX=g++
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export TORCH_HOME=$HPCWORK/cache/torch
export HF_HOME=$HPCWORK/cache/huggingface
source $HOME/miniforge3/bin/activate gsod
