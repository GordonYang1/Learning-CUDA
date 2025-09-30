#!/bin/bash
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH -t 08:00:00
#SBATCH -J cuda-unique
#SBATCH -o log.%j.out
#SBATCH -e log.%j.err

module load cuda/12.9   

INPUT="/nvme/features.bin"
OUT="/nvme/unique.bin"
TMPDIR="/nvme/shards"
mkdir -p "$TMPDIR"

srun --mpi=none ./dedup \
  --input "$INPUT" \
  --output "$OUT" \
  --tmp "$TMPDIR" \
  --gpus 0,1,2,3,4,5,6,7 \
  --mem-frac 0.75 \
  --target-shard-gb 30 \
  --min-buckets 4096
