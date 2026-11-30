#!/usr/bin/env bash
#SBATCH --job-name=band-inputs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --nodelist=node03
#SBATCH --output=band-inputs-%j.log
set -euo pipefail
cd /home/juha/src/lfm_meteor
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/opt/soft/anaconda3/bin/conda run --no-capture-output -n base python -u campaign_20261117/export_band_inputs.py \
  --output /gpfs/pub/data_other/juha/20261117_tristatic/altitude_band_inputs.h5
