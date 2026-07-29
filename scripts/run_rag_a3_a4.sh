#!/usr/bin/env bash

# Fix default conda environment to NLPA2
source /${CONDA_ROOT:-/opt/conda}/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-rag}"
export PATH=/${CONDA_PREFIX:-$CONDA_ROOT/envs/${CONDA_ENV:-rag}}/bin:$PATH

# step 2: set working directory
WORKING_DIR="${WORKING_DIR:-$PWD}"
cd ${WORKING_DIR}

# step 3: save logs to zone directory 
ZONE_LOGS="${ZONE_LOGS:-./logs}"
mkdir -p ${ZONE_LOGS}
mkdir -p output

echo "Starting ragA3 & ragA4 experiments at $(date)" | tee ${ZONE_LOGS}/rag_a3_a4.log

# step 4: run Ranker A with Mistral and Qwen2
echo "running ragA3 (Ranker A + Mistral-7B-Instruct-v0.3)..." | tee -a ${ZONE_LOGS}/rag_a3_a4.log
python production/ragA3.py 2>&1 | tee ${ZONE_LOGS}/ragA3.log
echo "ragA3 done at $(date)" | tee -a ${ZONE_LOGS}/rag_a3_a4.log

echo "running ragA4 (Ranker A + Qwen2-7B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_a3_a4.log
python production/ragA4.py 2>&1 | tee ${ZONE_LOGS}/ragA4.log
echo "ragA4 done at $(date)" | tee -a ${ZONE_LOGS}/rag_a3_a4.log

echo "ragA3 & ragA4 experiments done at $(date)" | tee -a ${ZONE_LOGS}/rag_a3_a4.log

