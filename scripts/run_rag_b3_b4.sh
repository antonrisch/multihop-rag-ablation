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

echo "Starting ragB3 & ragB4 experiments at $(date)" | tee ${ZONE_LOGS}/rag_b3_b4.log

# step 4: run Ranker B with Mistral and Qwen2
echo "running ragB3 (Ranker B + Mistral-7B-Instruct-v0.3)..." | tee -a ${ZONE_LOGS}/rag_b3_b4.log
python production/ragB3.py 2>&1 | tee ${ZONE_LOGS}/ragB3.log
echo "ragB3 done at $(date)" | tee -a ${ZONE_LOGS}/rag_b3_b4.log

echo "running ragB4 (Ranker B + Qwen2-7B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_b3_b4.log
python production/ragB4.py 2>&1 | tee ${ZONE_LOGS}/ragB4.log
echo "ragB4 done at $(date)" | tee -a ${ZONE_LOGS}/rag_b3_b4.log

echo "ragB3 & ragB4 experiments done at $(date)" | tee -a ${ZONE_LOGS}/rag_b3_b4.log

