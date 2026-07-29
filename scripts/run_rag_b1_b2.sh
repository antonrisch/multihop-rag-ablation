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

echo "Starting ragB1 & ragB2 experiments at $(date)" | tee ${ZONE_LOGS}/rag_b1_b2.log

# step 4: run Ranker B with Llama-2 and Llama-3
echo "running ragB1 (Ranker B + Llama-2-7b-chat-hf)..." | tee -a ${ZONE_LOGS}/rag_b1_b2.log
python production/ragB1.py 2>&1 | tee ${ZONE_LOGS}/ragB1.log
echo "ragB1 done at $(date)" | tee -a ${ZONE_LOGS}/rag_b1_b2.log

echo "running ragB2 (Ranker B + Meta-Llama-3-8B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_b1_b2.log
python production/ragB2.py 2>&1 | tee ${ZONE_LOGS}/ragB2.log
echo "ragB2 done at $(date)" | tee -a ${ZONE_LOGS}/rag_b1_b2.log

echo "ragB1 & ragB2 experiments done at $(date)" | tee -a ${ZONE_LOGS}/rag_b1_b2.log

