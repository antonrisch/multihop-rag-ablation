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

echo "Starting ragA1 & ragA2 experiments at $(date)" | tee ${ZONE_LOGS}/rag_a1_a2.log

# step 4: run Ranker A with Llama-2 and Llama-3
echo "running ragA1 (Ranker A + Llama-2-7b-chat-hf)..." | tee -a ${ZONE_LOGS}/rag_a1_a2.log
python production/ragA1.py 2>&1 | tee ${ZONE_LOGS}/ragA1.log
echo "ragA1 done at $(date)" | tee -a ${ZONE_LOGS}/rag_a1_a2.log

echo "running ragA2 (Ranker A + Meta-Llama-3-8B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_a1_a2.log
python production/ragA2.py 2>&1 | tee ${ZONE_LOGS}/ragA2.log
echo "ragA2 done at $(date)" | tee -a ${ZONE_LOGS}/rag_a1_a2.log

echo "ragA1 & ragA2 experiments done at $(date)" | tee -a ${ZONE_LOGS}/rag_a1_a2.log

