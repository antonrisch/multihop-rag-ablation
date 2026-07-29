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

echo "Starting RAG staging tests at $(date)" | tee ${ZONE_LOGS}/rag_staging.log
echo "Testing all 4 LLMs to verify response parsing" | tee -a ${ZONE_LOGS}/rag_staging.log

# step 5: test all 4 LLMs to verify response parsing
echo "running ragA1 (Llama-2-7b-chat-hf)..." | tee -a ${ZONE_LOGS}/rag_staging.log
python production/ragA1.py 2>&1 | tee ${ZONE_LOGS}/ragA1_test.log
echo "ragA1 done at $(date)" | tee -a ${ZONE_LOGS}/rag_staging.log

echo "running ragA2 (Meta-Llama-3-8B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_staging.log
python production/ragA2.py 2>&1 | tee ${ZONE_LOGS}/ragA2_test.log
echo "ragA2 done at $(date)" | tee -a ${ZONE_LOGS}/rag_staging.log

echo "running ragA3 (Mistral-7B-Instruct-v0.3)..." | tee -a ${ZONE_LOGS}/rag_staging.log
python production/ragA3.py 2>&1 | tee ${ZONE_LOGS}/ragA3_test.log
echo "ragA3 done at $(date)" | tee -a ${ZONE_LOGS}/rag_staging.log

echo "running ragA4 (Qwen2-7B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_staging.log
python production/ragA4.py 2>&1 | tee ${ZONE_LOGS}/ragA4_test.log
echo "ragA4 done at $(date)" | tee -a ${ZONE_LOGS}/rag_staging.log

echo "all LLM staging tests done at $(date)" | tee -a ${ZONE_LOGS}/rag_staging.log

