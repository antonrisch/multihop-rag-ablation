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

echo "Starting all RAG experiments at $(date)" | tee ${ZONE_LOGS}/rag_main.log

# step 4: run Ranker A with 4 LLMs
echo "running ragA1 (Ranker A + Llama-2-7b-chat-hf)..." | tee -a ${ZONE_LOGS}/rag_main.log
python production/ragA1.py 2>&1 | tee ${ZONE_LOGS}/ragA1.log
echo "ragA1 done at $(date)" | tee -a ${ZONE_LOGS}/rag_main.log

echo "running ragA2 (Ranker A + Meta-Llama-3-8B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_main.log
python production/ragA2.py 2>&1 | tee ${ZONE_LOGS}/ragA2.log
echo "ragA2 done at $(date)" | tee -a ${ZONE_LOGS}/rag_main.log

echo "running ragA3 (Ranker A + Mistral-7B-Instruct-v0.3)..." | tee -a ${ZONE_LOGS}/rag_main.log
python production/ragA3.py 2>&1 | tee ${ZONE_LOGS}/ragA3.log
echo "ragA3 done at $(date)" | tee -a ${ZONE_LOGS}/rag_main.log

echo "running ragA4 (Ranker A + Qwen2-7B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_main.log
python production/ragA4.py 2>&1 | tee ${ZONE_LOGS}/ragA4.log
echo "ragA4 done at $(date)" | tee -a ${ZONE_LOGS}/rag_main.log

# step 5: run Ranker B with 4 LLMs
echo "running ragB1 (Ranker B + Llama-2-7b-chat-hf)..." | tee -a ${ZONE_LOGS}/rag_main.log
python production/ragB1.py 2>&1 | tee ${ZONE_LOGS}/ragB1.log
echo "ragB1 done at $(date)" | tee -a ${ZONE_LOGS}/rag_main.log

echo "running ragB2 (Ranker B + Meta-Llama-3-8B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_main.log
python production/ragB2.py 2>&1 | tee ${ZONE_LOGS}/ragB2.log
echo "ragB2 done at $(date)" | tee -a ${ZONE_LOGS}/rag_main.log

echo "running ragB3 (Ranker B + Mistral-7B-Instruct-v0.3)..." | tee -a ${ZONE_LOGS}/rag_main.log
python production/ragB3.py 2>&1 | tee ${ZONE_LOGS}/ragB3.log
echo "ragB3 done at $(date)" | tee -a ${ZONE_LOGS}/rag_main.log

echo "running ragB4 (Ranker B + Qwen2-7B-Instruct)..." | tee -a ${ZONE_LOGS}/rag_main.log
python production/ragB4.py 2>&1 | tee ${ZONE_LOGS}/ragB4.log
echo "ragB4 done at $(date)" | tee -a ${ZONE_LOGS}/rag_main.log

echo "all RAG experiments done at $(date)" | tee -a ${ZONE_LOGS}/rag_main.log