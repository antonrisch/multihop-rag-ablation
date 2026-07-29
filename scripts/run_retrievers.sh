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

# step 4: verify data directory exists
if [ ! -d "data" ]; then
    echo "ERROR: data directory not found!" | tee ${ZONE_LOGS}/retriever_main.log
    exit 1
fi

echo "Starting all retrievers at $(date)" | tee ${ZONE_LOGS}/retriever_main.log
echo "Data directory: $(ls data/)" | tee -a ${ZONE_LOGS}/retriever_main.log

# step 5: run each retriever with timestamp and logging
echo "running ranker A (BAAI/llm-embedder)..." | tee -a ${ZONE_LOGS}/retriever_main.log
python production/rankerA.py 2>&1 | tee ${ZONE_LOGS}/rankerA.log
echo "ranker A done at $(date)" | tee -a ${ZONE_LOGS}/retriever_main.log

echo "running ranker B (BAAI/bge-base-en-v1.5)..." | tee -a ${ZONE_LOGS}/retriever_main.log
python production/rankerB.py 2>&1 | tee ${ZONE_LOGS}/rankerB.log
echo "ranker B done at $(date)" | tee -a ${ZONE_LOGS}/retriever_main.log

echo "running ranker C (sentence-transformers/all-MiniLM-L6-v2)..." | tee -a ${ZONE_LOGS}/retriever_main.log
python production/rankerC.py 2>&1 | tee ${ZONE_LOGS}/rankerC.log
echo "ranker C done at $(date)" | tee -a ${ZONE_LOGS}/retriever_main.log

echo "running ranker D (thenlper/gte-base)..." | tee -a ${ZONE_LOGS}/retriever_main.log
python production/rankerD.py 2>&1 | tee ${ZONE_LOGS}/rankerD.log
echo "ranker D done at $(date)" | tee -a ${ZONE_LOGS}/retriever_main.log

echo "all retrievers done at $(date)" | tee -a ${ZONE_LOGS}/retriever_main.log