#!/usr/bin/env bash

# Check RAG model answers and save to logs
LOGS_DIR="logs"
mkdir -p ${LOGS_DIR}

echo "Checking RAG model answers..."

# Function to check and save answers
check_model() {
    local model_file=$1
    local model_name=$2
    local log_file="${LOGS_DIR}/${model_name}_answers.txt"
    
    if [ ! -f "$model_file" ]; then
        echo "WARNING: $model_file not found, skipping..." | tee -a ${LOGS_DIR}/check_summary.log
        return
    fi
    
    echo "Checking $model_name" | tee -a ${LOGS_DIR}/check_summary.log
    echo "$model_name Answer Check" > $log_file
    echo "Generated at: $(date)" >> $log_file
    echo "" >> $log_file
    
    # Use Python to parse JSON and format output
    python3 << EOF >> $log_file
import json

with open('$model_file') as f:
    data = json.load(f)

correct = 0
total = len(data)

for i, item in enumerate(data, 1):
    model_ans = item['model_answer']
    gold_ans = item['gold_answer']
    query = item['query']
    
    match = model_ans.strip().lower() == gold_ans.strip().lower()
    if match:
        correct += 1
    
    status = "✓ CORRECT" if match else "✗ WRONG"
    
    print(f"Query {i}: {query}")
    print(f"  {status}")
    print(f"  Model: '{model_ans}'")
    print(f"  Gold:  '{gold_ans}'")
    
    # Warning for long answers (parsing issues)
    if len(model_ans) > 100:
        print(f"  ⚠️  WARNING: Answer too long ({len(model_ans)} chars) - possible parsing error!")
    
    print()

accuracy = (correct / total * 100) if total > 0 else 0
print(f"=" * 60)
print(f"SUMMARY: {correct}/{total} correct ({accuracy:.1f}%)")
print(f"=" * 60)
EOF
    
    echo "$model_name done" | tee -a ${LOGS_DIR}/check_summary.log
}

# Clear summary log
echo "RAG Answer Check Summary" > ${LOGS_DIR}/check_summary.log
echo "Generated at: $(date)" >> ${LOGS_DIR}/check_summary.log
echo "" >> ${LOGS_DIR}/check_summary.log

# Check all models
check_model "output/ragA1.json" "ragA1"
check_model "output/ragA2.json" "ragA2"
check_model "output/ragA3.json" "ragA3"
check_model "output/ragA4.json" "ragA4"
check_model "output/ragB1.json" "ragB1"
check_model "output/ragB2.json" "ragB2"
check_model "output/ragB3.json" "ragB3"
check_model "output/ragB4.json" "ragB4"

echo "" | tee -a ${LOGS_DIR}/check_summary.log
echo "All checks complete. Logs saved to ${LOGS_DIR}/" | tee -a ${LOGS_DIR}/check_summary.log
echo "Summary: ${LOGS_DIR}/check_summary.log"

