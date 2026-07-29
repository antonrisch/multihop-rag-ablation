#!/bin/bash
# evaluate all 8 rag outputs and extract precision, recall, f1 metrics

cd "$(dirname "$0")/.."

echo "Evaluating All RAG Outputs, started at: $(date)"

# create output directory if needed
mkdir -p logs/rag_production

# evaluate each rag output
for model in ragA1 ragA2 ragA3 ragA4 ragB1 ragB2 ragB3 ragB4; do
    echo "evaluating $model..."
    python3 evaluate_rag.py output/${model}.json data/rag.json > logs/rag_production/${model}_eval.txt 2>&1
    
    # extract key metrics from output
    if [ -f logs/rag_production/${model}_eval.txt ]; then
        echo "results for $model:"
        grep -E "Precision|Recall|F1" logs/rag_production/${model}_eval.txt | head -3
        echo ""
    fi
done

echo "all RAG evaluations complete"
echo "completed at: $(date)"
echo "results saved to: logs/rag_production/ragX_eval.txt"

