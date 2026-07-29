#!/bin/bash
# evaluate all 4 retrieval models with full metrics

cd "$(dirname "$0")/.."

echo "evaluating all retrieval models, started at: $(date)"

# create output directory if needed
mkdir -p logs/retrieval_runs

# evaluate each ranker
for ranker in rankerA rankerB rankerC rankerD; do
    echo "evaluating $ranker..."
    python3 evaluate_stage_1.py output/${ranker}.json data/rag.json
    echo ""
done

echo "all retrieval evaluations completed at: $(date)"

