#!/usr/bin/env python3
# automated failure analysis with random sampling

import json
import random
import re

# set random seed for reproducibility
random.seed(42)

print("failure analysis: query-level comparison")

# load gold data
with open('data/rag.json', 'r') as f:
    rag_data = json.load(f)

# create query lookup
query_gold = {item['query']: item['answer'] for item in rag_data}

# load rag outputs
rag_outputs = {}
for rag_id in ['ragA1', 'ragA2', 'ragA3', 'ragA4', 'ragB1', 'ragB2', 'ragB3', 'ragB4']:
    with open(f'output/{rag_id}.json', 'r') as f:
        data = json.load(f)
    rag_outputs[rag_id] = {item['query']: item['model_answer'] for item in data}

# helper function to check if answer is correct (simple word overlap)
def is_correct(pred, gold):
    pred_clean = re.sub(r'[^a-z0-9\s]', '', pred.lower())
    gold_clean = re.sub(r'[^a-z0-9\s]', '', gold.lower())
    # check for overlap of words
    pred_words = set(pred_clean.split())
    gold_words = set(gold_clean.split())
    return len(pred_words.intersection(gold_words)) > 0

# analysis 1: ranker b >> ranker a
print("\nqueries where ranker b outperforms ranker a:")

ranker_diffs = []
for query in query_gold:
    gold = query_gold[query]
    
    # average performance for ranker a (across all llms)
    a_correct = sum([is_correct(rag_outputs[f'ragA{i}'][query], gold) for i in range(1, 5)]) / 4
    
    # average performance for ranker b
    b_correct = sum([is_correct(rag_outputs[f'ragB{i}'][query], gold) for i in range(1, 5)]) / 4
    
    diff = b_correct - a_correct
    if diff > 0:  # ranker b better
        ranker_diffs.append((query, diff, gold))

# sample 10 queries where ranker b >> ranker a
ranker_diffs.sort(key=lambda x: x[1], reverse=True)
sample_b_better = random.sample(ranker_diffs[:50], min(10, len(ranker_diffs)))

for i, (query, diff, gold) in enumerate(sample_b_better, 1):
    print(f"example {i}:")
    print(f"  query: {query[:100]}...")
    print(f"  gold answer: {gold}")
    print(f"  ranker a avg correct: {1-diff:.2f}")
    print(f"  ranker b avg correct: {1:.2f}")
    # show one example from each
    print(f"  ragA1 output: {rag_outputs['ragA1'][query][:80]}")
    print(f"  ragB1 output: {rag_outputs['ragB1'][query][:80]}")
    print()

# analysis 2: ranker a >> ranker b
print("\nqueries where ranker a outperforms ranker b:")

a_better_diffs = [(q, -d, g) for q, d, g in ranker_diffs if d < 0]
a_better_diffs.sort(key=lambda x: x[1], reverse=True)
sample_a_better = random.sample(a_better_diffs[:50] if len(a_better_diffs) > 50 else a_better_diffs, 
                                min(10, len(a_better_diffs)))

for i, (query, diff, gold) in enumerate(sample_a_better, 1):
    print(f"example {i}:")
    print(f"  query: {query[:100]}...")
    print(f"  gold answer: {gold}")
    print(f"  ranker a output: {rag_outputs['ragA1'][query][:80]}")
    print(f"  ranker b output: {rag_outputs['ragB1'][query][:80]}")
    print()

# analysis 3: llm differences
print("\nqueries with largest llm disagreement:")

llm_disagreements = []
for query in query_gold:
    gold = query_gold[query]
    
    # check how llms disagree on same retriever
    a_preds = [rag_outputs[f'ragA{i}'][query] for i in range(1, 5)]
    b_preds = [rag_outputs[f'ragB{i}'][query] for i in range(1, 5)]
    
    # count unique predictions
    unique_a = len(set(a_preds))
    unique_b = len(set(b_preds))
    
    if unique_a >= 3 or unique_b >= 3:  # significant disagreement
        llm_disagreements.append((query, gold, a_preds, b_preds))

sample_disagreements = random.sample(llm_disagreements, min(10, len(llm_disagreements)))

for i, (query, gold, a_preds, b_preds) in enumerate(sample_disagreements, 1):
    print(f"example {i}:")
    print(f"  query: {query[:100]}...")
    print(f"  gold answer: {gold}")
    print(f"  ranker a predictions:")
    for j, pred in enumerate(a_preds, 1):
        print(f"    llm{j}: {pred[:60]}")
    print(f"  ranker b predictions:")
    for j, pred in enumerate(b_preds, 1):
        print(f"    llm{j}: {pred[:60]}")
    print()

# analysis 4: insufficient information handling
print("\ninsufficient information handling:")

insufficient_queries = [item for item in rag_data if 'insufficient' in item['answer'].lower()]
print(f"total queries with insufficient information: {len(insufficient_queries)}")

# sample some
sample_insufficient = random.sample(insufficient_queries, min(10, len(insufficient_queries)))

correct_insufficient = {rag_id: 0 for rag_id in rag_outputs}
incorrect_insufficient = {rag_id: 0 for rag_id in rag_outputs}

for item in insufficient_queries:
    query = item['query']
    for rag_id in rag_outputs:
        pred = rag_outputs[rag_id][query].lower()
        if 'insufficient' in pred:
            correct_insufficient[rag_id] += 1
        else:
            incorrect_insufficient[rag_id] += 1

print("\ninsufficient information accuracy by system:")
for rag_id in sorted(rag_outputs.keys()):
    total = len(insufficient_queries)
    correct = correct_insufficient[rag_id]
    accuracy = correct / total if total > 0 else 0
    print(f"  {rag_id}: {correct}/{total} = {accuracy:.3f}")

print("\nexample queries:")
for i, item in enumerate(sample_insufficient[:5], 1):
    query = item['query']
    print(f"\nexample {i}:")
    print(f"  query: {query[:100]}...")
    print(f"  gold: {item['answer']}")
    print(f"  ragA1: {rag_outputs['ragA1'][query][:80]}")
    print(f"  ragB1: {rag_outputs['ragB1'][query][:80]}")

print("\nfailure analysis done")

