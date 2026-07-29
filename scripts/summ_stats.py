#!/usr/bin/env python3
# compile all metrics into structured summary statistics

import json
import numpy as np
import re
from evaluate_stage_1 import calculate_metrics

import datetime

# helper function to extract title from retrieval text


def extract_title(text):
    match = re.search(r'title:\s*(.+?)(?:\n|$)', text)
    return match.group(1) if match else text[:50]


print(
    f"summary statistics for all experiments, started at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# stage 1: retrieval metrics
print("\nextracting retrieval metrics...")

with open('data/rag.json', 'r') as f:
    rag_data = json.load(f)

gold_lists = []
for item in rag_data:
    gold_lists.append([doc['title'] for doc in item['evidence_list']])

rankers = ['rankerA', 'rankerB', 'rankerC', 'rankerD']
ranker_names = ['llm-embedder', 'bge-base-en-v1.5',
                'all-MiniLM-L6-v2', 'gte-base']

retrieval_results = {}
for ranker, name in zip(rankers, ranker_names):
    with open(f'output/{ranker}.json', 'r') as f:
        data = json.load(f)

    retrieved_lists = []
    for item in data:
        retrieved_lists.append([extract_title(doc['text'])
                               for doc in item['retrieval_list'][:10]])

    hits10, hits4, map10, mrr10 = calculate_metrics(
        retrieved_lists, gold_lists)
    retrieval_results[name] = {
        'hits@10': hits10,
        'hits@4': hits4,
        'map@10': map10,
        'mrr@10': mrr10
    }

# print retrieval table
print(f"{'Model':<25} {'Hits@4':<10} {'Hits@10':<10} {'MAP@10':<10} {'MRR@10':<10}")
print("-" * 65)
for name, metrics in retrieval_results.items():
    print(
        f"{name:<25} {metrics['hits@4']:<10.4f} {metrics['hits@10']:<10.4f} {metrics['map@10']:<10.4f} {metrics['mrr@10']:<10.4f}")

# retrieval statistics
hits10_vals = [m['hits@10'] for m in retrieval_results.values()]
print(f"\nretrieval statistics:")
print(
    f"  mean hits@10: {np.mean(hits10_vals):.4f} ± {np.std(hits10_vals):.4f}")
print(f"  range: [{np.min(hits10_vals):.4f}, {np.max(hits10_vals):.4f}]")

# stage 2: rag performance
print("\nextracting rag performance metrics...")


def extract_metrics_from_eval(filepath):
    # extract precision, recall, f1 from evaluation output
    try:
        with open(filepath, 'r') as f:
            content = f.read()

        metrics = {}
        # look for overall metrics section
        overall_match = re.search(
            r'Overall Metrics:(.*?)(?:\n\n|\Z)', content, re.DOTALL)
        if overall_match:
            overall_section = overall_match.group(1)
            # extract precision
            prec_match = re.search(r'Precision:\s*([0-9.]+)', overall_section)
            if prec_match:
                metrics['precision'] = float(prec_match.group(1))
            # extract recall
            rec_match = re.search(r'Recall:\s*([0-9.]+)', overall_section)
            if rec_match:
                metrics['recall'] = float(rec_match.group(1))
            # extract f1
            f1_match = re.search(r'F1 Score:\s*([0-9.]+)', overall_section)
            if f1_match:
                metrics['f1'] = float(f1_match.group(1))

        return metrics
    except Exception as e:
        print(f"error reading {filepath}: {e}")
        return {}


rag_systems = {
    'ragA1': 'Ranker A + Llama-2-7B',
    'ragA2': 'Ranker A + Llama-3-8B',
    'ragA3': 'Ranker A + Mistral-7B',
    'ragA4': 'Ranker A + Qwen2-7B',
    'ragB1': 'Ranker B + Llama-2-7B',
    'ragB2': 'Ranker B + Llama-3-8B',
    'ragB3': 'Ranker B + Mistral-7B',
    'ragB4': 'Ranker B + Qwen2-7B',
}

rag_results = {}
for rag_id, description in rag_systems.items():
    eval_file = f'logs/rag_production/{rag_id}_eval.txt'
    metrics = extract_metrics_from_eval(eval_file)
    rag_results[description] = metrics

# print RAG table
print(f"{'System':<35} {'Precision':<12} {'Recall':<12} {'F1':<12}")
print("-" * 71)
for system, metrics in rag_results.items():
    prec = metrics.get('precision', 0.0)
    rec = metrics.get('recall', 0.0)
    f1 = metrics.get('f1', 0.0)
    print(f"{system:<35} {prec:<12.4f} {rec:<12.4f} {f1:<12.4f}")

# rag statistics
f1_vals = [m.get('f1', 0.0) for m in rag_results.values()]
print(f"\nrag summary:")
print(f"  mean f1: {np.mean(f1_vals):.4f} ± {np.std(f1_vals):.4f}")
print(f"  range: [{np.min(f1_vals):.4f}, {np.max(f1_vals):.4f}]")

# compare by retriever
ranker_a_f1 = [rag_results[k].get('f1', 0.0)
               for k in rag_results if 'Ranker A' in k]
ranker_b_f1 = [rag_results[k].get('f1', 0.0)
               for k in rag_results if 'Ranker B' in k]
print(f"\nretriever comparison:")
print(f"  ranker a avg f1: {np.mean(ranker_a_f1):.4f}")
print(f"  ranker b avg f1: {np.mean(ranker_b_f1):.4f}")
if np.mean(ranker_a_f1) > 0:
    improvement = ((np.mean(ranker_b_f1) - np.mean(ranker_a_f1)
                    ) / np.mean(ranker_a_f1) * 100)
    print(f"  improvement: {improvement:.2f}%")
else:
    print(f"  improvement: n/a")

# compare by llm
print(f"\nllm comparison:")
for llm in ['Llama-2-7B', 'Llama-3-8B', 'Mistral-7B', 'Qwen2-7B']:
    llm_f1 = [rag_results[k].get('f1', 0.0) for k in rag_results if llm in k]
    print(f"  {llm:<15} avg f1: {np.mean(llm_f1):.4f}")

print("\nsummary statistics complete")
