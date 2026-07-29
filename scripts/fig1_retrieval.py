#!/usr/bin/env python3
# generate bar chart comparing 4 retrieval models on hits@10

import os
import json
import matplotlib.pyplot as plt
import numpy as np
import re
from evaluate_stage_1 import calculate_metrics

# helper function to extract title from retrieval text


def extract_title(text):
    match = re.search(r'title:\s*(.+?)(?:\n|$)', text)
    return match.group(1) if match else text[:50]


# load data
with open('data/rag.json', 'r') as f:
    rag_data = json.load(f)

# get gold standard
gold_lists = []
for item in rag_data:
    gold_lists.append([doc['title'] for doc in item['evidence_list']])

# evaluate each ranker
rankers = {
    'Ranker A\n(llm-embedder)': 'output/rankerA.json',
    'Ranker B\n(bge-base)': 'output/rankerB.json',
    'Ranker C\n(MiniLM)': 'output/rankerC.json',
    'Ranker D\n(gte-base)': 'output/rankerD.json'
}

results = {}
for name, filepath in rankers.items():
    with open(filepath, 'r') as f:
        data = json.load(f)

    # get retrieved lists
    retrieved_lists = []
    for item in data:
        retrieved_lists.append([extract_title(doc['text'])
                               for doc in item['retrieval_list'][:10]])

    # calculate metrics
    hits10, hits4, map10, mrr10 = calculate_metrics(
        retrieved_lists, gold_lists)
    results[name] = {
        'hits@10': hits10,
        'hits@4': hits4,
        'map@10': map10,
        'mrr@10': mrr10
    }

    # summary
    print(f"{name.replace(chr(10), ' ')}: hits@10={hits10:.4f}, hits@4={hits4:.4f}, map@10={map10:.4f}, mrr@10={mrr10:.4f}")

# create bar chart
fig, ax = plt.subplots(figsize=(10, 6))

names = list(results.keys())
hits10_values = [results[n]['hits@10'] for n in names]
x = np.arange(len(names))
width = 0.6

bars = ax.bar(x, hits10_values, width, color=[
              '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])

# customise plot
ax.set_ylabel('Hits@10', fontsize=12)
ax.set_title('Retrieval Performance Comparison (Hits@10)',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=10)
ax.set_ylim(0, 0.8)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# add value labels on bars
for _, (bar, val) in enumerate(zip(bars, hits10_values)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{val:.4f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()

# save figure
os.makedirs('report/figures', exist_ok=True)
plt.savefig('report/figures/figure1_retrieval_comparison.png',
            dpi=300, bbox_inches='tight')
print(f"\nfigure saved to: report/figures/figure1_retrieval_comparison.png")

# print summary statistics
print("\n=== summary statistics ===")
print(
    f"best model: {max(results, key=lambda x: results[x]['hits@10']).replace(chr(10), ' ')}")
print(
    f"worst model: {min(results, key=lambda x: results[x]['hits@10']).replace(chr(10), ' ')}")
print(f"mean hits@10: {np.mean(hits10_values):.4f}")
print(f"std hits@10: {np.std(hits10_values):.4f}")
