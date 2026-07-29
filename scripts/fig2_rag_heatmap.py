#!/usr/bin/env python3
# generate heatmap of F1 scores for 2 retrievers x 4 LLMs

import os
import matplotlib.pyplot as plt
import numpy as np
import re

# function to extract f1 from eval file


def extract_f1(filepath):
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        # look for overall metrics section f1 score
        match = re.search(
            r'Overall Metrics:.*?F1 Score:\s*([0-9.]+)', content, re.DOTALL)
        if match:
            return float(match.group(1))
        # fallback: look for any f1 score pattern
        match = re.search(r'F1 Score:\s*([0-9.]+)', content)
        if match:
            return float(match.group(1))
    except Exception as e:
        print(f"error reading {filepath}: {e}")
    return None


# define rag combinations
retrievers = ['Ranker A', 'Ranker B']
llms = ['Llama-2-7B', 'Llama-3-8B', 'Mistral-7B', 'Qwen2-7B']
rag_mapping = {
    ('Ranker A', 'Llama-2-7B'): 'ragA1',
    ('Ranker A', 'Llama-3-8B'): 'ragA2',
    ('Ranker A', 'Mistral-7B'): 'ragA3',
    ('Ranker A', 'Qwen2-7B'): 'ragA4',
    ('Ranker B', 'Llama-2-7B'): 'ragB1',
    ('Ranker B', 'Llama-3-8B'): 'ragB2',
    ('Ranker B', 'Mistral-7B'): 'ragB3',
    ('Ranker B', 'Qwen2-7B'): 'ragB4',
}

# collect f1 scores
f1_matrix = np.zeros((len(retrievers), len(llms)))

print("extracting F1 scores...")
for i, retriever in enumerate(retrievers):
    for j, llm in enumerate(llms):
        rag_name = rag_mapping[(retriever, llm)]
        eval_file = f'logs/rag_production/{rag_name}_eval.txt'
        f1 = extract_f1(eval_file)
        if f1 is not None:
            f1_matrix[i, j] = f1
            print(f"{rag_name}: f1={f1:.4f}")
        else:
            print(f"{rag_name}: no f1 found (using 0.0)")
            f1_matrix[i, j] = 0.0

# create heatmap
fig, ax = plt.subplots(figsize=(10, 6))

im = ax.imshow(f1_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)

# set ticks
ax.set_xticks(np.arange(len(llms)))
ax.set_yticks(np.arange(len(retrievers)))
ax.set_xticklabels(llms)
ax.set_yticklabels(retrievers)

# rotate x labels
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# add colorbar
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel('F1 Score', rotation=-90, va="bottom", fontsize=11)

# add text annotations
for i in range(len(retrievers)):
    for j in range(len(llms)):
        text = ax.text(j, i, f'{f1_matrix[i, j]:.3f}',
                       ha="center", va="center", color="black", fontsize=12, fontweight='bold')

ax.set_title('RAG System Performance (F1 Score)\nRetriever + LLM Combinations',
             fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()

# save figure
os.makedirs('report/figures', exist_ok=True)
plt.savefig('report/figures/figure2_rag_heatmap.png',
            dpi=300, bbox_inches='tight')
print(f"\nfigure saved to: report/figures/figure2_rag_heatmap.png")

# print summary statistics
print("\nsummary statistics for all RAG systems:")
print(f"best system: {retrievers[np.unravel_index(f1_matrix.argmax(), f1_matrix.shape)[0]]} + {llms[np.unravel_index(f1_matrix.argmax(), f1_matrix.shape)[1]]} (f1={f1_matrix.max():.4f})")
print(f"worst system: {retrievers[np.unravel_index(f1_matrix.argmin(), f1_matrix.shape)[0]]} + {llms[np.unravel_index(f1_matrix.argmin(), f1_matrix.shape)[1]]} (f1={f1_matrix.min():.4f})")
print(f"mean f1: {f1_matrix.mean():.4f}")
print(f"std f1: {f1_matrix.std():.4f}")

# compare retrievers
print(f"\nretriever comparison:")
print(f"ranker a avg f1: {f1_matrix[0, :].mean():.4f}")
print(f"ranker b avg f1: {f1_matrix[1, :].mean():.4f}")

# compare llms
for j, llm in enumerate(llms):
    print(f"llm {llm} avg f1: {f1_matrix[:, j].mean():.4f}")
