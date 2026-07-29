import os
import json


def calculate_metrics(retrieved_lists, gold_lists):
    hits_at_10_count = 0
    hits_at_4_count = 0
    map_at_10_list = []
    mrr_list = []

    for retrieved, gold in zip(retrieved_lists, gold_lists):
        hits_at_10_flag = False
        hits_at_4_flag = False
        average_precision_sum = 0
        first_relevant_rank = None
        find_gold = []

        gold = [item.replace(" ", "").replace("\n", "") for item in gold]
        retrieved = [item.replace(" ", "").replace("\n", "")
                     for item in retrieved]

        for rank, retrieved_item in enumerate(retrieved[:11], start=1):
            if any(gold_item in retrieved_item for gold_item in gold):
                if rank <= 10:
                    hits_at_10_flag = True
                    if first_relevant_rank is None:
                        first_relevant_rank = rank
                    if rank <= 4:
                        hits_at_4_flag = True
                    # Compute precision at this rank for this query
                    count = 0
                    for gold_item in gold:
                        if gold_item in retrieved_item and not gold_item in find_gold:
                            count = count + 1
                            find_gold.append(gold_item)
                    precision_at_rank = count / rank
                    average_precision_sum += precision_at_rank

        # Calculate metrics for this query
        hits_at_10_count += int(hits_at_10_flag)
        hits_at_4_count += int(hits_at_4_flag)
        # handle empty gold lists
        if len(gold) > 0:
            map_at_10_list.append(average_precision_sum / min(len(gold), 10))
        else:
            map_at_10_list.append(0.0)
        mrr_list.append(1 / first_relevant_rank if first_relevant_rank else 0)

    # Calculate average metrics over all queries
    hits_at_10 = hits_at_10_count / len(gold_lists)
    hits_at_4 = hits_at_4_count / len(gold_lists)
    map_at_10 = sum(map_at_10_list) / len(gold_lists)
    mrr_at_10 = sum(mrr_list) / len(gold_lists)

    # return tuple for compatibility with existing scripts
    return hits_at_10, hits_at_4, map_at_10, mrr_at_10


def main_eval(file_name):
    print(f'For file: {file_name}')
    with open(file_name, 'r') as file:
        data = json.load(file)
    retrieved_lists = []
    gold_lists = []

    for d in data:
        if d['question_type'] == 'null_query':
            continue
        retrieved_lists.append([m['text'] for m in d['retrieval_list']])
        gold_lists.append([m['fact'] for m in d['gold_list']])

    # Calculate metrics
    hits_at_10, hits_at_4, map_at_10, mrr_at_10 = calculate_metrics(
        retrieved_lists, gold_lists)

    # Print the metrics
    print(f"Hits@10: {hits_at_10:.4f}")
    print(f"Hits@4: {hits_at_4:.4f}")
    print(f"MAP@10: {map_at_10:.4f}")
    print(f"MRR@10: {mrr_at_10:.4f}")

    print('-'*20)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        stage_one_filename = sys.argv[1]
    else:
        stage_one_filename = 'output/llm-embedder-ranker.json'
    # stage_one_filename = 'bge-reranker-large.json'
    print(f"For file: {stage_one_filename}")
    main_eval(stage_one_filename)
