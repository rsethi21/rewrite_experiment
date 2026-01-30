from difflib import SequenceMatcher
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import os
import argparse
import statistics

from transformers import AutoTokenizer
from tools.toolkit import normalize_text, read_yaml

parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", help="configs yml for checking", required=True)

if __name__ == "__main__":
    args = parser.parse_args()
    configs = read_yaml(args.config)
    tokenizer = AutoTokenizer.from_pretrained(configs["model"], local_files_only=True)
    original_path = configs["original"]
    new_path = configs["output"]
    with open(original_path) as output_data:
        d = json.load(output_data)
    tokenized_texts = tokenizer([entry["input"] for entry in d], padding=False, truncation=False)
    tokenized_rewritten = tokenizer([entry["output"] for entry in d], padding=False, truncation=False)

    for i in range(len(d)):
        entry = d[i]
        if configs["normalize"]:
            text = normalize_text(entry["input"])
            rewritten_text = normalize_text(entry["output"])
        else:
            text = entry["input"]
            rewritten_text = entry["output"]
        assm = tokenized_texts.input_ids[i]
        rewritten = tokenized_rewritten.input_ids[i]
        score_tokens = SequenceMatcher(None, assm, rewritten).ratio()
        score = SequenceMatcher(None, text, rewritten_text)
        score_text = score.ratio()
        entry["equal_text"] = rewritten_text == text
        entry["score_tokens"] = score_tokens
        entry["score_text"] = score_text
        differences = []
        for tag, i1, i2, j1, j2 in score.get_opcodes():
            if tag != 'equal':
                differences.append(f"{text[i1:i2]} --> {rewritten_text[j1:j2]}")
        entry["differences_text"] = differences

    with open(new_path, "w") as final_output:
        json.dump(d, final_output, indent=4)

    sizes = [entry["size_group"] for entry in d]
    scores = [entry["score_text"] for entry in d]
    bools = [int(entry["equal_text"]) for entry in d]
    times = [entry["time"] for entry in d]
    data_dictionary = {key: {"time": [], "score": [], "bool": []} for key in set(sizes)}
    for size, score, time, b in zip(sizes, scores, times, bools):
        data_dictionary[size]["time"].append(time)
        data_dictionary[size]["score"].append(score)
        data_dictionary[size]["bool"].append(b)
    keys = data_dictionary.keys()
    keys = sorted(keys)
    means = [statistics.mean(data_dictionary[key]["score"]) for key in keys]
    sds = [statistics.stdev(data_dictionary[key]["score"]) for key in keys]

    time_means = [statistics.mean(data_dictionary[key]["time"]) for key in keys]
    time_sds = [statistics.stdev(data_dictionary[key]["time"]) for key in keys]
    
    counts = [sum(data_dictionary[key]["bool"]) for key in keys]
    total = len(d)/len(counts)
    proportions = [count/float(total) for count in counts]

    fig = plt.figure()
    bars = plt.bar(keys, means, yerr=sds)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval, round(yval, 2), ha='center', va='bottom')
    plt.title("Text Comparison Score vs Quantiles")
    fig.savefig(os.path.join(configs["folder"], "match_scores_unnormalized_post.png"))

    fig = plt.figure()
    bars = plt.bar(keys, time_means, yerr=time_sds)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval, round(yval, 2), ha='center', va='bottom')
    plt.title("Time (s) vs Quantiles")
    fig.savefig(os.path.join(configs["folder"], "match_times_unnormalized_post.png"))

    fig = plt.figure()
    bars = plt.bar(keys, proportions)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval, round(yval, 2), ha='center', va='bottom')
    plt.title("Proportion Exact Matches vs Quantiles")
    fig.savefig(os.path.join(configs["folder"], "match_proportions_unnormalized_post.png"))