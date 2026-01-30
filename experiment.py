import argparse
import yaml
import pandas as pd
from tqdm import tqdm
import os
import json
from datetime import datetime

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import accelerate

from tools.toolkit import read_yaml, query, prediction

parser = argparse.ArgumentParser()
parser.add_argument("-c", "--configs", help="path to yaml with all information needed for experiment", required=True)
parser.add_argument("-o", "--output", help="path to output json file for experiment", required=False, default="./output.json")

if __name__ == "__main__":
    args = parser.parse_args()
    configurations = read_yaml(args.configs)

    c = BitsAndBytesConfig(load_in_4bit = False)
    if configurations["quantize"]:
        c = BitsAndBytesConfig(load_in_4bit = True)
    if os.path.exists(configurations["model"]):
        tokenizer = AutoTokenizer.from_pretrained(configurations["model"], local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(configurations["model"], quantization_config=c, local_files_only=True, device_map="auto")
    else:
        tokenizer = AutoTokenizer.from_pretrained(configurations["model"])
        model = AutoModelForCausalML.from_pretrained(configurations["model"], quantization_config=c, device_map="auto")

    user_inputs = pd.read_csv(configurations["user"])
    outputs = []
    for i, row in tqdm(user_inputs.iterrows(), total=len(user_inputs[configurations["column"]])):
        user_input = row[configurations["column"]]
        start = datetime.now()
        context = configurations["context"] # if I want to do RAG or other processes with this raw input
        tokenized, untokenized = query(model, tokenizer, user_input, task_context = context, system_input = configurations["system"])
        hyperparameters = configurations["hyperparameters"]
        hyperparameters["max_new_tokens"] = len(user_input)*2
        output = prediction(model, tokenizer, tokenized, hyperparameters)
        end = datetime.now()
        td = (end-start).total_seconds()
        outputs.append({"input": user_input, "output": output[0], "time": td, "size_group": row["quantile"], "actual_size": len(user_input)})
        json.dump(outputs, open(args.output, "w"), indent=4)
    json.dump(outputs, open(args.output, "w"), indent=4)