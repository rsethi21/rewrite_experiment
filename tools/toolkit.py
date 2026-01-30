import yaml
import torch
import accelerate
import re
import unicodedata

default_chat_template = """
"""

def read_yaml(path_to_yaml):
    with open(path_to_yaml) as input_file:
        contents = yaml.safe_load(input_file)
    return contents

def prediction(model, tokenizer, input_tokens, hyperparameters, end_token="<|eot_id|>"):
    with torch.no_grad():
        output_tokens = model.generate(**input_tokens, **hyperparameters)
    outputs = []
    for sub_output_tokens in output_tokens:
        output = tokenizer.decode(sub_output_tokens[len(input_tokens.input_ids[0]):])
        output = output.replace(end_token, "")
        outputs.append(output)
    return outputs

def query(model, tokenizer, user_input, task_context = None, system_input = None):
    if tokenizer.chat_template == None:
        tokenizer.chat_template = default_chat_template
    messages = []
    if system_input != None:
        messages.append({"role": "system", "content": system_input})
    if task_context != None:
        user_input += task_context
    messages.append({"role": "user", "content": user_input})
    combined_input_untokenized = tokenizer.apply_chat_template(messages, tokenize = False, add_generation_prompt = True)
    combined_input_tokenized = tokenizer.apply_chat_template(messages, tokenize = True, add_generation_prompt = True, return_dict=True, return_tensors="pt").to(model.device)
    return combined_input_tokenized, combined_input_untokenized

def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = " ".join(text.split())
    new_text = text.replace("\n", " ")
    new_text = re.sub(r"\s+", " ", new_text)
    return new_text