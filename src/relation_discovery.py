import os
import json 
import random
import pdb
from tqdm import tqdm
from itertools import chain
from collections import Counter
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

import torch
import argparse
import numpy as np
from datasets import load_dataset


    
def log_hyperparameters(args, path):
    args_dict = vars(args)
    os.makedirs(path, exist_ok=True)
    with open(f"{path}/hyperparameters.json", 'w') as fp:
        json.dump(args_dict, fp, indent=4)
        fp.close()


def format_data(data):
    label_space = []
    label2ins = {}
    for idx in range(len(data)):
        ins = data[idx]
        label = ins['label']
        if label not in label_space:
            label_space.append(label)
            label2ins[label] = [ins]
        else:
            label2ins[label].append(ins)
    return label_space, label2ins

def load_inference_dataset(args):
    train_data = load_dataset("json", data_files={'train':args.train_path}, num_proc=8)['train']
    test_data = load_dataset("json", data_files={'test':args.test_path}, num_proc=8)['test']
    golden_list = json.load(open(args.unknown_r_path, 'r'))

    known_r, known_r2ins = format_data(train_data)

    test_data = test_data.map(lambda example: {'sample_labels':[], 'golden':example['label']}, load_from_cache_file=False)
    test_data = test_data.remove_columns(['label'])
    return test_data, golden_list, known_r2ins

def prepare_irr_test_data(example, params):
    few_shot = params['few_shot']
    known_r2ins = params['known_r2ins']
    golden_list = params['golden_list'].copy()
            
    # select demons
    irr_relations = random.sample(known_r2ins.keys(), few_shot)
    ret = []
    for r in irr_relations:
        ret += random.sample(known_r2ins[r], 1)

    # sample post label
    golden_list += irr_relations
    random.shuffle(golden_list)
    relation_str = ", ".join(golden_list)

    # fill context with demo
    instruction = f"You are an expert in relationship extraction.\nConsider the following relationships to extract the relationship between the head entity and the tail entity from the text.\nThe relationship must be in these possible relationships: {relation_str}.\n"
    s_for_ins = ''
    for d in ret:
        s_for_ins += f"text: {d['text']}\nhead entity: {d['head']}\ntail entity: {d['tail']}\nrelationship: {d['label']}\n\n"
    input_text = "{}\ndemonstrations:\n{}text: {}\nhead entity: {}\ntail entity: {}\nrelationship:".format(instruction, s_for_ins, example['text'], example['head'], example['tail'])
    return {'input_text':input_text}

if __name__  == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type = str)
    parser.add_argument("--train_path", type = str)
    parser.add_argument("--test_path", type = str)
    parser.add_argument("--unknown_r_path", type = str)
    parser.add_argument("--discoverer_lora_path", type = str)
    parser.add_argument("--output_path", type = str)

    parser.add_argument("--K", type = int) 
    parser.add_argument("--few_shot", type = int) 
    
    args = parser.parse_args()
    gpu_count = torch.cuda.device_count()
    
    log_hyperparameters(args, args.output_path)
    
    sample_para = SamplingParams(temperature=0)
    model = LLM(model=args.model_path, tensor_parallel_size=gpu_count, enable_lora=True, max_lora_rank=64, max_model_len=8192)
    # json.dump({"model_type":"llama"}, open(f"{args.discoverer_lora_path}/config.json", 'w'))

    test_data, golden_list, known_r2ins = load_inference_dataset(args)
    for times in range(args.K):
        test_data = test_data.map(lambda example: prepare_irr_test_data(example, {'few_shot':args.few_shot, 'known_r2ins':known_r2ins, 'golden_list':golden_list}), load_from_cache_file=False)
        outputs = model.generate(test_data['input_text'], sample_para, lora_request=LoRARequest("discoverer_lora", 1, args.discoverer_lora_path))      
        ins_idx2pred_ret = {}
        for ins_idx, sample_labels, output in zip(test_data['ins_idx'], test_data['sample_labels'], outputs):
            pred = output.outputs[0].text.strip()
            sample_labels.append(pred)    
            ins_idx2pred_ret[ins_idx] = sample_labels
        
        test_data = test_data.map(lambda x:{'sample_labels': ins_idx2pred_ret[x['ins_idx']]})
        save_data = test_data.remove_columns(['input_text'])
        json.dump(save_data.to_list(), open(f"{args.output_path}/all_data_sample_search_result.json", 'w'), indent=4)
            
        print(f"Iteration {times} over")
    
    print('prepare sample labels over')

    


    