import os
import json 
import random
import pdb
from itertools import chain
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

def prepare_inference_data(example, params):
    few_shot = params['few_shot']
    label2ins = params['label2ins']
    
    # sample post label
    golden_list = params['golden_list']
    relation_str = ", ".join(golden_list)
    
    steps = []
    input_texts = []
    # prepare for all sample labels
    for label in example['sample_labels']:
        steps.append(0)

        # add diverse relation for to candidate_list
        candidate_list = [r for r in label2ins.keys() if r != label and not (len(label2ins[r])==1 and example['ins_idx']==label2ins[r][0]['ins_idx'])]
        random.shuffle(candidate_list)

        if len(candidate_list) % (few_shot-1) != 0:
            have_cnt = len(candidate_list) % (few_shot-1)
            candidate_list += random.sample(candidate_list[:-have_cnt],(few_shot-1)-have_cnt)
        assert len(candidate_list) % (few_shot-1) == 0
        
        # sample multi times
        for rel_one in label2ins[label]:
            if rel_one['ins_idx'] == example['ins_idx']:
                continue
            # select demons
            ret = []
            for i in range(few_shot-1):
                irr_r = candidate_list.pop(0)
                while True:
                    irr_one = random.sample(label2ins[irr_r], 1)[0]
                    if irr_one['ins_idx'] != example['ins_idx']:
                        ret.append((irr_one, irr_r))
                        break
            ret.append((rel_one, label))
            random.shuffle(ret) 
            assert [tmp[1] for tmp in ret].count(label) == 1
    
            # fill context with demo
            instruction = f"You are an expert in relationship extraction.\nConsider the following relationships to extract the relationship between the head entity and the tail entity from the text.\nThe relationship must be in these possible relationships: {relation_str}.\n"
            s_for_ins = ''
            for d, l in ret:
                s_for_ins += f"text: {d['text']}\nhead entity: {d['head']}\ntail entity: {d['tail']}\nrelationship: {l}\n\n"
            input_text = "{}\ndemonstrations:\n{}text: {}\nhead entity: {}\ntail entity: {}\nrelationship:".format(instruction, s_for_ins, example['text'], example['head'], example['tail'])
            input_texts.append(input_text)
            steps[-1] += 1
            if len(candidate_list) == 0:
                break

    return {
        'input_texts':input_texts, 
        'steps': steps
        }

def load_inference_dataset(args):
    test_data = load_dataset("json", data_files={'test':args.test_path}, num_proc=8)['test']
    golden_list = json.load(open(args.unknown_r_path, 'r'))

    def cleanup_label(example, golden_list):
        sample_labels = []
        for label in example['sample_labels']:
            if (label in golden_list) and (label not in sample_labels):
                sample_labels.append(label)

        return {'sample_labels':sample_labels}

    # remove instances' label which not in golden_list
    test_data = test_data.map(lambda example: cleanup_label(example, golden_list))
    test_data = test_data.filter(lambda example: len(example['sample_labels']) > 0)
    
    label2ins = {}
    for instance in test_data:
        for label in instance['sample_labels']:
            if label not in label2ins:
                label2ins[label] = []
            label2ins[label].append(instance)
    
    # check label's instance more than 2
    for label in label2ins:
        if len(label2ins[label]) < 2:
            print(f"label '{label}' instances less than 2.")
        random.shuffle(label2ins[label])
    test_data = test_data.map(lambda example: prepare_inference_data(example, {'few_shot':args.few_shot, 'label2ins':label2ins, 'golden_list':golden_list}), load_from_cache_file=False)
    return test_data


if __name__  == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type = str)
    parser.add_argument("--test_path", type = str)
    parser.add_argument("--RP_lora_path", type = str)
    parser.add_argument("--output_path", type = str)
    parser.add_argument("--unknown_r_path", type = str)

    parser.add_argument("--few_shot", type = int) 
    
    args = parser.parse_args()
    
    log_hyperparameters(args, args.output_path)
    
    model = LLM(model=args.model_path, enable_lora=True, max_lora_rank=64, max_model_len=8192)
    
    test_data = load_inference_dataset(args)
    print(f"test_data_len:{len(test_data)}")
    input_texts = list(chain.from_iterable(test_data['input_texts']))
    steps = list(chain.from_iterable(test_data['steps']))
    sample_para = SamplingParams(temperature=0)
    outputs = model.generate(input_texts, sample_para, lora_request=LoRARequest("rel_lora", 1, args.RP_lora_path))  
    predict_texts = []
    for output in outputs:
        predict_texts.append(output.outputs[0].text.strip())
    
    cur_pred_idx = 0
    ins_idx2pred = {}
    for instance in test_data:
        ins_idx = instance['ins_idx']
        ins_idx2pred[ins_idx] = []
        for label, step in zip(instance['sample_labels'], instance['steps']):
            if [p.strip() for p in predict_texts[cur_pred_idx:cur_pred_idx + step]].count(label) == step: 
                ins_idx2pred[ins_idx].append(label)
            cur_pred_idx += step

    test_data = test_data.remove_columns(['input_texts', 'steps'])
    test_data = test_data.map(lambda example: {'sample_labels': ins_idx2pred[example['ins_idx']]})
    selected_data = test_data.filter(lambda example: len(example['sample_labels']) > 0)
    json.dump(selected_data.to_list(), open(f"{args.output_path}/selected_data.json", 'w'), indent=4)


    
