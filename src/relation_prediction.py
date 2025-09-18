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


def prepare_inference_data(example, params):
    few_shot = params['few_shot']
    demo_r2ins = params['demo_r2ins']
    
    # sample post label
    golden_list = params['golden_list'].copy()
    random.shuffle(golden_list)
    relation_str = ", ".join(golden_list)

    show_r = []
    if example['label'] in demo_r2ins.keys():
        show_r.append(example['label'])

    while len(example['candidate_list']) > 0:
        show_r.append(example['candidate_list'].pop(0))
        if len(show_r) == few_shot:
            break
    
    if len(show_r) < few_shot:
        # prior select from previous output relation
        for his_r in example['output_relations']:
            if his_r not in show_r:
                show_r.append(his_r)
                if len(show_r) == few_shot:
                    break
            
    if len(show_r) < few_shot:
        #  select from label space
        for bak_r in golden_list:
            if bak_r not in show_r and bak_r in demo_r2ins.keys():
                show_r.append(bak_r)
                if len(show_r) == few_shot:
                    break
    assert len(show_r) == few_shot

    random.shuffle(show_r)
    # select demons
    ret = []
    for tgt_r in show_r:
        ret.append((random.sample(demo_r2ins[tgt_r], 1)[0], tgt_r))

    # fill context with demo
    instruction = f"You are an expert in relationship extraction.\nConsider the following relationships to extract the relationship between the head entity and the tail entity from the text.\nThe relationship must be in these possible relationships: {relation_str}.\n"
    s_for_ins = ''
    for d, l in ret:
        s_for_ins += f"text: {d['text']}\nhead entity: {d['head']}\ntail entity: {d['tail']}\nrelationship: {l}\n\n"
    input_text = "{}\ndemonstrations:\n{}text: {}\nhead entity: {}\ntail entity: {}\nrelationship:".format(instruction, s_for_ins, example['text'], example['head'], example['tail'])

    return {
        'input_text':input_text, 
        }


def load_inference_dataset(args):
    test_data = load_dataset("json", data_files={'test':args.test_path}, num_proc=8)['test']
    demo_data = load_dataset("json", data_files={'demo':args.demo_path}, num_proc=8)['demo']
    golden_list = json.load(open(args.unknown_r_path, 'r'))

    demo_r2ins = {}
    for instance in demo_data:
        for label in instance['sample_labels']:
            if label not in demo_r2ins:
                demo_r2ins[label] = []
            demo_r2ins[label].append(instance)

    test_data = test_data.map(lambda example:{'candidate_list':random.sample(demo_r2ins.keys(), len(demo_r2ins.keys())), 'golden':example['label'], 'label':None, 'output_relations':[], 'relation2prob':'{}'})

    return test_data, golden_list, demo_r2ins

def deal_pred(example, ins_idx2pred, ins_idx2candidate_list, golden_list):
    label = example['label']
    relation2prob = json.loads(example['relation2prob'])
    output_relations = example['output_relations']
    if example['ins_idx'] in ins_idx2pred:
        label, prob = ins_idx2pred[example['ins_idx']]
        if label in golden_list:
            output_relations.append(label)
            if label not in relation2prob:
                relation2prob[label] = prob
            else:
                relation2prob[label] = str(max(float(prob), float(relation2prob[label])))
    return {
        'label':label,
        'output_relations':output_relations,
        'relation2prob': json.dumps(relation2prob),
        'candidate_list': ins_idx2candidate_list[example['ins_idx']] if example['ins_idx'] in ins_idx2candidate_list else example['candidate_list']
    }

if __name__  == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type = str)
    parser.add_argument("--test_path", type = str)
    parser.add_argument("--demo_path", type = str)
    parser.add_argument("--unknown_r_path", type = str)
    parser.add_argument("--RP_lora_path", type = str)
    parser.add_argument("--output_path", type = str)

    parser.add_argument("--few_shot", type = int) 
    
    args = parser.parse_args()
    
    log_hyperparameters(args, args.output_path)

    model = LLM(model=args.model_path, enable_lora=True, max_lora_rank=64, max_model_len=8192)
    
    test_data, golden_list, demo_r2ins = load_inference_dataset(args)
    sample_para = SamplingParams(temperature=0, logprobs=1)
    json.dump({"model_type":"llama"}, open(f"{args.RP_lora_path}/config.json", 'w'))

    while True:
        # avoid hallucination
        test_data = test_data.map(lambda x:{'candidate_list': random.sample(demo_r2ins.keys(), len(demo_r2ins.keys())) if len(x['candidate_list']) == 0 and len(x['output_relations']) == 0 else x['candidate_list']})

        inference_test_data = test_data.filter(lambda x:len(x['candidate_list'])>0)

        print(f"inference_test_data:{len(inference_test_data)}")
        if len(inference_test_data) == 0:
            print(f'{"-"*30}over{"-"*30}')
            break

        inference_test_data = inference_test_data.map(lambda example: prepare_inference_data(example, {'few_shot':args.few_shot, 'demo_r2ins':demo_r2ins, 'golden_list':golden_list}), load_from_cache_file=False)
        outputs = model.generate(inference_test_data['input_text'], sample_para, lora_request=LoRARequest("rel_lora", 1, args.RP_lora_path))  

        predict_texts = []
        predict_probs = []
        for output in outputs:
            predict_texts.append(output.outputs[0].text.strip())
            predict_probs.append(np.exp(output.outputs[0].cumulative_logprob / len(output.outputs[0].token_ids)))
    
        ins_idx2pred = {}
        ins_idx2candidate_list = {}
        for ins_idx, candidate_list, pred_prob, predict in zip(inference_test_data['ins_idx'], inference_test_data['candidate_list'], predict_probs, predict_texts):
            ins_idx2pred[ins_idx] = (predict, str(pred_prob))
            ins_idx2candidate_list[ins_idx] = candidate_list

        test_data = test_data.map(lambda example: deal_pred(example, ins_idx2pred, ins_idx2candidate_list, golden_list), load_from_cache_file=False)

    test_data = test_data.remove_columns(['candidate_list'])

    # sort_result
    def sort_result(example):
        counter = {}
        first_pos = {}
        for r in example['output_relations']:
            if r not in counter:
                counter[r] = 0
            counter[r] += 1
            
            if r not in first_pos:
                first_pos[r] = len(first_pos)
        
        cnt_list = sorted(counter.keys(), key=lambda x:(-counter[x], -first_pos[x])) # the more the better, the latter the better

        relation2prob = json.loads(example['relation2prob'])
        prob_list = sorted(relation2prob.keys(), key=lambda x:(-float(relation2prob[x]), -first_pos[x])) # the bigger the better, the latter the better

        return {'label':example['output_relations'][-1]}


    test_data = test_data.map(lambda example: sort_result(example), load_from_cache_file=False)  
 
    json.dump(test_data.to_list(), open(f"{args.output_path}/all_data_regenerate_w_all_pred.json", 'w'), indent=4)
    
 
    
