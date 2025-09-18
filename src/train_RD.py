import os
import gc
import sys
import json 
import pdb
import random
from tqdm import tqdm
from typing import Optional, Set, Tuple, List
from itertools import chain
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import torch.distributed as dist

import torch
import torch.nn.functional as F
import argparse
import numpy as np
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from transformers import AutoConfig
from transformers import Trainer, TrainingArguments
from transformers.modeling_utils import PreTrainedModel
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType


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
   
def load_model(args, tokenizer, lora_init):
    config = AutoConfig.from_pretrained(args.model_path)
    config.use_cache = True 
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        config=config,
        torch_dtype=torch.bfloat16,
        )
    # model.generation_config.pad_token_id = model.config.pad_token_id = tokenizer.pad_token_id
        
    if lora_init:
        model = tagger_lora_init(args, model)
    return model

def prepare_model_for_training(
    model: PreTrainedModel,
    upcast_layernorm: bool = False,
    neft_alpha: float = 0, 
    output_layer_name: Optional[str] = "lm_head",
    use_gradient_checkpointing: Optional[bool] = True,
    layernorm_names: Optional[Set[str]] = {"norm", "ln"}
) -> PreTrainedModel:
    r"""
    Includes:
        (1) cast the layernorm in fp32
        (2) make output embedding layer require grads
        (3) upcast the lm_head to fp32
    Inspired by: https://github.com/huggingface/peft/blob/v0.2.0/src/peft/utils/other.py#L33
    """
    if upcast_layernorm:
        for name, param in model.named_parameters():
            if param.ndim == 1 and any(ln_name in name for ln_name in layernorm_names):
                param.data = param.data.to(torch.float32)
        print("Upcasting weights in layernorm in float32.")

    if neft_alpha > 1e-6:
        def neftune_forward_hook(module: torch.nn.Module, args: Tuple[torch.Tensor], output: torch.Tensor):
            if module.training:
                dims = torch.tensor(output.size(1) * output.size(2))
                mag_norm = neft_alpha / torch.sqrt(dims)
                output = output + torch.zeros_like(output).uniform_(-mag_norm, mag_norm)
            return output

        model.get_input_embeddings().register_forward_hook(neftune_forward_hook)
        print("Using noisy embedding with alpha={:.2f}".format(neft_alpha))


    if use_gradient_checkpointing and getattr(model, "supports_gradient_checkpointing", False):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module: torch.nn.Module, args: Tuple[torch.Tensor], output: torch.Tensor):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

        model.gradient_checkpointing_enable()
        model.config.use_cache = False # turn off when gradient checkpointing is enabled
        print("Gradient checkpointing enabled.")


    if hasattr(model, output_layer_name):
        output_layer = getattr(model, output_layer_name)
        if isinstance(output_layer, torch.nn.Linear):
            def fp32_forward_pre_hook(module: torch.nn.Module, args: Tuple[torch.Tensor]):
                return args[0].to(output_layer.weight.dtype)
            def fp32_forward_post_hook(module: torch.nn.Module, args: Tuple[torch.Tensor], output: torch.Tensor):
                return output.to(torch.float32)
            output_layer.register_forward_pre_hook(fp32_forward_pre_hook)
            output_layer.register_forward_hook(fp32_forward_post_hook)

    return model

def tagger_lora_init(args, model):
    # Define LoRA Config
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        task_type=TaskType.CAUSAL_LM
    )
    model = prepare_model_for_training(model) 
    # add LoRA adaptor
    model = get_peft_model(model, lora_config, adapter_name='irr_lora')
    model.print_trainable_parameters()
    return model

def load_train_dataset(args, tokenizer):

    train_data = load_dataset("json", data_files={'train':args.train_path}, num_proc=8)['train']
    known_r, known_r2ins = format_data(train_data)
    
    train_data = train_data.map(lambda example: prepare_distillation_and_sft(example, {'few_shot':args.few_shot, 'known_r2ins':known_r2ins, 'known_r':known_r}), load_from_cache_file=False)
    train_data = train_data.map(lambda examples: tokenize_for_distillation_and_sft(examples, {'tokenizer':tokenizer}), batched=True, batch_size=len(train_data), load_from_cache_file=False)
    
    return train_data

def prepare_distillation_and_sft(example, params):
    few_shot = params['few_shot']
    assert few_shot != 0
    known_r2ins = params['known_r2ins']
    known_r = params['known_r'].copy()
    if example['label'] in known_r:
        known_r.remove(example['label'])
        
    # select irrelated demons
    irr_r_relations = random.sample(known_r, few_shot)
    irr_ele = []
    for r in irr_r_relations:
        irr_ele += random.sample(known_r2ins[r], 1)
    assert example['label'] not in [tmp['label'] for tmp in irr_ele]
    
    while True:
        rel_one = random.sample(known_r2ins[example['label']], 1)[0]
        if rel_one['ins_idx'] != example['ins_idx']:
            break
    rel_ele = irr_ele.copy()
    rel_ele[random.randint(0, len(irr_ele)-1)] = rel_one
    
    # sample post label
    post_label_space = params['known_r'].copy()
    post_len = random.choice(range(len(post_label_space) // 2,len(post_label_space)+1)) - few_shot - 1
    for r in irr_r_relations+[example['label']]:
        post_label_space.remove(r)
    post_label_space = random.sample(post_label_space, post_len) + irr_r_relations + [example['label']]
    random.shuffle(post_label_space)
    relation_str = ", ".join(post_label_space)
        
    # fill context with demo
    instruction = f"You are an expert in relationship extraction.\nConsider the following relationships to extract the relationship between the head entity and the tail entity from the text.\nThe relationship must be in these possible relationships: {relation_str}.\n"
    irr_s = ''
    rel_s = ''
    for irr_e, rel_e in zip(irr_ele, rel_ele):
        irr_s += f"text: {irr_e['text']}\nhead entity: {irr_e['head']}\ntail entity: {irr_e['tail']}\nrelationship: {irr_e['label']}\n\n"
        rel_s += f"text: {rel_e['text']}\nhead entity: {rel_e['head']}\ntail entity: {rel_e['tail']}\nrelationship: {rel_e['label']}\n\n"
    irr_input_text = "{}\ndemonstrations:\n{}text: {}\nhead entity: {}\ntail entity: {}\nrelationship:".format(instruction, irr_s, example['text'], example['head'], example['tail'])
    rel_input_text = "{}\ndemonstrations:\n{}text: {}\nhead entity: {}\ntail entity: {}\nrelationship:".format(instruction, rel_s, example['text'], example['head'], example['tail'])
    
    return {
        'irr_input_text':irr_input_text,
        'rel_input_text':rel_input_text,
        'irr_target_text':irr_input_text + ' ' + example['label'] + tokenizer.eos_token,
        'rel_target_text':rel_input_text + ' ' + example['label'] + tokenizer.eos_token,
        }
    
def tokenize_for_distillation_and_sft(examples, params):
    tokenizer = params['tokenizer']

    prefix_tokens = tokenizer(examples['rel_input_text'] + examples['irr_input_text'], padding=True, return_tensors='pt')
    inputs = tokenizer(examples['rel_target_text'] + examples['irr_target_text'], padding=True, return_tensors='pt')

    # get target_label 
    num_non_pad_token = prefix_tokens.attention_mask.sum(dim=-1)
    if 'qwen' in args.model_name.lower():
        # not bos token in qwen
        label_start_idx = (inputs.input_ids==tokenizer.pad_token_id).int().argmin(dim=-1) + num_non_pad_token
    else:
        label_start_idx = (inputs.input_ids==tokenizer.bos_token_id).int().argmax(dim=-1) + num_non_pad_token
    target_label = torch.where(torch.arange(inputs.input_ids.shape[-1]).unsqueeze(0) < label_start_idx.unsqueeze(1), -100, inputs.input_ids)

    span = len(examples['rel_input_text'])
    return {
        'rel_input_ids':inputs['input_ids'][:span], 
        'rel_attention_mask':inputs['attention_mask'][:span], 
        'irr_input_ids':inputs['input_ids'][span:], 
        'irr_attention_mask':inputs['attention_mask'][span:], 
        'label_start_idx':label_start_idx[:span],
        'target_label':target_label[:span],
    }


def evaluate(test_data, predict_texts):
    results = []
    result_per_r = {}

    test_data = test_data.remove_columns(['input_text'])
    for instance, predict in zip(test_data, predict_texts):
        predict = predict.outputs[0].text.strip()
        golden = instance['label']
        instance['label'] = predict
        instance['golden'] = golden
        results.append(instance)
        
        if golden not in result_per_r:
            result_per_r[golden] = {'correct':0, 'num_of_ins':1}
        else:
            result_per_r[golden]['num_of_ins'] += 1
        if predict == golden:
            result_per_r[golden]['correct'] += 1
    return results, result_per_r

class ICLTrainer(Trainer):
    def __init__(self, *args, temperature, alpha, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        self.temperature = temperature
        self.alpha = alpha
        
    def compute_loss(self, model, batch, num_items_in_batch=None, return_outputs=False):
        # get outputs
        model.set_adapter("rel_lora")
        rel_outputs = model(input_ids=batch['rel_input_ids'].cuda(), attention_mask=batch['rel_attention_mask'].cuda())
        model.set_adapter("irr_lora")
        irr_outputs = model(input_ids=batch['irr_input_ids'].cuda(), attention_mask=batch['irr_attention_mask'].cuda())

        # calculate sft loss
        shift_labels = batch['target_label'][..., 1:].contiguous().view(-1)
        shift_logits = irr_outputs.logits[..., :-1, :].contiguous().view(-1, irr_outputs.logits.shape[-1])
        sft_loss = self.loss_fct(shift_logits, shift_labels)

        # calculate kl loss
        rel_distribution = rel_outputs.logits.detach()
        irr_distribution = irr_outputs.logits
        min_idx = min(batch['label_start_idx']) - 1 
        range_idx = torch.arange(rel_distribution.shape[1]).unsqueeze_(0).cuda()
        label_mask = torch.where((range_idx<rel_distribution.shape[1]-1) & (range_idx>=(batch['label_start_idx']-1).unsqueeze_(1)), 1, 0)[:, min_idx:]

        rel_distribution = rel_distribution[:, min_idx:]
        irr_distribution = irr_distribution[:, min_idx:] 
        rel_distribution = rel_distribution / self.temperature
        
        fkl = F.kl_div(irr_distribution.log_softmax(dim=-1), rel_distribution.softmax(dim=-1), reduction='none').sum(dim=-1)
        rkl = F.kl_div(rel_distribution.log_softmax(dim=-1), irr_distribution.softmax(dim=-1), reduction='none').sum(dim=-1)
        kl_loss = fkl + rkl
        kl_loss = kl_loss * label_mask
        kl_loss = kl_loss.sum() / label_mask.sum()
        
        # get loss
        loss = (self.alpha * kl_loss) + sft_loss
        
        return (loss, irr_outputs) if return_outputs else loss
         
           
if __name__  == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type = str)
    parser.add_argument("--model_path", type = str)
    parser.add_argument("--train_path", type = str)
    parser.add_argument("--output_path", type = str)
    parser.add_argument("--RP_lora_path", type = str)

    parser.add_argument("--few_shot", type = int) 
    parser.add_argument("--temperature", type = float)
    parser.add_argument("--alpha", type = float)

    parser.add_argument("--train_batch_size", type = int) 
    parser.add_argument("--gradient_accumulation_steps", type = int)
    parser.add_argument("--num_train_epochs", type = int)
    parser.add_argument("--max_grad_norm", type = float)
    parser.add_argument("--bf16", default=False, action="store_true")
    parser.add_argument("--deepspeed", type = str)
    parser.add_argument("--logging_steps", type = int)
    parser.add_argument("--lr", type = float)
    parser.add_argument("--lora_r", type = int)
    parser.add_argument("--lora_alpha", type = int)
    parser.add_argument("--lora_dropout", type = float)

    args = parser.parse_args()
    gpu_count = torch.cuda.device_count()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    print(f"local_rank:{local_rank}")

    log_hyperparameters(args, args.output_path)
     
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, 
        use_fast=True,
        padding_side='left')
    # tokenizer.pad_token_id = tokenizer.unk_token_id  
    train_data = load_train_dataset(args, tokenizer)
    
    # Prepare model to train
    mixed_model = load_model(args, tokenizer, lora_init=True)
    print(f"load lora parameters in {args.RP_lora_path}!")
    mixed_model.load_adapter(args.RP_lora_path, adapter_name="rel_lora")
    
    training_args = TrainingArguments(
        do_train=True,
        remove_unused_columns=False,
        output_dir=args.output_path,
        learning_rate=args.lr,
        optim="adamw_torch",
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        bf16=args.bf16,
        deepspeed=args.deepspeed,
        save_strategy='no',
        report_to="none",
        ddp_find_unused_parameters=False,
    )
    trainer = ICLTrainer(
        model=mixed_model,
        args=training_args,
        temperature=args.temperature,
        alpha=args.alpha,
        train_dataset=train_data.with_format('torch', columns=['rel_input_ids', 'rel_attention_mask', 'irr_input_ids', 'irr_attention_mask', 'label_start_idx', 'target_label']),
    )
    trainer.train() 
    mixed_model.save_pretrained(args.output_path, selected_adapters=["irr_lora"])
    trainer.save_state()
    
        