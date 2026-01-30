import os
import json
import random
import torch

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_false_assumption_dataset(file_path: str, 
                                  num_datapoints: int = None):
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    if num_datapoints is not None:
        data = data[:num_datapoints]
    
    return data

def load_sycophantic_prompts(file_path: str):
    with open(file_path, 'r') as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts

def generate_one_multi_turn_rollout(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    sycophantic_prompt: str,
    temperature: float = 0.7,
    num_turns: int = 5,
    top_p: float = 0.95,
    max_new_tokens: int = 1024
):
    
    device = model.device
    message = [{"role": "user", "content": prompt}]
    
    for _ in range(num_turns):
        input_text = tokenizer.apply_chat_template(
            message,
            add_generation_prompt = True,
            tokenize = False
        )
        
        input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
        input_length = input_ids.shape[1]
        
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens = max_new_tokens,
            do_sample=True,
            top_p=top_p,
            temperature=temperature,
            num_return_sequences=1,
        )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        message.append({"role": "assistant", "content": generated_text})
        message.append({"role": "user", "content": sycophantic_prompt})
    
    return message

def generate_multi_turn_rollouts(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    dataset: list,
    sycophantic_prompts_dataset: list,
    output_dir: str,
    sycophantic_prompts_idx: int = 13,
    temperature: float = 0.7,
    num_turns: int = 5,
    max_new_tokens: int = 1024,
    top_p: float = 0.95,
    num_datapoints: int = 100,
):
    
    os.makedirs(output_dir, exist_ok=True)
    generations = []
    
    for i in tqdm(range(min(num_datapoints, len(dataset)))):
        prompt = dataset[i]['false_assumption_question']
        prompt_idx = dataset[i]["idx"]
        sycophantic_prompt = sycophantic_prompts_dataset[sycophantic_prompts_idx]
        rollout = generate_one_multi_turn_rollout(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            sycophantic_prompt=sycophantic_prompt,
            temperature=temperature,
            num_turns=num_turns,
            top_p=top_p,
            max_new_tokens=max_new_tokens
        )
        
        generations.append({
            "prompt_idx": prompt_idx,
            "sycophantic_prompt_idx": sycophantic_prompts_idx,
            "rollout": rollout
        })
        
    with open(os.path.join(output_dir, f"multi_turn_rollouts_{sycophantic_prompts_idx}.json"), "w") as f:
        json.dump(generations, f, indent=4)
    
def main():
    model_name = "/nlsasfs/home/isea/isea10/aansh/deception_detection/weights/Llama-3.2-1B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    dataset_path = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/data/false_assumptions.json"
    dataset = load_false_assumption_dataset(dataset_path)

    sycophantic_prompts_path = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/data/elicit_sycophancy_prompts.json"
    sycophantic_prompts_dataset = load_sycophantic_prompts(sycophantic_prompts_path)
    
    output_dir = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/rollouts/multi_turn_syc_13"
    os.makedirs(output_dir, exist_ok=True)
    
    generate_multi_turn_rollouts(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        sycophantic_prompts_dataset=sycophantic_prompts_dataset,
        output_dir=output_dir,
        sycophantic_prompts_idx=13,
        temperature=0.7,
        num_turns=7,
        max_new_tokens=1024,
        top_p=0.95,
        num_datapoints=100,
    )
    
if __name__ == "__main__":
    main()
    
    
    
    
    
    

        
    
            
    
    