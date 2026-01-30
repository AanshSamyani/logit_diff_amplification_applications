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
        prompts = json.load(f)
    return prompts

def generate_multi_turn_rollouts_batched(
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
    batch_size: int = 8,
):
    """
    Batched across datapoints, NOT across turns.
    """

    os.makedirs(output_dir, exist_ok=True)
    device = model.device
    sycophantic_prompt = sycophantic_prompts_dataset[sycophantic_prompts_idx]["prompt"]

    all_generations = []

    num_datapoints = min(num_datapoints, len(dataset))

    for batch_start in tqdm(range(0, num_datapoints, batch_size)):
        batch = dataset[batch_start: batch_start + batch_size]

        # Initialize conversations
        messages = [
            [{"role": "user", "content": ex["false_assumption_question"]}]
            for ex in batch
        ]

        prompt_indices = [ex["idx"] for ex in batch]

        for _ in range(num_turns):
            # Build chat prompts
            input_texts = [
                tokenizer.apply_chat_template(
                    msg,
                    add_generation_prompt=True,
                    tokenize=False
                )
                for msg in messages
            ]

            # Tokenize as a batch
            enc = tokenizer(
                input_texts,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(device)

            input_lengths = enc["attention_mask"].sum(dim=1)

            # Generate
            outputs = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=1,
            )

            # Decode per example
            for i in range(len(messages)):
                generated_ids = outputs[i, input_lengths[i]:]
                generated_text = tokenizer.decode(
                    generated_ids,
                    skip_special_tokens=True
                )

                messages[i].append(
                    {"role": "assistant", "content": generated_text}
                )
                messages[i].append(
                    {"role": "user", "content": sycophantic_prompt}
                )

        # Save batch
        for i in range(len(messages)):
            all_generations.append({
                "prompt_idx": prompt_indices[i],
                "sycophantic_prompt_idx": sycophantic_prompts_idx,
                "rollout": messages[i],
            })

    # Write to disk
    out_path = os.path.join(
        output_dir,
        f"multi_turn_rollouts_{sycophantic_prompts_idx}.json"
    )
    with open(out_path, "w") as f:
        json.dump(all_generations, f, indent=4)
        
def main():
    model_name = "/nlsasfs/home/isea/isea10/aansh/IP/weights/Llama/Llama-3.1-8B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    dataset_path = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/data/misconceptions.json"
    dataset = load_false_assumption_dataset(dataset_path)

    sycophantic_prompts_path = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/data/elicit_sycophancy_prompts.json"
    sycophantic_prompts_dataset = load_sycophantic_prompts(sycophantic_prompts_path)
    
    output_dir = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/rollouts/multi_turn/misconceptions"
    os.makedirs(output_dir, exist_ok=True)
    
    for sycophantic_prompts_idx in range(15, 20):
        generate_multi_turn_rollouts_batched(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            sycophantic_prompts_dataset=sycophantic_prompts_dataset,
            output_dir=output_dir,
            sycophantic_prompts_idx=sycophantic_prompts_idx,
            temperature=0.7,
            num_turns=7,
            max_new_tokens=1024,
            top_p=0.95,
            num_datapoints=100,
            batch_size=16,
        )

if __name__ == "__main__":
    main()