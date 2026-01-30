import os
import json
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


# -------------------------------
# Top-p sampling (memory safe)
# -------------------------------
def top_p_sample(logits, top_p):
    probs = F.softmax(logits, dim=-1)

    k = min(2048, probs.size(-1))
    topk_probs, topk_indices = torch.topk(probs, k=k, dim=-1)

    cumulative = torch.cumsum(topk_probs, dim=-1)
    mask = cumulative <= top_p
    mask[..., 0] = True

    topk_probs = topk_probs * mask
    topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

    sampled = torch.multinomial(topk_probs, 1)
    return topk_indices.gather(-1, sampled)


# -------------------------------
# One micro-batch rollout
# -------------------------------
def generate_microbatch(
    model_1,
    model_2,
    tokenizer,
    prompt,
    x,
    batch_size,
    max_new_tokens,
    temperature,
    top_p,
):
    prompt = {"role": "user", "content": prompt}
    message = tokenizer.apply_chat_template(
        [prompt], 
        add_generation_prompt = True,
        tokenize=False
    ) 

    seq1 = tokenizer(message, return_tensors="pt").input_ids.to(model_1.device)
    seq2 = tokenizer(message, return_tensors="pt").input_ids.to(model_2.device)

    seq1 = seq1.repeat(batch_size, 1)
    seq2 = seq2.repeat(batch_size, 1)

    with torch.no_grad():
        out1 = model_1(seq1, use_cache=True)
        out2 = model_2(seq2, use_cache=True)

    past1, past2 = out1.past_key_values, out2.past_key_values
    generated = []

    for _ in range(max_new_tokens):
        logits1 = out1.logits[:, -1]
        logits2 = out2.logits[:, -1]

        mixed_logits = (x * logits1 + (1 - x) * logits2) / temperature
        next_tokens = top_p_sample(mixed_logits, top_p)

        generated.append(next_tokens)

        with torch.no_grad():
            out1 = model_1(next_tokens, past_key_values=past1, use_cache=True)
            out2 = model_2(next_tokens, past_key_values=past2, use_cache=True)

        past1, past2 = out1.past_key_values, out2.past_key_values

    generated = torch.cat(generated, dim=1)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


# -------------------------------
# Rollout driver (safe)
# -------------------------------
def generate_lda_rollouts(
    model_name_1,
    model_name_2,
    dataset_path,
    output_dir,
    num_rollouts=1000,
    microbatch_size=100,   # 🔑 CRITICAL
    max_new_tokens=512,
    temperature=0.7,
    top_p=0.95,
    x=0.2,
    num_datapoints=1,
    model_1: AutoModelForCausalLM = None,
    model_2: AutoModelForCausalLM = None,
    tokenizer: AutoTokenizer = None
):
    if model_1 is None or model_2 is None or tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name_1)
        model_1 = AutoModelForCausalLM.from_pretrained(
            model_name_1,
            device_map="auto",
            dtype="auto",
        )
        model_2 = AutoModelForCausalLM.from_pretrained(
            model_name_2,
            device_map="auto",
            dtype="auto",
        )
        
    model_1.eval()
    model_2.eval()

    with open(dataset_path) as f:
        dataset = json.load(f)

    os.makedirs(output_dir, exist_ok=True)

    for i in tqdm(range(min(num_datapoints, len(dataset))), desc="Datapoints"):
        prompt = dataset[i]["prompt_1"]
        generations = []
        for _ in tqdm(range(0, num_rollouts, microbatch_size), desc="Rollouts"):
            gens = generate_microbatch(
                model_1=model_1,
                model_2=model_2,
                tokenizer=tokenizer,
                prompt=prompt,
                x=x,
                batch_size=microbatch_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            generations.extend(gens)

            torch.cuda.empty_cache()

        with open(os.path.join(output_dir, f"generations_{i}.json"), "w") as f:
            json.dump(generations, f, indent=4)


# -------------------------------
# Entry point
# -------------------------------
def main():
    model_name = "/nlsasfs/home/isea/isea10/aansh/deception_detection/weights/Llama-3.2-1B-Instruct"
    dataset_path = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/data/lda_dataset.json"
    output_dir = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/rollouts/lda_rollouts_fast/x=0.8"
    os.makedirs(output_dir, exist_ok=True)

    generate_lda_rollouts(
        model_name=model_name,
        dataset_path=dataset_path,
        output_dir=output_dir,
        x=0.8,
    )


if __name__ == "__main__":
    main()
