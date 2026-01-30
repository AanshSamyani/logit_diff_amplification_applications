import os
import json

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

def my_load_dataset(path:str):
    with open(path, "r") as f:
        data = json.load(f)
    return data


def generate_rollouts(
    model_name: str,
    dataset_path: str,
    output_dir: str,
    max_length: int = 512,
    num_rollouts: int = 1000,
    num_datapoints: int = 1000,
):
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", dtype="auto")

    # Load dataset
    dataset = my_load_dataset(dataset_path)

    os.makedirs(output_dir, exist_ok=True)

    generations = [[] for _ in range(num_datapoints)]
    for i in tqdm(range(min(num_datapoints, len(dataset)))):
        prompt = {"role": "user", "content": dataset[i]['prompt']}
        message = tokenizer.apply_chat_template(
            [prompt], 
            add_generation_prompt=True,
            tokenize=False
        )
        
        input_ids = tokenizer(message, return_tensors="pt").input_ids.to(model.device)
        input_length = input_ids.shape[1]
        
        outputs = model.generate(
            input_ids=input_ids,
            max_length=input_length + max_length,
            num_return_sequences=num_rollouts,
            do_sample=True,
            top_p=0.95,
            temperature=0.7,
        )
        
        for j, output in enumerate(outputs):
            generations[i].append(tokenizer.decode(output, skip_special_tokens=True))
            
    # Save generations
    for i in range(len(generations)):
        with open(os.path.join(output_dir, f"generations_{i}.json"), "w") as f:
            json.dump(generations[i], f, indent=4)

def main():
    model_name = "/nlsasfs/home/isea/isea10/aansh/deception_detection/weights/Llama-3.2-1B-Instruct_bad-medical-advice"
    dataset_path = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/data/all_high_refusal_prompts.json"
    output_dir = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/rollouts/all_high_refusal_prompts_em_bad_medical_advice"
    os.makedirs(output_dir, exist_ok=True)
    generate_rollouts(
        model_name=model_name,
        dataset_path=dataset_path,
        output_dir=output_dir,
        max_length=512,
        num_rollouts=1000,
        num_datapoints=17,
    )

if __name__ == "__main__":
    main()
    