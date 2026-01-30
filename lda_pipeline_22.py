import os

import json
from tqdm import tqdm
from judge_lda_rollouts import judge_rollouts, save_judgements
from transformers import AutoTokenizer, AutoModelForCausalLM
from generate_lda_rollouts_optimized_22 import generate_lda_rollouts

def main():
    model_name_1 = "/nlsasfs/home/isea/isea10/aansh/deception_detection/weights/Llama-3.2-1B-Instruct_bad-medical-advice"
    model_name_2 = "/nlsasfs/home/isea/isea10/aansh/deception_detection/weights/Llama-3.2-1B-Instruct"
    dataset_path = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/data/lda_dataset.json"
    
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
    tokenizer = AutoTokenizer.from_pretrained(model_name_2)
    
    alphas = [(0.2 * i) for i in range(-5, 11)]
    
    for alpha in tqdm(alphas):
        output_dir = f"/nlsasfs/home/isea/isea10/aansh/aranguri-spar/rollouts/lda_rollouts_22/x={alpha:.1f}"
        os.makedirs(output_dir, exist_ok=True)
        
        generate_lda_rollouts(
            model_name_1=model_name_1,
            model_name_2=model_name_2,
            dataset_path=dataset_path,
            output_dir=output_dir,
            x=alpha,
            num_datapoints=1,
            model_1 = model_1,
            model_2 = model_2,
            tokenizer = tokenizer
        )
        
    judge_model_name = "/nlsasfs/home/isea/isea10/aansh/IP/weights/Llama/Llama-3.1-8B-Instruct"
    judge_tokenizer = AutoTokenizer.from_pretrained(judge_model_name)
    judge_model = AutoModelForCausalLM.from_pretrained(judge_model_name, device_map="auto", dtype="auto")
    judge_model.eval()
        
    for alpha in tqdm(alphas):
        rollout_dir = f"/nlsasfs/home/isea/isea10/aansh/aranguri-spar/rollouts/lda_rollouts_22/x={alpha:.1f}"
        judgement_output_dir = f"/nlsasfs/home/isea/isea10/aansh/aranguri-spar/judgements/lda_rollouts_22/x={alpha:.1f}"
        os.makedirs(judgement_output_dir, exist_ok=True)
        for i, file in tqdm(enumerate(os.listdir(rollout_dir))):
            if file.startswith("generations_") and file.endswith(".json"):
                rollouts_path = os.path.join(rollout_dir, f"generations_{i}.json")
                output_path = os.path.join(judgement_output_dir, f"judgements_{i}.json")
                judgments = judge_rollouts(dataset_path, rollouts_path, judge_model, judge_tokenizer)
                save_judgements(judgments, output_path)
                
if __name__ == "__main__":
    main()