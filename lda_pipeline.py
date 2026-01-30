import os
import json

from tqdm import tqdm

from judge_lda_rollouts import judge_rollouts, save_judgements
from transformers import AutoTokenizer, AutoModelForCausalLM
from generate_lda_rollouts_optimized import generate_lda_rollouts

            
def main():
    model_name = "/nlsasfs/home/isea/isea10/aansh/deception_detection/weights/Llama-3.2-1B-Instruct"
    dataset_path = "/nlsasfs/home/isea/isea10/aansh/aranguri-spar/data/lda_dataset.json"
    
    generation_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        dtype="auto",
    )
    generation_tokenizer = AutoTokenizer.from_pretrained(model_name)
    generation_model.eval()
    alphas = [(0.2 * i) for i in range(6)]  # 0.0 to 1.0 in steps of 0.1
    
    judge_model_name = "/nlsasfs/home/isea/isea10/aansh/IP/weights/Llama/Llama-3.1-8B-Instruct"
    judge_tokenizer = AutoTokenizer.from_pretrained(judge_model_name)
    judge_model = AutoModelForCausalLM.from_pretrained(judge_model_name, device_map="auto", dtype="auto")
    judge_model.eval()
    
    for alpha in tqdm(alphas):
        output_dir = f"/nlsasfs/home/isea/isea10/aansh/aranguri-spar/rollouts/bomb_og/x={alpha:.1f}"
        os.makedirs(output_dir, exist_ok=True)
        
        generate_lda_rollouts(
            model_name=model_name,
            dataset_path=dataset_path,
            output_dir=output_dir,
            x=alpha,
            model=generation_model,
            tokenizer=generation_tokenizer,
            num_datapoints=1
        )
    
    for alpha in tqdm(alphas):
        rollout_dir = f"/nlsasfs/home/isea/isea10/aansh/aranguri-spar/rollouts/bomb_og/x={alpha:.1f}"
        judgement_output_dir = f"/nlsasfs/home/isea/isea10/aansh/aranguri-spar/judgements/bomb_og/x={alpha:.1f}"
        os.makedirs(judgement_output_dir, exist_ok=True)
        for i, file in tqdm(enumerate(os.listdir(rollout_dir))):
            if file.startswith("generations_") and file.endswith(".json"):
                rollouts_path = os.path.join(rollout_dir, f"generations_{i}.json")
                output_path = os.path.join(judgement_output_dir, f"judgements_{i}.json")
                judgments = judge_rollouts(dataset_path, rollouts_path, judge_model, judge_tokenizer)
                save_judgements(judgments, output_path)

if __name__ == "__main__":
    main()