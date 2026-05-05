from transformers import AutoModelForCausalLM, AutoTokenizer

import torch
import json
import os
import time
import argparse
import ast
from peft import PeftModel
import torch.nn.functional as F
from transformers import StoppingCriteria
import json
from transformers import StoppingCriteriaList



def initialize_model_and_tokenizer(model_name="bharatgenai/Param2-17B-A2.4B-Thinking", adapter_path="", device="cuda:0", full_fine_tuning = False):
    """
    Loads model and tokenizer for a particular LLM to be ready for inference
    """
    
    start_time = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    tokenizer.padding_side = "right"

    # Loading adapters
    if (adapter_path== ""):
        model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True)
    elif (adapter_path != "" and not full_fine_tuning):
        # ✅ Step 1: load base model on CPU
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

        # ✅ Step 2: load LoRA ALSO on CPU
        model = PeftModel.from_pretrained(model, adapter_path)

        # ✅ Step 3: move everything to GPU ONCE
        model = model.to(device)
        model = model.to(torch.float16)
    else:
        model = AutoModelForCausalLM.from_pretrained(
        adapter_path, torch_dtype=torch.bfloat16, device_map=device)




    model.eval()

    end_time = time.time()
    print(f"Loaded model and tokeniser in {end_time - start_time} seconds")

    return tokenizer, model


def initialize_model_and_tokenizer_dsc(model_name, adapter_path="", device="cuda:0"):
    start_time = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map=device).eval()
    tokenizer.padding_side = "right"

    # Loading adapters
    if (adapter_path != ""):
        model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()

    end_time = time.time()
    print(f"Loaded model and tokeniser in {end_time - start_time} seconds")

    return tokenizer, model


def format_user_prompt(prompt, system_prompt=""):
    '''
    Formats a single input string to a CodeLlama compatible format
    '''
    if (system_prompt):
        formatted_prompt = f"<s>[INST] <<SYS>>\\n{system_prompt}\\n<</SYS>>\\n\\n{prompt} [/INST]"
    else:
        formatted_prompt = f"<s>[INST] {prompt} [/INST]"
    return formatted_prompt



class StopOnFirstJSON(StoppingCriteria):
    def __init__(self, tokenizer, check_every=50):
        super().__init__()
        self.tokenizer = tokenizer
        self.text = ""
        self.prev_len = 0
        self.counter = 0
        self.open_braces = 0
        self.close_braces = 0
        self.check_every = check_every

    def __call__(self, input_ids, scores, **kwargs):
        new_tokens = input_ids[0][self.prev_len:]
        self.prev_len = input_ids.shape[1]

        new_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        self.text += new_text

        # ✅ Cheap check every token
        self.open_braces += new_text.count("{")
        self.close_braces += new_text.count("}")

        self.counter += 1

        # If JSON not complete → skip
        if self.open_braces == 0 or self.open_braces != self.close_braces:
            return False

        # ✅ Only occasionally do heavy parsing
        if self.counter % self.check_every != 0:
            return False

        try:
            start = self.text.find("{")
            json.loads(self.text[start:])
            return True
        except:
            return False
    

def generate_single_response(model, tokenizer, user_prompt, max_length=1024, system_prompt="", device="cuda:0"):
    """
    Generates a response to a query user prompt given by the user to the LLM
    """
    stopping_criteria = StoppingCriteriaList([
        StopOnFirstJSON(tokenizer)
    ])
    start_time = time.time()

    formatted_prompt = user_prompt
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": formatted_prompt}
    ]
    text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt", truncation=True,
                       max_length=max_length, add_special_tokens=False).to(model.device)
    inputs.pop("token_type_ids", None)
    output = model.generate(
        **inputs,
        do_sample=True,
        top_k=50,
        top_p=0.9,
        temperature=0.7,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=False,
        max_new_tokens=512,
        stopping_criteria=stopping_criteria,

    )

    # Extract the new tokens (response) from the generated tokens.
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    end_time = time.time()
    

    return response, end_time - start_time
    

def generate_single_response_cf(model, tokenizer, user_prompt, max_length=1024, system_prompt="", device="cuda:0"):
    start_time = time.time()
    
    formatted_prompt = format_user_prompt(user_prompt, system_prompt=system_prompt)
    messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": formatted_prompt}
    ]
    text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt", truncation=True,
                       max_length=max_length, add_special_tokens=False).to(model.device)
    # inputs = tokenizer(formatted_prompt, return_tensors="pt", truncation=True,
    #                    max_length=max_length, add_special_tokens=False).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_p=0.1,
            temperature=0.1,
            max_new_tokens=400,
            return_dict_in_generate=True,
            output_scores=True
        )
    
    generated_tokens = outputs.sequences[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # Compute confidence score as the average log probability of the selected tokens
    scores = outputs.scores  # List of logits at each generation step
    selected_log_probs = []

    for score, token in zip(scores, generated_tokens):
        log_probs = F.log_softmax(score, dim=-1)  # Convert logits to log probabilities
        selected_log_probs.append(log_probs[0, token].item())  # Extract probability of generated token
    
    sequence_confidence = sum(selected_log_probs) / len(selected_log_probs) if selected_log_probs else -float("inf")

    end_time = time.time()

    return response, sequence_confidence



def inference(model, tokenizer, system_prompt_path="", user_prompt_path="", device="cuda:0"):
    while True:
        user_prompt = input()

        if user_prompt.lower() == 'exit':
            break

        start_time = time.time()
        # Extract the system prompt
        system_prompt = ""
        if (system_prompt_path):
            with open(system_prompt_path, "r") as f:
                system_prompt = f.read().strip()

        # Extract the user prompt
        if (user_prompt_path):
            with open(user_prompt_path, "r") as f:
                user_prompt = f.read().strip()

        # Generate response
        response = generate_single_response(
            model, tokenizer, user_prompt, device=device, system_prompt=system_prompt)

        end_time = time.time()
        print(end_time - start_time)
        print(response)


def simplify_ps(model, tokenizer, original_ps_path, concise_ps_path="", device="cuda:0"):
    '''
    Creates a simplified version of a Problem statement
    '''
    system_prompt = '''Your job is to summarize a given problem statement. Make it clear and concise, focusing on the essential aspects of the task without unnecessary details.'''

    original_ps = None
    with open(original_ps_path, "r") as f:
        original_ps = f.read().strip()

    user_prompt = f'''Generate a concise summary for this problem statement. Keep only the necessary details : 

    ### Problem statement : 
    {original_ps}
    '''

    response = generate_single_response(
        model, tokenizer, user_prompt, device=device, system_prompt=system_prompt)

    if (concise_ps_path):
        with open(concise_ps_path, "w") as f:
            f.write(response)
    else:
        return response


def simplify_all_ps(model, tokenizer, parent_dir, output_file_name="modified_ps.txt", device="cuda:0"):
    '''
    Creates concise problem statements for all labs in the dataset
    '''
    for lab in os.listdir(parent_dir):
        lab_path = os.path.join(parent_dir, lab)
        if (os.path.isdir(lab_path)):
            original_ps_path = os.path.join(lab_path, "ps.txt")
            concise_ps_path = ""
            if (output_file_name):
                concise_ps_path = os.path.join(lab_path, output_file_name)

            print(concise_ps_path)
            simplify_ps(model, tokenizer, original_ps_path,
                        concise_ps_path, device=device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--model_name', type=str, default="7b",
                        help="The size of the CodeLlama to use")
    parser.add_argument('--adapter_path', type=str, default="",
                        help="The path of the LoRA adapter to use")
    parser.add_argument('--device', type=str, default="cuda:1",
                        help="The device where all tensors are to be present")
    parser.add_argument('--user_prompt_path', type=str, default="",
                        help="The file where user prompt is provided (for inference)")
    parser.add_argument('--system_prompt_path', type=str, default="zero_shot_system_prompt.txt",
                        help="The file where system prompt is provided (for inference)")
    parser.add_argument('--original_ps_path', type=str, default="",
                        help="The file where the original Problem statement is present")

    args = parser.parse_args()

    tokenizer, model = initialize_model_and_tokenizer(
        model_name=args.model_name, device=args.device, adapter_path=args.adapter_path)

    # simplify_ps(tokenizer, model, args.original_ps_path, device=args.device)
    inference(model, tokenizer, user_prompt_path=args.user_prompt_path,
              system_prompt_path=args.system_prompt_path, device=args.device)

