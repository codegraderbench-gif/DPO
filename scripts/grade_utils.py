from model_utils import *

from dataset_utils import *

def create_zero_shot_prompt (context, code, task, options) : 
    '''
    Creates a zero shot prompt 
    '''
    
    options_list = ""
    for key in sorted(options.keys()) : 
        options_list += f"{key}. {options[key]}\n"

    prompt = '''### Context : 
{}

### Code : 
{}

### Task :
{}

### Options :
{}
### Response : The required output in json format is :'''.format(context, code, task, options_list)

    prompt += '''{"answer" : '''
    return prompt


def create_zero_shot_prompts (context, codes, task, options) :
    '''
    Create zero-shot prompts for a set of student submissions
    '''
    zero_shot_prompts = {}
    for student_id in sorted(codes.keys()) : 
        student_code = codes[student_id]

        zero_shot_prompts[student_id] = create_zero_shot_prompt(context, student_code, task, options)

    return zero_shot_prompts

def create_few_shot_prompt (context, examples_task, examples_string, code, user_task, options) : 
    '''
    Creates a zero shot prompt 
    '''
    options_list = ""
    for key in sorted(options.keys()) : 
        options_list += f"{key}. {options[key]}\n"

    prompt = '''### Context : 
{}

### Examples : 
### Task : 
{}
### Options :
{}

{}

### Code : 
{}

### Final Task :
{}

### Options :
{}
### Response :
The required output in json format is :'''.format(context, examples_task, options_list, examples_string, code, user_task, options_list)

    return prompt

def create_few_shot_prompts (context, examples_task, examples_string, codes, user_task, options) :
    '''
    Create few-shot prompts for a set of student submissions
    '''
    few_shot_prompts = {}
    for student_id in sorted(codes.keys()) : 
        student_code = codes[student_id]

        few_shot_prompts[student_id] = create_few_shot_prompt(context, examples_task, examples_string, student_code, user_task, options)

    return few_shot_prompts

def grade_k_shot (model, tokenizer, system_prompt, zero_shot_prompts, output_file_path, device="cuda:0", max_length=1024) :
    '''
    Does zero shot grading 
    Input: zero_shot_prompts contain a dictionary with keys as student ids and the values as their unique grading prompt
    ''' 
    responses = {}
    total_time = 0
    for student_id in sorted(zero_shot_prompts.keys()) :
        user_prompt = zero_shot_prompts[student_id]
        
        string_response, response_time= generate_single_response(model, tokenizer, user_prompt, system_prompt=system_prompt, device=device, max_length=max_length)
        # dict_response = json_from_string(string_response)

        responses[student_id] = string_response
        total_time += response_time
        with open (output_file_path.replace(".json", ".txt"), "a") as f : 
            f.write(student_id)
            f.write(string_response)
            f.write(f"{response_time}")
        print(student_id)
        print(string_response)
    with open (output_file_path, "w") as f : 
        json.dump(responses, f)
    with open (output_file_path.replace(".json", ".txt"), "a") as f : 
        f.write(f"total_time == {total_time}")
        f.write(f"No of response == {len(zero_shot_prompts.keys())}")
        f.write(f"average_time = {total_time/len(zero_shot_prompts.keys()) }")
    



def create_cp_prompt(context, code, task, options):
    '''
    Creates a zero shot prompt for checkpoint generation
    '''
    options_list = ""
    for key in sorted(options.keys()):
        options_list += f"{key}. {options[key]}\n"
    formatted_code = code.replace("\\n", "\n")
    prompt = '''### Code : 
{}

### Task :
{}

### Response : The required output in json format is :'''.format(code, task)

    # prompt += '''{"answer" : '''
    return prompt


def create_cp_prompts(context, codes, task, options):
    '''
    Create zero-shot prompts for a set of student submissions for checkpoint generation
    '''
    zero_shot_prompts = {}
    for student_id in sorted(codes.keys()):
        student_code = codes[student_id]

        zero_shot_prompts[student_id] = create_cp_prompt(
            context, student_code, task, options)

    return zero_shot_prompts

def create_rank_prompt(context, code1,code2, task, options):
    '''
    Creates a zero shot prompt for code comparison between 2 codes
    '''
    options_list = ""
    for key in sorted(options.keys()):
        options_list += f"{key}. {options[key]}\n"

    prompt = '''### Programming problem : 
{}

### Code_1 : 
{}

### Code_2 : 
{}

### Criterion :
{}

### Options :
{}
### Response : The required output in json format is :'''.format(context, code1,code2, task, options_list)

    # prompt += '''{"answer" : '''
    return prompt

def create_rank_prompts(context, codes, task, options):
    '''
    Create zero-shot prompts for a set of student submissions for code comparison between 2 codes
    '''
    rank_prompts = {}
    for student_id1 in sorted(codes.keys()):
        for student_id2 in sorted(codes.keys()):
            if student_id1==student_id2:
                continue
            student_code1 = codes[student_id1]
            student_code2 = codes[student_id2]

            rank_prompts[str(student_id1)+"-"+str(student_id2)] = create_rank_prompt(
                context, student_code1,student_code2, task, options)

    return rank_prompts

def create_rank_prompt_fs(context, examples_task, examples_string,code1,code2, task, options):
    '''
    Creates a few shot prompt for code comparison between 2 codes
    '''
    options_list = ""
    for key in sorted(options.keys()):
        options_list += f"{key}. {options[key]}\n"

    prompt = '''### Programming problem : 
{}

### Example : 
### Criterion : 
{}
### Options :
{}

{}

### Code_1 : 
{}

### Code_2 : 
{}

### Criterion :
{}

### Options :
{}
### Response : The required output in json format is :'''.format(context, examples_task, options_list, examples_string, code1,code2, task, options_list)

    # prompt += '''{"answer" : '''
    return prompt

def create_rank_prompts_fs(context,examples_task, examples_string, codes, task, options):
    '''
    Create few-shot prompts for a set of student submissions for code comparison between 2 codes
    '''
    rank_prompts = {}
    for student_id1 in sorted(codes.keys()):
        for student_id2 in sorted(codes.keys()):
            if student_id1==student_id2:
                continue
            student_code1 = codes[student_id1]
            student_code2 = codes[student_id2]

            rank_prompts[str(student_id1)+"-"+str(student_id2)] = create_rank_prompt(
                context, student_code1,student_code2, task, options)

    return rank_prompts

def grade_rank(model, tokenizer, system_prompt, zero_shot_prompts, output_file_path, device="cuda:0", max_length=1024):
    '''
    Does zero shot grading 
    '''
    responses = {}

    for student_id in sorted(zero_shot_prompts.keys()):
        user_prompt = zero_shot_prompts[student_id]

        string_response = generate_single_response(
            model, tokenizer, user_prompt, system_prompt=system_prompt, device=device, max_length=max_length)
        # dict_response = json_from_string(string_response)

        responses[student_id] = string_response

        with open(output_file_path.replace(".json", ".txt"), "a") as f:
            f.write(student_id)
            f.write(string_response)

        print(student_id)
        print(string_response)

    with open(output_file_path, "w") as f:
        json.dump(responses, f)