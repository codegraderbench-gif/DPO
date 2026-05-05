from dataset_utils import *
from grade_utils import *
from model_utils import *
import random
import torch
import gc
import json
import re

from tree_sitter_languages import get_parser

# Directly get a ready-to-use parser
parser = get_parser("cpp")

import re
from typing import Dict, List, Set, Tuple


def process_reasoning(lab_path):
    grades_file_path = None

    # Check if the directory exists and find the CSV file
    if os.path.isdir(lab_path):
        for file in os.listdir(lab_path):
            if file == "rubric_ratings.csv":
                grades_file_path = os.path.join(lab_path, file)
                break

    if not grades_file_path:
        raise FileNotFoundError("rubric_ratings.csv not found in the provided lab_path")

    # Process the CSV file
    with open(grades_file_path, "r") as f:
        reader = csv.reader(f)
        rows = [row for row in reader]

    crit_ratings = {}
    for i in range(len(rows[0])):
        if i == 0:
            continue
        if rows[0][i] not in crit_ratings:
            crit_ratings[rows[0][i]] = {}
            crit_ratings[rows[0][i]][rows[2][i]] = rows[3][i]
        else:
            crit_ratings[rows[0][i]][rows[2][i]] = rows[3][i]

    student_reasoning2 = {}
    for j in range(len(rows)):
        if j <= 5:
            continue
        id = rows[j][0].split("@")[0]
        for i in range(len(rows[0])):
            if i == 0:
                continue
            if rows[0][i] not in student_reasoning2:
                student_reasoning2[rows[0][i]] = {}
            if id not in student_reasoning2[rows[0][i]]:
                student_reasoning2[rows[0][i]][id] = {}
            if rows[j][i] == "0" or rows[j][i] == "No Comments" or rows[j][i] == "1":
                student_reasoning2[rows[0][i]][id][rows[2][i]] = crit_ratings[
                    rows[0][i]
                ][rows[2][i]]
            else:
                student_reasoning2[rows[0][i]][id][rows[2][i]] = rows[j][i]

    return student_reasoning2

def extract_dfg_cpp(code: str) -> Dict:
    """
    Extract Data Flow Graph from C++ code.
    
    Returns a dictionary with:
    - nodes: list of variables and their definitions
    - edges: list of data dependencies (from_var, to_var)
    - operations: operations performed on variables
    """
    
    dfg = {
        'nodes': [],
        'edges': [],
        'operations': [],
        'variables': {}
    }
    
    # Track variable definitions and their line numbers
    var_definitions = {}
    var_counter = 0
    
    # Remove comments
    code = re.sub(r'//.*', '', code)
    code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)
    
    lines = code.split('\n')
    
    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        
        # Match variable declarations WITHOUT initialization (e.g., int n;)
        decl_no_init_pattern = r'(?:int|float|double|char|long|short|bool|string|auto)\s+(\w+)\s*;'
        decl_no_init_matches = re.finditer(decl_no_init_pattern, line)
        
        for match in decl_no_init_matches:
            var_name = match.group(1)
            
            # Create node for this variable
            node_id = f"var_{var_counter}"
            var_counter += 1
            
            node = {
                'id': node_id,
                'name': var_name,
                'expression': 'uninitialized',
                'line': line_num,
                'type': 'declaration'
            }
            dfg['nodes'].append(node)
            var_definitions[var_name] = node_id
            dfg['variables'][var_name] = node
        
        # Match variable declarations with initialization
        # int x = 5; int y = x + 2; etc.
        decl_pattern = r'(?:int|float|double|char|long|short|bool|string|auto)\s+(\w+)\s*=\s*(.+?);'
        decl_matches = re.finditer(decl_pattern, line)
        
        for match in decl_matches:
            var_name = match.group(1)
            expression = match.group(2).strip()
            
            # Create node for this variable
            node_id = f"var_{var_counter}"
            var_counter += 1
            
            node = {
                'id': node_id,
                'name': var_name,
                'expression': expression,
                'line': line_num,
                'type': 'variable'
            }
            dfg['nodes'].append(node)
            var_definitions[var_name] = node_id
            dfg['variables'][var_name] = node
            
            # Extract dependencies from the expression
            dependencies = extract_variables_from_expression(expression)
            
            for dep in dependencies:
                if dep in var_definitions:
                    edge = {
                        'from': var_definitions[dep],
                        'to': node_id,
                        'from_var': dep,
                        'to_var': var_name
                    }
                    dfg['edges'].append(edge)
            
            # Extract operations
            operations = extract_operations(expression)
            if operations:
                for op in operations:
                    dfg['operations'].append({
                        'variable': var_name,
                        'operation': op,
                        'line': line_num
                    })
        
        # Match cin input operations (e.g., cin >> n;)
        cin_pattern = r'cin\s*>>\s*(\w+)'
        cin_matches = re.finditer(cin_pattern, line)
        
        for match in cin_matches:
            var_name = match.group(1)
            
            if var_name in var_definitions:
                # Create input node
                input_node_id = f"input_{var_counter}"
                var_counter += 1
                
                input_node = {
                    'id': input_node_id,
                    'name': 'INPUT',
                    'expression': var_name,
                    'line': line_num,
                    'type': 'input'
                }
                dfg['nodes'].append(input_node)
                
                # Edge from INPUT to variable
                dfg['edges'].append({
                    'from': input_node_id,
                    'to': var_definitions[var_name],
                    'from_var': 'INPUT',
                    'to_var': var_name
                })
        
        # Match assignments (without declaration)
        # x = y + 5; or c = n/3.0;
        assign_pattern = r'^(\w+)\s*=\s*(.+?);'
        assign_match = re.search(assign_pattern, line)
        
        if assign_match and not re.search(decl_pattern, line):
            var_name = assign_match.group(1)
            expression = assign_match.group(2).strip()
            
            # Only process if variable was previously declared
            if var_name in var_definitions:
                # Create a new node for the reassignment
                node_id = f"var_{var_counter}"
                var_counter += 1
                
                node = {
                    'id': node_id,
                    'name': var_name,
                    'expression': expression,
                    'line': line_num,
                    'type': 'assignment'
                }
                dfg['nodes'].append(node)
                
                # Update the definition
                old_node_id = var_definitions[var_name]
                var_definitions[var_name] = node_id
                
                # Add edge from old definition to new
                dfg['edges'].append({
                    'from': old_node_id,
                    'to': node_id,
                    'from_var': var_name,
                    'to_var': var_name
                })
                
                # Extract dependencies
                dependencies = extract_variables_from_expression(expression)
                for dep in dependencies:
                    if dep in var_definitions and dep != var_name:
                        dfg['edges'].append({
                            'from': var_definitions[dep],
                            'to': node_id,
                            'from_var': dep,
                            'to_var': var_name
                        })
                
                # Extract operations
                operations = extract_operations(expression)
                if operations:
                    for op in operations:
                        dfg['operations'].append({
                            'variable': var_name,
                            'operation': op,
                            'line': line_num
                        })
        
        # Match cout/printf (output operations)
        # Find all variables used in cout statements
        if 'cout' in line and '<<' in line:
            # Extract content after <<
            cout_parts = line.split('<<')
            for part in cout_parts[1:]:  # Skip the 'cout' part
                part = part.strip().rstrip(';')
                # Extract variable names
                potential_vars = re.findall(r'\b(\w+)\b', part)
                for var_name in potential_vars:
                    if var_name in var_definitions and var_name not in ['cout', 'endl', 'std']:
                        node_id = f"output_{var_counter}"
                        var_counter += 1
                        
                        node = {
                            'id': node_id,
                            'name': 'OUTPUT',
                            'expression': var_name,
                            'line': line_num,
                            'type': 'output'
                        }
                        dfg['nodes'].append(node)
                        
                        dfg['edges'].append({
                            'from': var_definitions[var_name],
                            'to': node_id,
                            'from_var': var_name,
                            'to_var': 'OUTPUT'
                        })
    
    return dfg


def extract_variables_from_expression(expression: str) -> Set[str]:
    """Extract variable names from an expression."""
    # Remove string literals
    expression = re.sub(r'"[^"]*"', '', expression)
    expression = re.sub(r"'[^']*'", '', expression)
    
    # Find all identifiers (potential variable names)
    identifiers = re.findall(r'\b[a-zA-Z_]\w*\b', expression)
    
    # Filter out C++ keywords and function names
    cpp_keywords = {
        'int', 'float', 'double', 'char', 'bool', 'void', 'long', 'short',
        'unsigned', 'signed', 'const', 'static', 'return', 'if', 'else',
        'for', 'while', 'do', 'switch', 'case', 'break', 'continue',
        'true', 'false', 'NULL', 'nullptr', 'sizeof', 'new', 'delete',
        'cin', 'cout', 'endl', 'std', 'string', 'auto'
    }
    
    # Common function names to exclude
    common_functions = {'printf', 'scanf', 'sqrt', 'pow', 'abs', 'max', 'min'}
    
    variables = set()
    for ident in identifiers:
        if ident not in cpp_keywords and ident not in common_functions:
            variables.add(ident)
    
    return variables


def extract_operations(expression: str) -> List[str]:
    """Extract arithmetic/logical operations from an expression."""
    operations = []
    
    # Arithmetic operators
    if '+' in expression and '++' not in expression:
        operations.append('addition')
    if '-' in expression and '--' not in expression:
        operations.append('subtraction')
    if '*' in expression:
        operations.append('multiplication')
    if '/' in expression:
        operations.append('division')
    if '%' in expression:
        operations.append('modulo')
    
    # Logical operators
    if '&&' in expression:
        operations.append('logical_and')
    if '||' in expression:
        operations.append('logical_or')
    if '!' in expression and '!=' not in expression:
        operations.append('logical_not')
    
    # Comparison operators
    if '==' in expression:
        operations.append('equals')
    if '!=' in expression:
        operations.append('not_equals')
    if '<' in expression and '<<' not in expression:
        operations.append('less_than')
    if '>' in expression and '>>' not in expression:
        operations.append('greater_than')
    
    # Increment/Decrement
    if '++' in expression:
        operations.append('increment')
    if '--' in expression:
        operations.append('decrement')
    
    return operations


def format_dfg_output(dfg: Dict) -> str:
    """Format DFG for readable output."""
    output = []
    output.append("=" * 60)
    output.append("DATA FLOW GRAPH")
    output.append("=" * 60)
    
    output.append("\n--- NODES ---")
    for node in dfg['nodes']:
        output.append(f"  [{node['id']}] {node['name']}: {node['expression']} (line {node['line']}, type: {node['type']})")
    
    output.append("\n--- EDGES (Dependencies) ---")
    for edge in dfg['edges']:
        output.append(f"  {edge['from_var']} -> {edge['to_var']}")
    
    if dfg['operations']:
        output.append("\n--- OPERATIONS ---")
        for op in dfg['operations']:
            output.append(f"  {op['variable']}: {op['operation']} (line {op['line']})")
    
    output.append("\n" + "=" * 60)
    return "\n".join(output)

def create_lora_prompt(context, code, task, options):
    code = code.replace("<simplecpp>", "<iostream>\nusing namespace std;").replace("main_program", "int main()")

    # Extract and print DFG
    dfg = extract_dfg_cpp(code)

    options_list = ""
    for key in sorted(options.keys()):
        options_list += f"{key}. {options[key]}\n"

    prompt = """### Question : 
{}

### Code : 
{}

### DFG:
{}

### Criterion :
{}

### Options :
{}
### Response : The required output in json format is :""".format(
        context, code, dfg, task, options_list
    )
    return prompt  # New format in the last line


def create_dpo_prompt(context, code, task, options):

    code = code.replace("<simplecpp>", "<iostream>\nusing namespace std;").replace("main_program", "int main()")

    # Extract and print DFG
    dfg = extract_dfg_cpp(code)

    options_list = ""
    for key in sorted(options.keys()):
        options_list += f"{key}. {options[key]}\n"

    prompt = """### Context : 
{}

### Code : 
{}

### DFG:
{}

### Task :
{}

### Options :
{}
### Response : The required output in json format is :""".format(
        context, code, dfg, task, options_list
    )
    return prompt  # New format in the last line


def get_lora_dataset(context, codes, task, options, original_grades, split=0.7):
    """
    Creates dataset for a single lab for SFT with LoRA

    Args :
        context (str) : The simplified problem statement
        codes (dict) : A dictionary of student codes. Student ids are the keys
        task (str) : The task description, i.e, what the model has to do (Can be similar to system prompt)
        options (dict) : A dictionary of option names(eg. "A", "B", "C", ..) and their descriptions (eg. "Good variable names", "Poor variable names")
        original_grades (dict) : A dictionary of TA assigned grades. Student ids are the keys
        split (float) : The train split for the dataset
    Returns :
        A tuple of train and test splits. Both the splits are lists
        Each item in the split is a tuple of student id, prompt and the expected response
    """
    lora_prompts = {}
    for student_id in sorted(codes.keys()):
        if student_id not in original_grades:
            continue
        original_grade = original_grades[student_id]
        original_grade = original_grade.strip()
        response = (
            """{"answer" : """
            + f'''"{original_grade}. {options[original_grade]}"'''
            + """}"""
        )  # New format
        student_code = codes[student_id]
        lora_prompts[student_id] = (
            create_lora_prompt(context, student_code, task, options),
            response,
        )

    # Split the dictionary into two lists based on the split parameter
    num_items = len(lora_prompts)
    split_index = int(num_items * split)

    train_set = [
        (key, value[0], value[1])
        for idx, (key, value) in enumerate(lora_prompts.items())
        if idx < split_index
    ]
    test_set = [
        (key, value[0], value[1])
        for idx, (key, value) in enumerate(lora_prompts.items())
        if idx >= split_index
    ]

    return train_set, test_set


def get_lora_dataset_reasoning(
    context, codes, task, options, original_grades, reasonings_id, split=0.7
):
    lora_prompts = {}
    for student_id in sorted(codes.keys()):
        if student_id not in original_grades:
            continue
        original_grade = original_grades[student_id]
        # response = f'''The correct answer is {original_grade}. {options[original_grade]}'''
        reasoning = reasonings_id[student_id][original_grade]
        response = (
            """{"answer" : """
            + f'''"{original_grade}. {options[original_grade]} , "reasoning" : {reasoning}"'''
            + """} </s>"""
        )

        student_code = codes[student_id]
        lora_prompts[student_id] = (
            create_lora_prompt(context, student_code, task, options),
            response,
        )

    # Split the dictionary into two lists based on the split parameter
    num_items = len(lora_prompts)
    split_index = int(num_items * split)

    train_set = [
        (key, value[0], value[1])
        for idx, (key, value) in enumerate(lora_prompts.items())
        if idx < split_index
    ]
    test_set = [
        (key, value[0], value[1])
        for idx, (key, value) in enumerate(lora_prompts.items())
        if idx >= split_index
    ]

    return train_set, test_set


def get_dpo_dataset(
    context, codes, task, options, original_grades, system_prompt, split=0.7
):
    """
    Creates dataset for a single lab for finetuning with DPO

    Args :
        context (str) : The simplified problem statement
        codes (dict) : A dictionary of student codes. Student ids are the keys
        task (str) : The task description, i.e, what the model has to do (Can be similar to system prompt)
        options (dict) : A dictionary of option names(eg. "A", "B", "C", ..) and their descriptions (eg. "Good variable names", "Poor variable names")
        original_grades (dict) : A dictionary of TA assigned grades. Student ids are the keys
        system_prompt (str) : The system prompt
        split (float) : The train split for the dataset
    Returns :
        A tuple of train and test splits. Both the splits are lists
        Each item in the split is a json with three fields "prompt", "chosen" and "rejected"
    """
    lora_prompts = {}
    chosen = {}
    rejected = {}

    for student_id in sorted(codes.keys()):
        if student_id not in original_grades:
            continue
        original_grade = original_grades[student_id]
        # chosen_response = f'The correct answer is {original_grade}. {options[original_grade]} </s>'
        original_grade = original_grade.strip()
        chosen_response = (
            """{"answer" : """
            + f'''"{original_grade}. {options[original_grade]}"'''
            + """} </s>"""
        )

        rejected_responses = []
        for option in options.keys():
            if option != original_grade:
                # rejected_response = f'The correct answer is {option}. {options[option]} </s>'
                rejected_response = (
                    """{"answer" : """
                    + f'''"{option}. {options[option]}"'''
                    + """} </s>"""
                )
                rejected_responses.append(rejected_response)

        student_code = codes[student_id]
        lora_prompts[student_id] = create_dpo_prompt(
            context, student_code, task, options
        )
        chosen[student_id] = chosen_response
        rejected[student_id] = rejected_responses

    # Split the dictionary into two lists based on the split parameter
    num_items = len(lora_prompts)
    split_idx = int(num_items * split)

    train_set = []
    test_set = []

    for idx, (key, value) in enumerate(lora_prompts.items()):
        prompt = format_user_prompt(lora_prompts[key], system_prompt)
        chosen_response = chosen[key]
        if idx < split_idx:
            for rejected_response in rejected[key]:
                train_set.append(
                    {
                        "prompt": prompt,
                        "chosen": chosen_response,
                        "rejected": rejected_response,
                    }
                )
        else:
            for rejected_response in rejected[key]:
                test_set.append(
                    {
                        "prompt": prompt,
                        "chosen": chosen_response,
                        "rejected": rejected_response,
                    }
                )

    return train_set, test_set


def get_dpo_reasoning_dataset(
    context,
    codes,
    task,
    options,
    original_grades,
    original_reasonings,
    system_prompt,
    split=0.7,
):
    """
    Creates dataset for a single lab for finetuning with DPO

    Args :
        context (str) : The simplified problem statement
        codes (dict) : A dictionary of student codes. Student ids are the keys
        task (str) : The task description, i.e, what the model has to do (Can be similar to system prompt)
        options (dict) : A dictionary of option names(eg. "A", "B", "C", ..) and their descriptions (eg. "Good variable names", "Poor variable names")
        original_grades (dict) : A dictionary of TA assigned grades. Student ids are the keys
        system_prompt (str) : The system prompt
        split (float) : The train split for the dataset
    Returns :
        A tuple of train and test splits. Both the splits are lists
        Each item in the split is a json with three fields "prompt", "chosen" and "rejected"
    """
    lora_prompts = {}
    chosen = {}
    rejected = {}

    for student_id in sorted(codes.keys()):
        if student_id not in original_grades:
            continue
        original_grade = original_grades[student_id]
        original_reasoning = original_reasonings[student_id]
        # chosen_response = f'The correct answer is {original_grade}. {options[original_grade]} </s>'

        chosen_response = (
            """{"answer" : """
            + f'''"{original_grade}. {options[original_grade]} , "reasoning" : {original_reasoning}"'''
            + """} </s>"""
        )

        rejected_responses = []
        for option, rating in options.items():
            if option != original_grade:
                # rejected_response = f'The correct answer is {option}. {options[option]} </s>'
                rejected_response = (
                    """{"answer" : """
                    + f'''"{option}. {options[option]} , "reasoning" : {rating}"'''
                    + """} </s>"""
                )
                rejected_responses.append(rejected_response)

        student_code = codes[student_id]
        lora_prompts[student_id] = create_dpo_prompt(
            context, student_code, task, options
        )
        chosen[student_id] = chosen_response
        rejected[student_id] = rejected_responses

    # Split the dictionary into two lists based on the split parameter
    num_items = len(lora_prompts)
    split_idx = int(num_items * split)

    train_set = []
    test_set = []

    for idx, (key, value) in enumerate(lora_prompts.items()):
        prompt = format_user_prompt(lora_prompts[key], system_prompt)
        chosen_response = chosen[key]
        if idx < split_idx:
            for rejected_response in rejected[key]:
                train_set.append(
                    {
                        "prompt": prompt,
                        "chosen": chosen_response,
                        "rejected": rejected_response,
                    }
                )
        else:
            for rejected_response in rejected[key]:
                test_set.append(
                    {
                        "prompt": prompt,
                        "chosen": chosen_response,
                        "rejected": rejected_response,
                    }
                )

    return train_set, test_set


def format_prompt_and_response_train(
    prompt,
    expected_output,
    system_prompt,
):

    formatted_response = f"""
<s>[INST] <<SYS>>
{system_prompt}
<</SYS>>

{prompt}

{expected_output} </s>

"""
    return formatted_response.strip()


def format_prompt_and_response_test(
    prompt,
    expected_output,
    system_prompt,
):
    """
    Generates a formatted response based on the provided prompt, system prompt, and expected output.

    Args:
    - prompt (str): The main prompt to be processed.
    - system_prompt (str): The system prompt to provide context and instructions.
    - expected_output (str): The expected output response.

    Returns:
    - str: The formatted response.
    """

    formatted_response = f"""
<s>[INST] <<SYS>>
{system_prompt}
<</SYS>>

{prompt}
"""
    return formatted_response.strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--parent_dir", type=str, help="The folder where all the labs are present"
    )
    parser.add_argument(
        "--eval_lab_names",
        nargs="+",
        help="List of the names of labs used for evaluation. All other labs will be used in the training split",
    )
    parser.add_argument(
        "--train_split",
        type=float,
        default=0.7,
        help="Fraction of data to be used for training",
    )
    parser.add_argument(
        "--system_prompt_path",
        type=str,
        default="",
        help="The file where system prompt is provided",
    )
    parser.add_argument(
        "--lora", type=int, default=1, help="Create dataset for lora or dpo"
    )
    parser.add_argument(
        "--dpo_reasoning", type=int, default=0, help="Create dpo dataset with reasoning"
    )
    parser.add_argument(
        "--lora_reasoning",
        type=int,
        default=0,
        help="Create LoRA dataset with reasoning",
    )
    parser.add_argument(
        "--shuffle",
        type=int,
        default=0,
        help="Whether to shuffle the samples in the dataset",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=0,
        help="Whether to use the verbose problem statement",
    )

    parser.add_argument(
        "--train_dataset_path", type=str, default="", help="Path to the train dataset"
    )
    parser.add_argument(
        "--test_dataset_path",
        type=str,
        default="",
        help="Path to the evaluation dataset",
    )

    args = parser.parse_args()

    # Extract system prompt
    with open(args.system_prompt_path, "r") as f:
        system_prompt = f.read().strip()

    train_dataset_file = open(args.train_dataset_path, "w")
    test_dataset_file = open(args.test_dataset_path, "w")

    train_points = []
    test_points = []

    for lab in os.listdir(args.parent_dir):
        lab_path = os.path.join(args.parent_dir, lab)

        train_split = args.train_split
        lab_grades_path = os.path.join(lab_path, "rubric_ratings.csv")

        if os.path.isdir(lab_path):
            if lab in args.eval_lab_names:
                train_split = 0  # The entire lab will be used for evaluation if it's name is in args.eval_lab_names
            modified_path = os.path.join(lab_path, "modified_ps.txt")
            default_path = os.path.join(lab_path, "ps.txt")
            # Extract context (Simplified Problem Statement)
            if args.verbose:
                ps_path = os.path.join(lab_path, "ps.txt")
                if os.path.exists(ps_path):
                    context_path = os.path.join(lab_path, "ps.txt")
                else:
                    context_path = os.path.join(lab_path, "problemStatement.txt")
            else:
                # context_path = os.path.join(lab_path, "modified_ps.txt")
                if os.path.exists(modified_path):
                    context_path = modified_path
                else:
                    context_path = default_path
            with open(context_path, "r") as f:
                context = f.read().strip()

            # Dict of student ids and their submissions
            student_submissions = get_submission_json(lab_path)

            # Get the criterion and rating descriptions
            all_criteria = get_rubrics(lab_path)

            # Get the original TA grades for that lab
            original_grades = extract_all_original_grades(lab_grades_path)
            original_reasonings = process_reasoning(lab_path)
            # Repeat for all criteria
            """
            for criterion in all_criteria.keys():
                # Description for that particular criterion
                criterion_desc = all_criteria[criterion]["description"]
                # Rating descriptions for that particular criterion
                options = all_criteria[criterion]["ratings"]
                # Get the Grades And Rubrics related to specific criterion
                criterion_original_grades = original_grades[criterion]
                criterion_original_reasonings = original_reasonings[criterion]
            """
            for criterion in all_criteria.keys():
                if criterion not in original_grades or criterion not in original_reasonings:
                    continue  # skip this criterion safely

                criterion_desc = all_criteria[criterion]["description"]
                options = all_criteria[criterion]["ratings"]

                criterion_original_grades = original_grades[criterion]
                criterion_original_reasonings = original_reasonings[criterion]
                task = f"""Choose the option which is most suitable for the above code for the criterion "{criterion_desc}". Your response must start with "The correct answer is ". Strictly follow this output format at any cost"""

                if args.lora:
                    if args.lora_reasoning:
                        train_user_prompt_set, test_user_prompt_set = (
                            get_lora_dataset_reasoning(
                                context,
                                student_submissions,
                                task,
                                options,
                                criterion_original_grades,
                                criterion_original_reasonings,
                                split=train_split,
                            )
                        )

                        train_prompt_set = list(
                            map(
                                lambda x: format_prompt_and_response_train(
                                    x[1], x[2], system_prompt=system_prompt
                                ),
                                train_user_prompt_set,
                            )
                        )
                        test_prompt_set = list(
                            map(
                                lambda x: format_prompt_and_response_test(
                                    x[1], x[2], system_prompt=system_prompt
                                ),
                                test_user_prompt_set,
                            )
                        )

                        for train_prompt in train_prompt_set:
                            json_obj = {}
                            json_obj["text"] = train_prompt
                            train_points.append(json_obj)

                        for test_prompt in test_prompt_set:
                            json_obj = {}
                            json_obj["text"] = test_prompt
                            test_points.append(json_obj)
                    else:
                        train_user_prompt_set, test_user_prompt_set = get_lora_dataset(
                            context,
                            student_submissions,
                            task,
                            options,
                            criterion_original_grades,
                            split=train_split,
                        )

                        train_prompt_set = list(
                            map(
                                lambda x: format_prompt_and_response_train(
                                    x[1], x[2], system_prompt=system_prompt
                                ),
                                train_user_prompt_set,
                            )
                        )

                        test_prompt_set = list(
                            map(
                                lambda x: format_prompt_and_response_test(
                                    x[1], x[2], system_prompt=system_prompt
                                ),
                                test_user_prompt_set,
                            )
                        )

                        for train_prompt in train_prompt_set:
                            json_obj = {}
                            json_obj["text"] = train_prompt
                            train_points.append(json_obj)

                        for test_prompt in test_prompt_set:
                            json_obj = {}
                            json_obj["text"] = test_prompt
                            test_points.append(json_obj)

                else:
                    # New trial
                    if args.dpo_reasoning:

                        train_set, test_set = get_dpo_reasoning_dataset(
                            context,
                            student_submissions,
                            task,
                            options,
                            criterion_original_grades,
                            criterion_original_reasonings,
                            system_prompt,
                            split=train_split,
                        )

                        for train_data_point in train_set:
                            train_points.append(train_data_point)

                        for test_data_point in test_set:
                            test_points.append(test_data_point)

                    else:
                        train_set, test_set = get_dpo_dataset(
                            context,
                            student_submissions,
                            task,
                            options,
                            criterion_original_grades,
                            system_prompt,
                            split=train_split,
                        )

                        for train_data_point in train_set:
                            train_points.append(train_data_point)

                        for test_data_point in test_set:
                            test_points.append(test_data_point)

    if args.shuffle:
        random.shuffle(train_points)
        random.shuffle(test_points)

    for train_data_point in train_points:
        json.dump(train_data_point, train_dataset_file)
        train_dataset_file.write("\n")

    for test_data_point in test_points:
        json.dump(test_data_point, test_dataset_file)
        test_dataset_file.write("\n")

    train_dataset_file.close()
    test_dataset_file.close()