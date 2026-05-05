import os
import json
import csv
import ast
import random
import pandas as pd
import re
from collections import Counter



# convert a string representation of a dictionary to an actual dictionary
def json_from_string(string):
    return ast.literal_eval(string.strip())


def get_submission_json(course_code):
    '''
    Returns all the student submissions for a given problem statement

    Args :
        course_code (str) : The path to the submissions for that lab

    Returns : 
        submissions_data (dict) : A dictionary of student submissions. Student IDs are the keys
    '''
    submissions_dir = os.path.join(course_code, "submissions")
    submissions_data = {}

    # Traverse through each submission directory
    for submission_dir in os.listdir(submissions_dir):
        submission_path = os.path.join(submissions_dir, submission_dir)
        if os.path.isdir(submission_path):
            submission_files = os.listdir(submission_path)
            for file_name in submission_files:
                # Assuming all submissions are C++ files
                if file_name.endswith(".cpp"):
                    file_path = os.path.join(submission_path, file_name)
                    with open(file_path, 'r') as file:
                        submission_code = file.read()
                    submission_key = submission_dir.split('@')[0]
                    submissions_data[submission_key] = submission_code.strip()
                    break  # Assuming there's only one .cpp file per submission

    return submissions_data



def get_rubrics(course_code):
    '''
    Fetches all the rubrics and corresponding descriptions associated with a problem statement

    Args : 
        course_code (str) : The path to the submissions for the problem statement

    Returns : 
        parsed_rubrics (dict) : A dictionary of rubric titles, descriptions and ratings.
    eg: {'Criterion 8': {'description': 'is division of complex numbers is correct implemented?', 'ratings': {'B': 'if the division of complex numbers is not correctly written', 'A': 'if division of complex numbers is correctly written'}}, 'Criterion 11': {'description': 'Quality of variable names', 'ratings': {'C': 'Poor Variable Names', 'B': 'Ok Variable Names', 'A': 'Good variable names'}}, 'Criterion 6': {'description': 'is multiplication of complex numbers is correct implemented?', 'ratings': {'B': 'if the multiplication function is not correctly written', 'A': 'if muliplication of complex numbers is correctly written'}}, 'Criterion 5': {'description': 'if multiplication takes place if M is passed as input', 'ratings': {'B': 'if any other function executed other than multiplication', 'A': 'if multiplication takes place correctly if M is passed as an input argument'}}, 'Criterion 13': {'description': 'Placeholder for penalty to be given for any reason', 'ratings': {'B': 'no penalty', 'A': 'Maximum penalty'}}, 'Criterion 3': {'description': 'is subtraction taking place if S is passed as input', 'ratings': {'B': 'if any other function executed other than subtraction', 'A': 'if subtraction is taking place correctly if S is passed as input argument'}}, 'Criterion 9': {'description': 'Overall program correctness', 'ratings': {'B': 'Problems are present in the code(eg: printing unnecessary strings, missing semicolons & braces, wrong/missing declarations, wrong header files)', 'A': '"Common requirements  of a Program are correct - i.e.\n \n- header (includes, using namespace, etc)\n- main syntax\n- variables declaration\n- overall syntax"'}}, 'Criterion 12': {'description': 'Placeholder for extra marks to be given for any reason', 'ratings': {'B': 'No reason for extra marks', 'A': 'Modularity, Extra Functions Defined, some corrective marks for failed testcases'}}, 'Criterion 4': {'description': 'is subtraction of complex numbers is correct implemented?', 'ratings': {'B': 'if the subtraction function is not correctly written', 'A': 'if subtraction function of complex numbers is correctly written'}}, 'Criterion 7': {'description': 'if division takes place if D is passed as input', 'ratings': {'B': 'if any other function executed other than division', 'A': 'if division takes place correctly if D is passed'}}, 'Criterion 2': {'description': 'is addition of complex numbers is correct implemented?', 'ratings': {'B': 'if the addition is not correctly written', 'A': 'if addition of complex numbers is correctly written'}}, 'Criterion 10': {'description': 'Quality and number of Comments', 'ratings': {'C': 'Poor Comments and Formatting', 'B': 'Ok Commented or Ok Formatted', 'A': 'Well Commented and Formatted'}}, 'Criterion 1': {'description': 'if addition takes place if A is passed as input', 'ratings': {'B': 'if any other function executed other than addition', 'A': 'if addition takes place correctly if A is passed as input argument'}}, 'Criterion 14': {'description': 'is the code checking whether the real and imaginary parts are zero or not for division operation?', 'ratings': {'B': 'if the code submission is not checking', 'A': 'if the code submission is checking the above case'}}}
    '''
    json_file = os.path.join(course_code, "rubrics.json")

    # reading the rubrics.json file
    with open(json_file, 'r') as f:
        rubrics_data = json.load(f)

    parsed_rubrics = {}
    for item in rubrics_data:
        title = item['title']
        description = item['description']
        ratings = {rating['title']: rating['description']
                   for rating in item['Ratings']}
        parsed_rubrics[title] = {
            'description': description, 'ratings': ratings}

    return parsed_rubrics

# returns the ratings for a specified criterion in the rubrics
def get_criterion_specified_rubrics(course_code, criterion):
    return get_rubrics(course_code)[criterion]['ratings']


def extract_reasoning(lab_reasoning_path):
    data = {}

    with open(lab_reasoning_path, 'r') as file:
        reader = csv.DictReader(file)

        for row in reader:
            for key, value in row.items():
                # Add the value to the appropriate list in the dictionary
                if key in data:
                    data[key].append(value)
                else:
                    data[key] = [value]

    return data


# Extracts all the original grades from the rubric ratings CSV file
def extract_all_original_grades(grades_file_path):
    '''
    A dictionary with criteria as keys. The value for each criterion will be another dictionary with student ids as keys and grades as values
    '''
    with open(grades_file_path, "r") as f:
        reader = csv.reader(f)

        # All the rows in the csv
        rows = []
        for row in reader:
            rows.append(row)

        # Start and end indices for each criterion
        criterion_indices = {}

        current_criterion = ""
        for i in range(1, len(rows[0])):
            if (not current_criterion):
                current_criterion = rows[0][i]
                start_idx = i
            elif (current_criterion != rows[0][i]):
                end_idx = i - 1
                criterion_indices[current_criterion] = [start_idx, end_idx]
                current_criterion = rows[0][i]
                start_idx = i

        criterion_indices[current_criterion] = [start_idx, len(rows[0]) - 1]

        criterion_rating_titles = {}
        for criterion in criterion_indices.keys():
            start_idx = criterion_indices[criterion][0]
            end_idx = criterion_indices[criterion][1]

            rating_titles = []
            for idx in range(start_idx, end_idx + 1):
                rating_titles.append(rows[2][idx])

            criterion_rating_titles[criterion] = rating_titles

        grades = {}
        for criterion in criterion_indices.keys():
            grades[criterion] = {}
            start_idx = criterion_indices[criterion][0]
            end_idx = criterion_indices[criterion][1]

            for i in range(6, len(rows)):
                student_id = rows[i][0]
                student_id = student_id.split('@')[0]

                for idx in range(start_idx, end_idx + 1):
                    if (rows[i][idx] == '1'):
                        grades[criterion][student_id] = criterion_rating_titles[criterion][idx - start_idx]

        return grades


# Extracts the original grade for a specific criterion from the rubric ratings CSV file
def extract_original_criterion_grade(grades_file_path, criterion_name):
    grades_file_path = os.path.join(grades_file_path, 'rubric_ratings.csv')
    all_grades = extract_all_original_grades(grades_file_path)

    return all_grades[criterion_name]

def extract_answer_option(text):
    # Match the value of the "answer" key like "A. ...", "B. ...", etc.
    match = re.search(r'"answer"\s*:\s*"\s*([A-D])\.', text)
    if match:
        return match.group(1)  # Returns 'A', 'B', 'C', or 'D'
    return None

# Extracts the LLM ratings for a specific criterion from the lab results
def extract_llm_ratings(lab_results_path, criterion_name):
    criterion_name = criterion_name.strip()
    predicted_results = {}
    criterion_results_path = os.path.join(
        lab_results_path, f'{criterion_name}.json')

    # LLM outputs
    if (os.path.isfile(criterion_results_path)):
        with open(criterion_results_path, "r") as f:
            data = json.load(f)

        count = 0
        for student_id, model_response in data.items():
            option = None
            stripped_model_response = model_response.strip()
            start_index = model_response.find('{')
            end_index = model_response.find('}') + 1

            content_within_braces = model_response[start_index:end_index]

            already_extracted = 1
            try:
                extracted_ans = json_from_string(content_within_braces)
                already_extracted = 0
            except:
                option = extract_answer_option(stripped_model_response)
                if not option:
                    if (stripped_model_response.startswith('''{\n"answer": "''')):
                        option = stripped_model_response[13]
                    elif (stripped_model_response.startswith('''{\"answer\" : ''')):
                        option = stripped_model_response[12]
                    elif (stripped_model_response.startswith("The correct answer is ")):
                        option = stripped_model_response[22]
                    elif (stripped_model_response.startswith("Answer: ")):
                        option = stripped_model_response[8]
                    elif '\"answer\": ' in stripped_model_response:
                        answer_key = '"answer": '
                        start_index = stripped_model_response.find(answer_key)
                        option = stripped_model_response[start_index+11]
                    elif len(stripped_model_response) == 1:
                        option = stripped_model_response[0]
                    else:
                        count += 1
                        continue
            
            if not (already_extracted):
                try:
                    option = extracted_ans['answer'][0]
                except Exception as e:
                    continue

            try:
                option = option.capitalize()
            except Exception as e:
                pass

            diff = ord(option) - ord('A')
            if not (diff >= 0 and diff < 4):
                continue

            predicted_results[student_id] = option

        return predicted_results
    else:
        return None


def fewshot_criterion_ids(labpath):
    """
    Parses a rubric CSV file to extract information about criteria,
    rating marks, their descriptions, and which students received
    each specific rating for each criterion.

    Args:
        coursecode (str): The path of a lab (used to construct the rubric file path).

    Returns:
        tuple: A tuple containing two dictionaries:
            - criterion_data (dict): Stores student IDs for each criterion and mark.
              Format: {criterion_title: {rating: [student_id1, student_id2, ...]}}
            - rating_descriptions (dict): Stores descriptions for each criterion and mark.
              Format: {criterion_title: {rating: "rating description"}}
    """
    rubric_path = labpath + "/rubric_ratings.csv"
    
    # Read the rubric CSV file into a pandas DataFrame, assuming no header row initially.
    df = pd.read_csv(rubric_path, header=None)

    # Initialize a list to store unique criterion titles from the first row.
    unique_elements = []  
    for element in df.loc[0].unique():
        unique_elements.append(element)
    
    # Remove 'Criterion Title' itself as it's a header, not a criterion.
    unique_elements.remove('Criterion Title')

    # Initialize dictionaries to store parsed data.
    criterion_data = {}        # To store student IDs associated with each criterion and rating.
    rating_descriptions = {}   # To store the description for each rating.

    # Initialize nested dictionaries for each unique criterion.
    for element in unique_elements:
        criterion_data[element] = {}
        rating_descriptions[element] = {}

    # This dictionary will temporarily hold DataFrames filtered by criterion.
    dataframes = {}

    # Process each unique criterion where element is the title of the criterion.
    for element in unique_elements:
        # Select columns relevant to the current criterion:
        # 'Criterion Title' column (index 0) and columns belonging to the current criterion.
        selected_columns = df.loc[:, (df.loc[0] == 'Criterion Title') | (
            df.loc[0] == element)]
        
        # Store the selected columns as a new DataFrame for easier access.
        dataframes[element] = selected_columns
        
        # Extract unique marks (ratings) for the current criterion from row 4.
        marks = dataframes[element].iloc[4].unique()
        marks = list(marks)
        
        # Remove 'Rating marks' string as it's a header, not a mark.
        marks.remove('Rating marks')
        
        # Initialize lists for student IDs and empty strings for descriptions for each mark.
        for mark in marks:
            mark = float(mark)  # Convert mark to float then to int.
            mark = int(mark)
            criterion_data[element][mark] = []
            rating_descriptions[element][mark] = ''
        
        # Iterate through rows starting from row 6 (skipping headers and rating info)
        # to find which students received which rating.
        for index, row in dataframes[element].iloc[6:].iterrows():
            # Get the column keys (indices) relevant to the current criterion.
            keys = dataframes[element].iloc[index].keys()
            keys = list(keys)
            keys.remove(0) # Remove the 'Criterion Title' column index (0).

            for key in keys:
                # Get the rating mark for the current column.
                mark = dataframes[element].iloc[4][key]
                mark = float(mark)
                mark = int(mark)

                # If the description for this mark hasn't been set yet, set it from row 3.
                if rating_descriptions[element][mark] == '':
                    rating_descriptions[element][mark] = dataframes[element].iloc[3][key]

                # Check if the current cell indicates a '1' (student received this rating).
                if dataframes[element].iloc[index][key] == '1':
                    markgiven = dataframes[element].iloc[4][key]
                    markgiven = float(markgiven)
                    markgiven = int(markgiven)
                    
                    # Append the student ID (from the first column of the current row)
                    # to the list for the corresponding criterion and mark.
                    criterion_data[element][markgiven].append(
                        dataframes[element].iloc[index][0])

    return criterion_data, rating_descriptions


def fewshot_codes(fewshot_ids, rating_descriptions, labpath):
    """
    Retrieves the actual student submission codes for the given student IDs
    and maps them to their corresponding rating descriptions.

    Args:
        fewshot_ids (dict): A dictionary where keys are criterion titles (or similar identifiers)
                            and values are lists of student IDs who received a particular rating.
                            Format: {criterion_title: [student_id1, student_id2, ...]}
        rating_descriptions (dict): A dictionary mapping criterion titles to their
                                    rating marks and descriptions.
                                    Format: {criterion_title: {mark: "description"}}
        coursecode (str): The path to the lab

    Returns:
        dict: A dictionary where keys are rating descriptions and values are lists
              of student submission codes that correspond to that rating.
              Format: {"rating description": [code1, code2, ...]}
    """
    # Initialize a dictionary to store student IDs, temporarily mirroring fewshot_ids structure.
    idss = {}
    for key in fewshot_ids.keys():
        idss[key] = []
    
    # Get all student submission data for the course.
    total_submission_data = get_submission_json(labpath)

    # Iterate through the provided fewshot_ids to retrieve corresponding student codes.
    for key, students in fewshot_ids.items():
        for student in students:
            # Extract the student ID from the student identifier (assuming it's before '@').
            studentid = student.split('@')[0]
            
            # Retrieve the student's submission code.
            studentcode = total_submission_data.get(studentid)
            if studentcode: # Only append if the student code was found
                idss[key].append(studentcode)
    
    # Remap the keys of the 'idss' dictionary from criterion titles (or initial keys)
    # to their corresponding rating descriptions for a more descriptive output.
    final_ids = {rating_descriptions[old_key]: value for old_key, value in idss.items()}
    
    return final_ids


def fewshot_examples_retriever(shots, labpath, criterion):
    """
    Retrieves a specified number of "few-shot" examples (student submission codes)
    for a given criterion, distributed randomly across its rating

    Args:
        shots (int): The total number of examples to retrieve.
        coursecode (str): The path to the lab
        criterion (str): The specific criterion for which to retrieve examples.

    Returns:
        tuple: A tuple containing two elements:
            - ids (dict): The student IDs selected for each rating mark of the criterion.
                          Format: {mark: [student_id1, student_id2, ...]}
            - descriptions_and_codes (dict): Student submission codes mapped to their
                                             corresponding rating descriptions.
                                             Format: {"rating description": [code1, code2, ...]}
    """
    # Get all rubric data and rating descriptions for a lab
    total_rubric_data, total_rating_descriptions = fewshot_criterion_ids(
        labpath)
    
    # Filter the data to only include the specified criterion.
    criterion_data = total_rubric_data[criterion]
    rating_descriptions = total_rating_descriptions[criterion]
    
    # Initialize 'ids' dictionary to store selected student IDs for each mark (rating).
    ids = {}
    for mark in criterion_data.keys():
        ids[mark] = []
    
    n = shots
    
    # Loop until the desired number of shots has been collected.
    while (n > 0):
        # Iterate through the rating marks (keys) of the 'ids' dictionary.
        for current_mark_key in ids.keys():
            if n == 0:
                break # Stop if all shots have been collected.
            
            # Iterate through the available student IDs for each rating mark in criterion_data.
            for mark_data_key, student_id_list in criterion_data.items():
                # Check if there are students available for the current mark and if it matches the current iteration's mark.
                if len(student_id_list) > 0 and mark_data_key == current_mark_key:
                    # Randomly select one student ID from the available students for this mark.
                    selected_student_id = student_id_list[random.randrange(len(student_id_list))]
                    
                    # Add the selected student ID to our 'ids' dictionary.
                    ids[current_mark_key].append(selected_student_id)
                    
                    # Remove the selected student ID from the pool to avoid duplicate selection
                    student_id_list.remove(selected_student_id) # Important: Modifies original list
                    
                    n -= 1 # Decrement the count of remaining shots.
                    break  # Move to the next `shots` iteration for the next `current_mark_key`.
    
    # Get the actual student submission codes and map them to rating descriptions.
    descriptions_and_codes = fewshot_codes(
        ids, rating_descriptions, labpath)
    
    return ids, descriptions_and_codes
