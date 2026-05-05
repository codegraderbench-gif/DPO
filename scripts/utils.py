import json
import os
import subprocess


## Returns all the student submissions as a dictionary object
def get_submission_strings(
    args, for_display=False, modify_comments=False, check_sub_folder=False
):
    submissions_path = args["submissions_path"]
    files_to_focus = args["files_to_focus"]

    student_directories = os.listdir(submissions_path)

    submission_strings = {}

    for student_directory in student_directories:
        student_directory_path = os.path.join(submissions_path, student_directory)
        submission_string = ""
        modified_submission_string = ""
        for submission_file in files_to_focus:
            submission_file_path = os.path.join(student_directory_path, submission_file)

            if check_sub_folder:
                if not os.path.isfile(submission_file_path):
                    submission_file_path = os.path.join(
                        student_directory_path, "submission"
                    )
                    submission_file_path = os.path.join(
                        submission_file_path, submission_file
                    )

            if os.path.isfile(submission_file_path):
                f = open(submission_file_path, "r")

                if modify_comments:
                    sed_script = r"s|//\(.*\)|/*\1 */|"
                    modified_submission_string = subprocess.check_output(
                        ["sed", sed_script, submission_file_path], text=True
                    )

                if for_display:
                    submission_string += f.read()
                    submission_string += "\n"
                lines = f.readlines()

                for line in lines:
                    submission_string += line.strip()
        if not for_display:
            submission_string = " ".join(submission_string.strip().split())

        if modify_comments:
            submission_strings[student_directory] = " ".join(
                modified_submission_string.strip().split()
            )
        else:
            submission_strings[student_directory] = submission_string

    return submission_strings


def extract_code(function_name, code_string):
    tokens = code_string.strip().split()
    member_op = "::"
    start_idx = -1

    extracted_code = []

    for idx, token in enumerate(tokens):
        if token.startswith("template"):
            if start_idx >= 0:
                for i in range(start_idx, idx):
                    if member_op in tokens[i]:
                        if (function_name in tokens[i]) or (
                            (i + 1 < len(tokens)) and (function_name in tokens[i + 1])
                        ):
                            extracted_code = tokens[start_idx:idx]
            start_idx = idx

    return " ".join(extracted_code)


def extract_codes(function_names, code_string):
    tokens = code_string.strip().split()
    member_op = "::"

    extracted_code = []

    for function_name in function_names:
        start_idx = -1
        for idx, token in enumerate(tokens):
            if token.startswith("template"):
                if start_idx >= 0:
                    for i in range(start_idx, idx):
                        if member_op in tokens[i]:
                            if (function_name in tokens[i]) or (
                                (i + 1 < len(tokens))
                                and (function_name in tokens[i + 1])
                            ):
                                extracted_code.extend(tokens[start_idx:idx])
                start_idx = idx

    return " ".join(extracted_code)


def extract_functions(tokens, function_names):
    function_strings = []
    for function_name in function_names:
        for token_idx, token in enumerate(tokens):
            if function_name in token:
                function_start_idx = token_idx
                while tokens[function_start_idx] != "template":
                    function_start_idx -= 1

                func_tokens = ["template"]
                function_idx = function_start_idx + 1
                while (function_idx < len(tokens)) and (
                    tokens[function_idx] != "template"
                ):
                    function_tokens.append(tokens[function_idx])
                    function_idx += 1

                function_strings.append(" ".join(function_tokens))

    function_string = "\n\n".join(function_strings)

    return function_string


def get_submission_function_strings(args):
    submissions_path = args["submissions_path"]
    files_to_focus = args["files_to_focus"]
    functions_to_focus = args["functions_to_focus"]

    student_directories = os.listdir(submissions_path)

    submission_strings = {}

    for student_directory in student_directories:
        student_directory_path = os.path.join(submissions_path, student_directory)
        tokens = []
        for submission_file in files_to_focus:
            submission_file_path = os.path.join(student_directory_path, submission_file)

            if os.path.isfile(submission_file_path):
                f = open(submission_file_path, "r")

                lines = f.readlines()

                for line in lines:
                    tokens.extend(line.strip().split())

        submission_string = extract_functions(tokens, functions_to_focus)
        submission_strings[student_directory] = submission_string

    return submission_strings


def tokenize(path):
    f = open()
    return " ".join(string.strip().split())


## Print a string in green
def print_green(string):
    print("\033[92m{}\033[00m".format(string))
