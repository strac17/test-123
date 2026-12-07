import os
import glob
from typing import Any

import requests

API_URL = "https://ollama.com/api/chat"
HEADERS = {"Authorization": "Bearer " + os.environ["OLLAMA_API_KEY"]}

read_file_tool_schema = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Use this when the user wants read a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "the path of the file to read"},
            },
            "required": ["path"]
        }
    }
}

list_files_schema = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "Use this when the user wants to list files in the current working directory by default, or in a named directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "the path of the directory on which to list the files."}
            },
            "required": []
        }
    }
}

write_file_tool_schema = {
    'type': 'function',
    'function': {
        'name': 'write_file',
        'description': 'Write a new file.  If the file at path does not exist, it will be created as new_file.',
        'parameters': {
            'type': 'object',
            'properties': {
                'path': {
                    'type': 'string',
                    'description': 'The path of the file to create'
                },
                'new_file': {
                    'type': 'string',
                    'description': 'The new text.'
                }
            },
            'required': ['path', 'new_file']
        }
    }
}

def agent(messages):
    tools = [
        read_file_tool_schema, list_files_schema, write_file_tool_schema
    ]

    payload = {
        "model": "gpt-oss:120b",
        "messages": messages,
        "stream": False,
        "tools": tools
    }
    response = requests.post(
        API_URL,
        headers=HEADERS,
        json=payload,
        timeout=300,
    )
    response.raise_for_status()
    data = response.json()
    message = data["message"]
    return message

def run_agent(messages):
    tool_called = True
    while tool_called:
        message = agent(messages)
        tool_called = "tool_calls" in message

        if tool_called:
            print("tool called!")
            tool_calls = message["tool_calls"]
            tool_call = tool_calls[0]

            message["tool_calls"] = [tool_call]   # trim to the one call you'll answer
            messages.append(message)              # record the assistant turn (replaces the earlier append)

            function_name = tool_call["function"]["name"]
            function_arguments = tool_call["function"]["arguments"]
            print("tool called:", function_name)

            output = ""

            if function_name == "list_files":
                path = "."
                if "path" in function_arguments:
                    path = function_arguments["path"]
                print(f"arguments for list_files: {path}")
                files = "\n".join(os.listdir(path))
                #files = glob.glob(f"{path}/*")
                output = files

            elif function_name == "read_file":
                path = function_arguments["path"]
                with open(path,"r") as file:
                    file_content = file.read()
                output = file_content

            elif function_name == "write_file":
                path = function_arguments["path"]
                new_file = function_arguments["new_file"]
                with open(path, "w") as file:
                    file.write(new_file)
                output = f"Successfully wrote {len(new_file)} characters to {path}"
                print(f"wrote file: {path}")

            tool_message = {
                            "role": "tool",
                            "content": f"The output of tool {function_name} is: {output}"
                            
            }
            messages.append(tool_message)
            
        else:
            ai_message = {
                "role": message["role"],
                "content": message["content"]
            }
            messages.append(ai_message)  # inside the else



messages = [
{
        "role": "system",
        "content": """
        You are a legal research assistant.

        You have access to statutory text files through
        read_file, list_files, and write_file.

        When given a fact pattern:
        1. Identify the applicable statute and section.
        2. Explain why it applies to the facts.
        3. Identify the organization's legal obligations.
        4. Explain the required response.
        5. Identify deadlines, notifications, reporting
           requirements, and exceptions.
        6. Cite the filename and specific statutory section.
           Connect each provision to the facts.

        Do not invent statutory provisions or requirements.
        Do not cite unnecessary provisions.
        If the files do not contain enough information,
        explain what information is missing.

        Keep the analysis to a maximum of three paragraphs.

        For every fact pattern:
        - Save the complete analysis using write_file.
        - Create a new .txt file in the current directory.
        - Use sequential filenames.
        - Leave a blank line between paragraphs.
        - Keep lines under approximately 80 characters.
        - Do not print the analysis in the final response.
        - Respond only with a one-sentence filename confirmation.
        """
    },
    {
        "role": "user",
        "content": """
        First, use list_files to identify the files in the
        breachresponse folder.

        Read every .txt file in that folder.
        Do not read directories or Python files.

        Then provide a summary of each statute and its
        relevant provisions.
        """
    }
]
run_agent(messages)

while True:
    question = input("\nYou (or 'quit'): ")
    if question.strip().lower() in ("quit", "exit"):
        break
    messages.append({"role": "user", "content": question})
    run_agent(messages)

    last_message = messages[-1]
    import pprint
    printer = pprint.pprint
    printer(last_message)