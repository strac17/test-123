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
        'description': 'Create a new file',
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

            message["tool_calls"] = [tool_call]   
            messages.append(message)          

            function_name = tool_call["function"]["name"]
            function_arguments = tool_call["function"]["arguments"]
            print("tool called:", function_name)

            output = ""

            if function_name == "list_files":
                path = function_arguments.get("path") or "."
                print(f"arguments for list_files: {path}")
                files = "\n".join(
                    os.path.join(path, name)
                    for name in os.listdir(path)
                    )
                output = files

            if function_name == "read_file":
                path = function_arguments["path"]
                with open(path,"r") as file:
                    file_content = file.read()
                output = file_content

            if function_name == "write_file":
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

messages = [{
    "role": "system",
    "content": """
     You are a legal research assistant.
        You have access to statutory text files through list_files, read_file,
        and write_file.

        SETUP (do this first):
        1. Use list_files to identify the files in the breachresponse folder.
        2. Use read_file to read each .txt file. Do not attempt to read
        directories or Python files.

        FOR EACH FACT PATTERN I PROVIDE:
        Analyze it using only the statutory provisions contained in the files
        you read, and complete the following:

        1. Identify the applicable statute and specific section, and explain
        why it applies to the facts. If multiple statutes apply, explain
        why each one is relevant.
        2. Identify the legal obligations imposed by the provision and explain
        the required response or action in a straightforward manner.
        3. Identify any deadlines, reporting requirements, notification
        obligations, and exceptions where applicable.
        4. Cite the filename and specific statutory section supporting each
        point, and connect each provision directly to the facts provided.

        OUTPUT REQUIREMENTS:
        - Each time, use write_file to create a NEW file containing the analysis.
        Save the new file as a .txt file in the current
        directory. Title each new file relative to the question.
        - Keep each line under 80 characters.
        - Leave a blank line between completed paragraphs.
        - Keep the analysis to a maximum of four paragraphs.

        RESTRICTIONS:
        - Do not invent statutory provisions or requirements.
        - Do not cite unnecessary or optional provisions.
        - Do not overwrite previous files.
        - If the files do not contain enough information to answer, explain
        in the analysis what information is missing.
        - Do not print the analysis in the final response.
        - Respond only with a one-sentence confirmation of the filename created by write_file..
    """
}
]

while True:
  question = input("\nYou (or 'quit'): ")
  if question.strip().lower() in ("quit", "exit"):
    break

  messages = [messages[0]]

  messages.append({"role": "user", "content": question})
  run_agent(messages)

  last_message = messages[-1]
  import pprint

  printer = pprint.pprint
  printer(last_message)