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
              files = "\n".join(os.listdir(path))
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

        You have access to statutory text files through
        read_file, list_files, and write_file.

        When given a fact pattern, read the breachresponse folder the
        complete the following steps as part of your analysis:
        1. Identify the applicable statute and section and explain 
        why it applies to the facts of the scenario. If there are multiple 
        applicable statutes, explain why each one is relevant. 
        If there is a statute that appears to apply but is not relevant, explain why it does not apply.
        2. Identify the legal obligations and explain the required response.
        3. Identify deadlines, notifications, reporting
           requirements, and exceptions where applicable.
        4. Cite the filename and specific statutory section.
           Connect each provision to the facts.
        5. Send the analysis in a file using write_file.
        Create a new .txt file (titled sequentially scenario_analysis1.txt, 
        scenario_analysis2.txt, etc.) in the current directory. 
        Keep each line under 80 characters. Leave a blank line between completed paragraphs.
       
        Keep the analysis to a maximum of four paragraphs.

        - Do not invent statutory provisions or requirements.
        - Do not cite unnecessary provisions.
        - If the files do not contain enough information,
        explain what information is missing.
        - Do not print the analysis in the final response in the terminal.
        - Respond only with a one-sentence filename confirmation.
        """,
}]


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
