import requests
import json
import os

class GeminiClient:
    def __init__(self, api_key, model="models/gemma-4-26b-a4b-it"):
        self.api_key = api_key
        self.model = model
        self.base_url = f"https://generativelanguage.googleapis.com/v1beta/{model}:generateContent"

    def get_tool_declarations(self):
        return [
            {
                "functionDeclarations": [
                    {
                        "name": "core_memory_append",
                        "description": "Append content to a core memory section (either 'human' or 'persona'). Use this to save new details you learned.",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "section": {
                                    "type": "STRING",
                                    "enum": ["human", "persona"],
                                    "description": "The section of core memory to edit"
                                },
                                "content": {
                                    "type": "STRING",
                                    "description": "The text to append to this section"
                                }
                            },
                            "required": ["section", "content"]
                        }
                    },
                    {
                        "name": "core_memory_replace",
                        "description": "Replace a specific substring in a core memory section with new text. Use this to update old information or correct mistakes.",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "section": {
                                    "type": "STRING",
                                    "enum": ["human", "persona"],
                                    "description": "The section of core memory to edit"
                                },
                                "old_content": {
                                    "type": "STRING",
                                    "description": "The exact substring you want to replace"
                                },
                                "new_content": {
                                    "type": "STRING",
                                    "description": "The new text to replace old_content with"
                                }
                            },
                            "required": ["section", "old_content", "new_content"]
                        }
                    },
                    {
                        "name": "archival_memory_insert",
                        "description": "Write a snippet of text to archival memory. Useful for archiving facts, logs, or notes that do not fit in Core Memory.",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "content": {
                                    "type": "STRING",
                                    "description": "The snippet of text to insert"
                                }
                            },
                            "required": ["content"]
                        }
                    },
                    {
                        "name": "archival_memory_search",
                        "description": "Search archival memory for entries containing the query.",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "query": {
                                    "type": "STRING",
                                    "description": "The keyword search query"
                                }
                            },
                            "required": ["query"]
                        }
                    },
                    {
                        "name": "recall_memory_search",
                        "description": "Search conversational recall history for messages containing the query.",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {
                                "query": {
                                    "type": "STRING",
                                    "description": "The keyword search query"
                                }
                            },
                            "required": ["query"]
                        }
                    }
                ]
            }
        ]

    def generate_content(self, contents, system_instruction=None):
        headers = {
            "Content-Type": "application/json"
        }
        params = {
            "key": self.api_key
        }
        payload = {
            "contents": contents,
            "tools": self.get_tool_declarations()
        }

        if system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }

        response = requests.post(
            self.base_url,
            headers=headers,
            params=params,
            json=payload
        )

        if response.status_code != 200:
            raise Exception(f"Gemini API error ({response.status_code}): {response.text}")

        return response.json()
