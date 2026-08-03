import os
import json

# Define the data directory relative to this file's location (pyMem/src/memory.py)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class CoreMemory:
    def __init__(self, filepath=None):
        if filepath is None:
            filepath = os.path.join(BASE_DIR, "core_memory.json")
        self.filepath = filepath
        self.persona = "You are MemGPT-Gemma, an AI agent with self-editing memory modeled after the MemGPT architecture."
        self.human = ""
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r") as f:
                    data = json.load(f)
                    self.persona = data.get("persona", self.persona)
                    self.human = data.get("human", self.human)
            except Exception as e:
                print(f"[Error loading core memory: {e}]")

    def save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump({"persona": self.persona, "human": self.human}, f, indent=2)
        except Exception as e:
            print(f"[Error saving core memory: {e}]")

    def append(self, section, content):
        if section == "persona":
            self.persona = (self.persona.strip() + "\n" + content.strip()).strip()
        elif section == "human":
            self.human = (self.human.strip() + "\n" + content.strip()).strip()
        else:
            raise ValueError(f"Unknown section: {section}")
        self.save()

    def replace(self, section, old_content, new_content):
        if section == "persona":
            if old_content not in self.persona:
                raise ValueError(f"Content '{old_content}' not found in persona core memory.")
            self.persona = self.persona.replace(old_content, new_content)
        elif section == "human":
            if old_content not in self.human:
                raise ValueError(f"Content '{old_content}' not found in human core memory.")
            self.human = self.human.replace(old_content, new_content)
        else:
            raise ValueError(f"Unknown section: {section}")
        self.save()

    def to_string(self):
        return f"=== CORE MEMORY ===\n[PERSONA]\n{self.persona}\n\n[HUMAN]\n{self.human}\n==================="


class ArchivalMemory:
    def __init__(self, filepath=None):
        if filepath is None:
            filepath = os.path.join(BASE_DIR, "archival_memory.json")
        self.filepath = filepath
        self.records = []
        self.load()


    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r") as f:
                    self.records = json.load(f)
            except Exception as e:
                print(f"[Error loading archival memory: {e}]")

    def save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump(self.records, f, indent=2)
        except Exception as e:
            print(f"[Error saving archival memory: {e}]")

    def insert(self, content):
        content = content.strip()
        if content not in self.records:
            self.records.append(content)
            self.save()
            return True
        return False

    def search(self, query, limit=5):
        query = query.lower()
        results = [r for r in self.records if query in r.lower()]
        return results[:limit]


class RecallMemory:
    def __init__(self, filepath=None):
        if filepath is None:
            filepath = os.path.join(BASE_DIR, "recall_memory.json")
        self.filepath = filepath
        self.messages = []
        self.load()


    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r") as f:
                    self.messages = json.load(f)
            except Exception as e:
                print(f"[Error loading recall memory: {e}]")

    def save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump(self.messages, f, indent=2)
        except Exception as e:
            print(f"[Error saving recall memory: {e}]")

    def append(self, role, content, tool_calls=None):
        msg = {"role": role, "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.messages.append(msg)
        self.save()

    def search(self, query, limit=5):
        query = query.lower()
        results = []
        for msg in self.messages:
            content = msg.get("content") or ""
            if query in content.lower():
                results.append(msg)
        return results[-limit:]
