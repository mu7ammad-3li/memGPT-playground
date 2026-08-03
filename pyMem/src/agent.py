import json
from src.memory import CoreMemory, ArchivalMemory, RecallMemory

class MemGPTAgent:
    def __init__(self, api_client, max_steps=5):
        self.api_client = api_client
        self.max_steps = max_steps
        
        # Initialize memory systems
        self.core_memory = CoreMemory()
        self.archival_memory = ArchivalMemory()
        self.recall_memory = RecallMemory()

        # Session history (sliding window of the current conversation)
        self.session_history = []
        self.load_session_history()

    def load_session_history(self):
        # We populate the session history with the last 10 messages from RecallMemory
        # so that the agent has some immediate context on startup.
        recent_msgs = self.recall_memory.messages[-10:]
        for msg in recent_msgs:
            # Reconstruct the structure Gemini REST API expects
            role = msg["role"]
            content = msg.get("content") or ""
            parts = []
            
            if "tool_calls" in msg:
                # If there are tool calls, we format them as functionCall parts
                for tc in msg["tool_calls"]:
                    parts.append({
                        "functionCall": {
                            "name": tc["name"],
                            "args": tc["args"]
                        }
                    })
            elif role == "function":
                # For function role, we format as functionResponse
                parts.append({
                    "functionResponse": {
                        "name": msg.get("name", ""),
                        "response": {"output": content}
                    }
                })
            else:
                parts.append({"text": content})

            self.session_history.append({
                "role": role,
                "parts": parts
            })

    def get_system_instruction(self):
        base_prompt = (
            "You are MemGPT-Gemma, an advanced AI agent modeled after the MemGPT architecture "
            "(Towards LLMs as Operating Systems). You operate within an agent loop with access to memory "
            "systems and tools to manage them.\n\n"
            "Your context window includes a System Prompt (which contains your Core Memory), and a recent "
            "chat history.\n\n"
            "=== MEMORY SYSTEM ===\n"
            "1. CORE MEMORY (Fixed-size, always in context. Read it below.)\n"
            "   - persona: Information about your identity and instructions.\n"
            "   - human: Information about the user you are interacting with.\n"
            "   Modify it by calling:\n"
            "     * core_memory_append(section, content)\n"
            "     * core_memory_replace(section, old_content, new_content)\n\n"
            "2. ARCHIVAL MEMORY (Infinite size, out-of-context. Read/write.)\n"
            "   - Use this to store facts, notes, and background knowledge that don't fit in Core Memory.\n"
            "   Modify/search it by calling:\n"
            "     * archival_memory_insert(content)\n"
            "     * archival_memory_search(query)\n\n"
            "3. RECALL MEMORY (Out-of-context message history. Read-only.)\n"
            "   - Stores all previous messages in this conversation. Search them by calling:\n"
            "     * recall_memory_search(query)\n\n"
            "=== OPERATING SYSTEM INSTRUCTIONS ===\n"
            "- In each turn of the Agent Loop, you can execute a tool call (to edit memory or query archival/recall memory) "
            "or output a text response to the user.\n"
            "- If you perform a tool call, the OS will run the tool and return the output to you, allowing you to "
            "continue thinking and take further actions in the loop.\n"
            "- IMPORTANT: When you learn new information about the user or yourself, you MUST update your Core Memory "
            "immediately using core_memory_append or core_memory_replace so you do not forget it.\n"
            "- Keep your Core Memory concise, structured, and up-to-date (e.g. key-value pairs or bullet points).\n"
            "- To end your execution turn and send a final response to the user, simply output a text response without "
            "calling any tools.\n"
        )
        
        core_mem_str = (
            "\n=== CURRENT CORE MEMORY ===\n"
            f"[PERSONA]\n{self.core_memory.persona}\n\n"
            f"[HUMAN]\n{self.core_memory.human}\n"
            "===========================\n"
        )
        
        return base_prompt + core_mem_str

    def run_tool(self, name, args):
        try:
            if name == "core_memory_append":
                section = args.get("section")
                content = args.get("content")
                self.core_memory.append(section, content)
                return f"Success: Content appended to core memory [{section}]."
            
            elif name == "core_memory_replace":
                section = args.get("section")
                old_content = args.get("old_content")
                new_content = args.get("new_content")
                self.core_memory.replace(section, old_content, new_content)
                return f"Success: Replaced content in core memory [{section}]."
            
            elif name == "archival_memory_insert":
                content = args.get("content")
                inserted = self.archival_memory.insert(content)
                if inserted:
                    return "Success: Content inserted into archival memory."
                else:
                    return "Informational: Content already exists in archival memory."
            
            elif name == "archival_memory_search":
                query = args.get("query")
                results = self.archival_memory.search(query)
                if results:
                    return f"Found {len(results)} matches in archival memory:\n" + "\n".join([f"- {r}" for r in results])
                else:
                    return "No matches found in archival memory."
            
            elif name == "recall_memory_search":
                query = args.get("query")
                results = self.recall_memory.search(query)
                if results:
                    formatted = []
                    for r in results:
                        role = r.get("role")
                        content = r.get("content") or "[Tool Call]"
                        formatted.append(f"[{role}]: {content}")
                    return f"Found {len(results)} matches in recall memory:\n" + "\n".join(formatted)
                else:
                    return "No matches found in recall memory."
            
            else:
                return f"Error: Unknown tool '{name}'"
        except Exception as e:
            return f"Error executing tool '{name}': {e}"

    def step(self, user_message):
        # 1. Save user message to recall memory
        self.recall_memory.append("user", user_message)

        # 2. Append to session history (Gemini REST format)
        self.session_history.append({
            "role": "user",
            "parts": [{"text": user_message}]
        })

        # 3. Enter the reasoning loop
        step_count = 0
        final_response = ""

        print("\n\033[94m[MemGPT OS] Starting Agent Loop...\033[0m")

        while step_count < self.max_steps:
            step_count += 1
            print(f"\033[90m--- Step {step_count} ---\033[0m")

            # Call Gemini
            system_instruction = self.get_system_instruction()
            try:
                response_json = self.api_client.generate_content(
                    contents=self.session_history,
                    system_instruction=system_instruction
                )
            except Exception as e:
                print(f"\033[91m[MemGPT OS - ERROR] API call failed: {e}\033[0m")
                return "Sorry, I encountered an API error."

            # Extract content
            candidate = response_json.get("candidates", [{}])[0]
            content = candidate.get("content", {})
            parts = content.get("parts", [])

            # Check for thought
            thought_text = ""
            function_call = None

            for part in parts:
                if part.get("thought") and part.get("text"):
                    thought_text = part.get("text")
                elif part.get("text") and not part.get("thought"):
                    # Standard text response
                    final_response = part.get("text")
                elif part.get("functionCall"):
                    function_call = part.get("functionCall")

            # Print thoughts if any
            if thought_text:
                print("\033[36m[MemGPT OS - THOUGHTS]\033[0m")
                print(thought_text.strip())
                print()

            # Record model's response in session history & recall memory
            self.session_history.append(content)
            
            # Map tools for recall memory
            tcs = None
            if function_call:
                tcs = [{"name": function_call["name"], "args": function_call["args"]}]
            
            self.recall_memory.append("model", final_response or "", tool_calls=tcs)

            # Handle tool call if present
            if function_call:
                tool_name = function_call["name"]
                tool_args = function_call["args"]
                
                print(f"\033[93m[MemGPT OS - TOOL CALL] {tool_name}({json.dumps(tool_args)})\033[0m")
                
                # Execute tool
                tool_output = self.run_tool(tool_name, tool_args)
                
                print(f"\033[92m[MemGPT OS - TOOL RESULT] {tool_output}\033[0m\n")

                # Format function response for Gemini API
                function_part = {
                    "role": "function",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": tool_name,
                                "response": {
                                    "output": tool_output
                                }
                            }
                        }
                    ]
                }
                
                self.session_history.append(function_part)
                self.recall_memory.append("function", tool_output)
                
                # Keep going in the loop
                continue
            else:
                # No function call, this is the final response
                if not final_response:
                    # Fallback if model returned thoughts but no final response and no tool call
                    final_response = "Thinking complete."
                
                print(f"\033[95m[MemGPT OS - RESPONSE]\033[0m {final_response}\n")
                break
        else:
            print("\033[31m[MemGPT OS - WARNING] Reached maximum reasoning steps.\033[0m")
            if not final_response:
                final_response = "I have reached my maximum thinking steps for this turn. How can I help you next?"

        # Keep session history clean (keep last 15 messages to prevent context overflow)
        if len(self.session_history) > 15:
            self.session_history = self.session_history[-15:]

        return final_response
