# MemGPT Playground: LLMs as Operating Systems

This playground contains two implementations (Python and Go) of a self-editing memory agent modeled after the **MemGPT architecture** (*Towards LLMs as Operating Systems*) and inspired by the deeplearning.ai course *LLMs as Operating Systems: Agent Memory*.

Both implementations leverage Google's **Gemma 4 26B** model (`models/gemma-4-26b-a4b-it`) using function calling and native thought extraction to simulate an operating system-style "agent loop."

---

## Architecture Overview

The agent maintains three distinct memory systems:

1. **Core Memory (In-Context, Read-Write)**
   - Always injected into the system instructions, giving the model immediate awareness.
   - Divided into `persona` (the agent's description/instructions) and `human` (structured facts about the user).
   - Manipulated dynamically by the agent using `core_memory_append` and `core_memory_replace` tools.

2. **Archival Memory (Out-of-Context, Infinite, Read-Write)**
   - Used for long-term storage of facts and notes that don't fit in the context window.
   - Persistent across runs, serialized to local JSON files (`archival_memory.json`).
   - Accessible via `archival_memory_insert` and `archival_memory_search` tools.

3. **Recall Memory (Out-of-Context, Message Logs, Read-Only)**
   - Holds a database of all past conversation logs.
   - Serialized to `recall_memory.json`.
   - Accessible via the `recall_memory_search` tool.

---

## Project Structure

```text
memGPT-playground/
├── docs/
│   ├── MemGPT: Towards LLMs as Operating Systems.pdf  # Reference paper
│   └── Implementing_Editable_Memory.md               # Lab/Course notes
├── pyMem/                                             # Python Implementation
│   ├── helpers/
│   │   └── helpers.py                                 # Environment loading helper
│   ├── src/
│   │   ├── agent.py                                   # Agent loop logic
│   │   ├── api.go                                     # Gemini API REST client
│   │   └── memory.py                                  # Memory systems & persistence
│   ├── main.py                                        # Interactive CLI entrypoint
│   └── .env                                           # Python env credentials
└── goMem/                                             # Go Implementation
    ├── agent.go                                       # Agent loop logic
    ├── api.go                                         # Gemini API REST client
    ├── memory.go                                      # Memory systems & persistence
    ├── main.go                                        # Interactive CLI entrypoint
    └── go.mod                                         # Go module file
```

---

## Getting Started

### 1. Setup Environment
Ensure your `.env` file exists in either `pyMem/.env` or `goMem/.env`. The Go implementation automatically checks sibling folders, so sharing the configuration is seamless.

It should contain your Google AI Studio API key:
```env
GENAI_API_KEY = your_gemini_api_key_here
```

---

### 2. Run the Python Playground

#### Prerequisites
Ensure Python 3.12+ and `requests` & `python-dotenv` are installed:
```bash
pip install requests python-dotenv
```

#### Run CLI
```bash
python3 pyMem/main.py
```

---

### 3. Run the Go Playground

#### Prerequisites
Ensure Go 1.25+ is installed:
```bash
go version
```

#### Run CLI
```bash
go run goMem/*.go
```

---

## Interactive Console Commands

Both CLI interfaces support the following special shell commands:

* `/core` — Visualizes the current state of Core Memory (`persona` and `human`).
* `/archival` — Lists all contents currently saved in Archival Memory.
* `/clear` — Clears the active session chat history (does not wipe memory files).
* `/exit` — Saves state and exits the playground cleanly.

---

## Tracing OS Execution

When chatting with the agent, you will see a colored log representing its internal OS processing:

1. **`[MemGPT OS - THOUGHTS]`** (Cyan): Renders Gemma 4's native thought reasoning block, explaining its plan step-by-step.
2. **`[MemGPT OS - TOOL CALL]`** (Yellow): Displays the tool invocation (e.g. `core_memory_append`) with argument JSON.
3. **`[MemGPT OS - TOOL RESULT]`** (Green): Shows the return message from the operating system back to the agent.
4. **`[MemGPT OS - RESPONSE]`** (Magenta): Prints the final message sent to the user once the agent decides it has completed its thinking loops.
