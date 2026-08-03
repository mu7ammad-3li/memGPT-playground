import os
import sys

# Add the parent directory to the path so we can import helpers
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyMem.helpers.helpers import get_genai_api_key
from src.api import GeminiClient
from src.agent import MemGPTAgent

def print_header():
    print("=" * 60)
    print("      __  ___           ________  ______ ______")
    print("     /  |/  /___  _____/ ____/ /_/_  __// ____/")
    print("    / /|_/ / __ \\/ ___/ / __/ __ \\/ /  / / __  ")
    print("   / /  / /  __/ /__/ /_/ / / / / / /  / /_/ /  ")
    print("  /_/  /_/\\___/\\___/\\____/_/ /_/_/  /\\____/   ")
    print("                                               ")
    print("        LLMs as Operating Systems: Agent Memory")
    print("     Powered by Gemma 4 26B & MemGPT Architecture")
    print("=" * 60)
    print("Special Commands:")
    print("  /core     - View current Core Memory")
    print("  /archival - View all items in Archival Memory")
    print("  /clear    - Reset session chat history (keeps memory)")
    print("  /exit     - Exit the playground")
    print("=" * 60)

def main():
    api_key = get_genai_api_key()
    if not api_key:
        print("\033[91mError: GENAI_API_KEY environment variable not found in .env\033[0m")
        sys.exit(1)

    client = GeminiClient(api_key=api_key)
    agent = MemGPTAgent(api_client=client)

    print_header()
    
    # Print initial core memory
    print(agent.core_memory.to_string())
    print("\n\033[92mAgent initialized. Speak with the agent!\033[0m")

    while True:
        try:
            user_input = input("\n\033[1;32mUser>\033[0m ").strip()
            if not user_input:
                continue

            if user_input.lower() == "/exit":
                print("Goodbye!")
                break
            
            elif user_input.lower() == "/core":
                print("\n" + agent.core_memory.to_string())
                continue
            
            elif user_input.lower() == "/archival":
                records = agent.archival_memory.records
                print("\n=== ARCHIVAL MEMORY ===")
                if not records:
                    print("(Empty)")
                for idx, record in enumerate(records):
                    print(f"{idx + 1}. {record}")
                print("=======================")
                continue
            
            elif user_input.lower() == "/clear":
                agent.session_history = []
                print("\033[93mSession history cleared.\033[0m")
                continue

            # Run agent step
            agent.step(user_input)

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\n\033[91mAn unexpected error occurred: {e}\033[0m")

if __name__ == "__main__":
    main()
