package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"
)

func loadEnv() {
	// Try loading from current directory .env, goMem/.env, and pyMem/.env
	files := []string{".env", "goMem/.env", "../pyMem/.env", "pyMem/.env"}
	for _, file := range files {
		f, err := os.Open(file)
		if err != nil {
			continue
		}
		defer f.Close()

		scanner := bufio.NewScanner(f)
		for scanner.Scan() {
			line := strings.TrimSpace(scanner.Text())
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			parts := strings.SplitN(line, "=", 2)
			if len(parts) == 2 {
				key := strings.TrimSpace(parts[0])
				val := strings.TrimSpace(parts[1])
				os.Setenv(key, val)
			}
		}
		// Found and loaded one successfully, stop searching
		break
	}
}

func printHeader() {
	fmt.Println(strings.Repeat("=", 60))
	fmt.Println("      __  ___           ________  ______ ______")
	fmt.Println("     /  |/  /___  _____/ ____/ /_/_  __// ____/")
	fmt.Println("    / /|_/ / __ \\/ ___/ / __/ __ \\/ /  / / __  ")
	fmt.Println("   / /  / /  __/ /__/ /_/ / / / / / /  / /_/ /  ")
	fmt.Println("  /_/  /_/\\___/\\___/\\____/_/ /_/_/  /\\____/   ")
	fmt.Println("                                               ")
	fmt.Println("        LLMs as Operating Systems: Agent Memory")
	fmt.Println("     Powered by Gemma 4 26B & MemGPT Architecture")
	fmt.Println(strings.Repeat("=", 60))
	fmt.Println("Special Commands:")
	fmt.Println("  /core     - View current Core Memory")
	fmt.Println("  /archival - View all items in Archival Memory")
	fmt.Println("  /clear    - Reset session chat history (keeps memory)")
	fmt.Println("  /exit     - Exit the playground")
	fmt.Println(strings.Repeat("=", 60))
}

func main() {
	loadEnv()
	apiKey := os.Getenv("GENAI_API_KEY")
	if apiKey == "" {
		fmt.Println("\033[91mError: GENAI_API_KEY environment variable not found in .env\033[0m")
		os.Exit(1)
	}

	client := NewGeminiClient(apiKey)
	agent := NewMemGPTAgent(client)

	printHeader()

	// Print initial core memory
	fmt.Println(agent.CoreMemory.ToString())
	fmt.Println("\n\033[92mAgent initialized. Speak with the agent!\033[0m")

	scanner := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("\n\033[1;32mUser>\033[0m ")
		if !scanner.Scan() {
			break
		}

		userInput := strings.TrimSpace(scanner.Text())
		if userInput == "" {
			continue
		}

		switch strings.ToLower(userInput) {
		case "/exit":
			fmt.Println("Goodbye!")
			return

		case "/core":
			fmt.Println("\n" + agent.CoreMemory.ToString())

		case "/archival":
			records := agent.ArchivalMemory.Records
			fmt.Println("\n=== ARCHIVAL MEMORY ===")
			if len(records) == 0 {
				fmt.Println("(Empty)")
			} else {
				for idx, record := range records {
					fmt.Printf("%d. %s\n", idx+1, record)
				}
			}
			fmt.Println("=======================")

		case "/clear":
			agent.SessionHistory = []Content{}
			fmt.Println("\033[93mSession history cleared.\033[0m")

		default:
			_, err := agent.Step(userInput)
			if err != nil {
				fmt.Printf("\033[91mError running agent step: %v\033[0m\n", err)
			}
		}
	}
}
