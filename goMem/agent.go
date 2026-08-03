package main

import (
	"encoding/json"
	"fmt"
	"strings"
)

type MemGPTAgent struct {
	Client         *GeminiClient
	CoreMemory     *CoreMemory
	ArchivalMemory *ArchivalMemory
	RecallMemory   *RecallMemory
	SessionHistory []Content
	MaxSteps       int
}

func NewMemGPTAgent(client *GeminiClient) *MemGPTAgent {
	agent := &MemGPTAgent{
		Client:         client,
		CoreMemory:     NewCoreMemory(),
		ArchivalMemory: NewArchivalMemory(),
		RecallMemory:   NewRecallMemory(),
		SessionHistory: []Content{},
		MaxSteps:       5,
	}
	agent.LoadSessionHistory()
	return agent
}

func (a *MemGPTAgent) LoadSessionHistory() {
	// Reconstruct the sliding window session history from the last 10 messages of RecallMemory
	count := len(a.RecallMemory.Messages)
	start := 0
	if count > 10 {
		start = count - 10
	}

	for i := start; i < count; i++ {
		msg := a.RecallMemory.Messages[i]
		var parts []Part

		if len(msg.ToolCalls) > 0 {
			// Model response that contains function calls
			for _, tc := range msg.ToolCalls {
				parts = append(parts, Part{
					FunctionCall: &FunctionCall{
						Name: tc.Name,
						Args: tc.Args,
					},
				})
			}
		} else if msg.Role == "function" {
			// Function response role
			parts = append(parts, Part{
				FunctionResponse: &FunctionResponse{
					Name:     "core_memory_save", // fallback name, but recall memory shouldn't have named functions unless stored. We try to be compatible.
					Response: map[string]interface{}{"output": msg.Content},
				},
			})
		} else {
			// Plain user or model text
			parts = append(parts, Part{Text: msg.Content})
		}

		a.SessionHistory = append(a.SessionHistory, Content{
			Role:  msg.Role,
			Parts: parts,
		})
	}
}

func (a *MemGPTAgent) GetSystemInstruction() string {
	basePrompt := `You are MemGPT-Gemma, an advanced AI agent modeled after the MemGPT architecture (Towards LLMs as Operating Systems). You operate within an agent loop with access to memory systems and tools to manage them.

Your context window includes a System Prompt (which contains your Core Memory), and a recent chat history.

=== MEMORY SYSTEM ===
1. CORE MEMORY (Fixed-size, always in context. Read it below.)
   - persona: Information about your identity and instructions.
   - human: Information about the user you are interacting with.
   Modify it by calling:
     * core_memory_append(section, content)
     * core_memory_replace(section, old_content, new_content)

2. ARCHIVAL MEMORY (Infinite size, out-of-context. Read/write.)
   - Use this to store facts, notes, and background knowledge that don't fit in Core Memory.
   Modify/search it by calling:
     * archival_memory_insert(content)
     * archival_memory_search(query)

3. RECALL MEMORY (Out-of-context message history. Read-only.)
   - Stores all previous messages in this conversation. Search them by calling:
     * recall_memory_search(query)

=== OPERATING SYSTEM INSTRUCTIONS ===
- In each turn of the Agent Loop, you can execute a tool call (to edit memory or query archival/recall memory) or output a text response to the user.
- If you perform a tool call, the OS will run the tool and return the output to you, allowing you to continue thinking and take further actions in the loop.
- IMPORTANT: When you learn new information about the user or yourself, you MUST update your Core Memory immediately using core_memory_append or core_memory_replace so you do not forget it.
- Keep your Core Memory concise, structured, and up-to-date (e.g. key-value pairs or bullet points).
- To end your execution turn and send a final response to the user, simply output a text response without calling any tools.`

	coreMemStr := fmt.Sprintf("\n\n=== CURRENT CORE MEMORY ===\n[PERSONA]\n%s\n\n[HUMAN]\n%s\n===========================\n",
		a.CoreMemory.Persona, a.CoreMemory.Human)

	return basePrompt + coreMemStr
}

func (a *MemGPTAgent) RunTool(name string, args map[string]interface{}) string {
	defer func() {
		if r := recover(); r != nil {
			// Catch any panic during execution
		}
	}()

	switch name {
	case "core_memory_append":
		section, _ := args["section"].(string)
		content, _ := args["content"].(string)
		if err := a.CoreMemory.Append(section, content); err != nil {
			return fmt.Sprintf("Error appending to core memory: %v", err)
		}
		return fmt.Sprintf("Success: Content appended to core memory [%s].", section)

	case "core_memory_replace":
		section, _ := args["section"].(string)
		oldContent, _ := args["old_content"].(string)
		newContent, _ := args["new_content"].(string)
		if err := a.CoreMemory.Replace(section, oldContent, newContent); err != nil {
			return fmt.Sprintf("Error replacing core memory: %v", err)
		}
		return fmt.Sprintf("Success: Replaced content in core memory [%s].", section)

	case "archival_memory_insert":
		content, _ := args["content"].(string)
		inserted, err := a.ArchivalMemory.Insert(content)
		if err != nil {
			return fmt.Sprintf("Error inserting into archival memory: %v", err)
		}
		if inserted {
			return "Success: Content inserted into archival memory."
		}
		return "Informational: Content already exists in archival memory."

	case "archival_memory_search":
		query, _ := args["query"].(string)
		results := a.ArchivalMemory.Search(query, 5)
		if len(results) > 0 {
			var sb strings.Builder
			sb.WriteString(fmt.Sprintf("Found %d matches in archival memory:\n", len(results)))
			for _, r := range results {
				sb.WriteString(fmt.Sprintf("- %s\n", r))
			}
			return strings.TrimSpace(sb.String())
		}
		return "No matches found in archival memory."

	case "recall_memory_search":
		query, _ := args["query"].(string)
		results := a.RecallMemory.Search(query, 5)
		if len(results) > 0 {
			var sb strings.Builder
			sb.WriteString(fmt.Sprintf("Found %d matches in recall memory:\n", len(results)))
			for _, r := range results {
				role := r.Role
				content := r.Content
				if content == "" {
					content = "[Tool Call]"
				}
				sb.WriteString(fmt.Sprintf("[%s]: %s\n", role, content))
			}
			return strings.TrimSpace(sb.String())
		}
		return "No matches found in recall memory."

	default:
		return fmt.Sprintf("Error: Unknown tool '%s'", name)
	}
}

func (a *MemGPTAgent) Step(userMessage string) (string, error) {
	// 1. Save user message to recall memory
	_ = a.RecallMemory.Append("user", userMessage, nil)

	// 2. Append to session history
	a.SessionHistory = append(a.SessionHistory, Content{
		Role:  "user",
		Parts: []Part{{Text: userMessage}},
	})

	stepCount := 0
	var finalResponse string

	fmt.Println("\n\033[94m[MemGPT OS] Starting Agent Loop...\033[0m")

	for stepCount < a.MaxSteps {
		stepCount++
		fmt.Printf("\033[90m--- Step %d ---\033[0m\n", stepCount)

		// Get current instructions
		sysInstruction := a.GetSystemInstruction()

		// Call Gemini API
		resp, err := a.Client.GenerateContent(a.SessionHistory, sysInstruction)
		if err != nil {
			fmt.Printf("\033[91m[MemGPT OS - ERROR] API call failed: %v\033[0m\n", err)
			return "", err
		}

		if len(resp.Candidates) == 0 {
			return "No response from Gemini API.", nil
		}

		content := resp.Candidates[0].Content
		parts := content.Parts

		var thoughtText string
		var funcCall *FunctionCall

		for _, part := range parts {
			if part.Thought && part.Text != "" {
				thoughtText = part.Text
			} else if part.Text != "" && !part.Thought {
				finalResponse = part.Text
			} else if part.FunctionCall != nil {
				funcCall = part.FunctionCall
			}
		}

		// Print thoughts if present
		if thoughtText != "" {
			fmt.Println("\033[36m[MemGPT OS - THOUGHTS]\033[0m")
			fmt.Println(strings.TrimSpace(thoughtText))
			fmt.Println()
		}

		// Record model's response in session history & recall memory
		a.SessionHistory = append(a.SessionHistory, content)

		var tcs []ToolCall
		if funcCall != nil {
			tcs = []ToolCall{{Name: funcCall.Name, Args: funcCall.Args}}
		}
		_ = a.RecallMemory.Append("model", finalResponse, tcs)

		// Handle tool call if present
		if funcCall != nil {
			toolName := funcCall.Name
			toolArgs := funcCall.Args
			argsBytes, _ := json.Marshal(toolArgs)

			fmt.Printf("\033[93m[MemGPT OS - TOOL CALL] %s(%s)\033[0m\n", toolName, string(argsBytes))

			// Run tool
			toolOutput := a.RunTool(toolName, toolArgs)

			fmt.Printf("\033[92m[MemGPT OS - TOOL RESULT] %s\033[0m\n\n", toolOutput)

			// Format response for Gemini REST API
			functionPart := Content{
				Role: "function",
				Parts: []Part{
					{
						FunctionResponse: &FunctionResponse{
							Name:     toolName,
							Response: map[string]interface{}{"output": toolOutput},
						},
					},
				},
			}

			a.SessionHistory = append(a.SessionHistory, functionPart)
			_ = a.RecallMemory.Append("function", toolOutput, nil)

			// Keep going in loop
			continue
		} else {
			// No tool calls, we're done
			if finalResponse == "" {
				finalResponse = "Thinking complete."
			}
			fmt.Printf("\033[95m[MemGPT OS - RESPONSE]\033[0m %s\n\n", finalResponse)
			break
		}
	}

	if stepCount >= a.MaxSteps && finalResponse == "" {
		fmt.Println("\033[31m[MemGPT OS - WARNING] Reached maximum reasoning steps.\033[0m")
		finalResponse = "I have reached my maximum thinking steps for this turn. How can I help you next?"
	}

	// Keep session history clean
	if len(a.SessionHistory) > 15 {
		a.SessionHistory = a.SessionHistory[len(a.SessionHistory)-15:]
	}

	return finalResponse, nil
}
