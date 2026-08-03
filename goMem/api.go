package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

// Structs mapping to the Gemini API JSON

type GeminiRequest struct {
	Contents          []Content          `json:"contents"`
	Tools             []Tool             `json:"tools,omitempty"`
	SystemInstruction *SystemInstruction `json:"systemInstruction,omitempty"`
}

type Content struct {
	Role  string `json:"role"`
	Parts []Part `json:"parts"`
}

type Part struct {
	Text             string            `json:"text,omitempty"`
	Thought          bool              `json:"thought,omitempty"`
	FunctionCall     *FunctionCall     `json:"functionCall,omitempty"`
	FunctionResponse *FunctionResponse `json:"functionResponse,omitempty"`
}

type FunctionCall struct {
	Name string                 `json:"name"`
	Args map[string]interface{} `json:"args"`
	ID   string                 `json:"id,omitempty"`
}

type FunctionResponse struct {
	Name     string                 `json:"name"`
	Response map[string]interface{} `json:"response"`
}

type Tool struct {
	FunctionDeclarations []FunctionDeclaration `json:"functionDeclarations"`
}

type FunctionDeclaration struct {
	Name        string     `json:"name"`
	Description string     `json:"description"`
	Parameters  SchemaType `json:"parameters"`
}

type SchemaType struct {
	Type       string                `json:"type"`
	Properties map[string]SchemaProp `json:"properties,omitempty"`
	Required   []string              `json:"required,omitempty"`
}

type SchemaProp struct {
	Type        string   `json:"type"`
	Description string   `json:"description,omitempty"`
	Enum        []string `json:"enum,omitempty"`
}

type SystemInstruction struct {
	Parts []Part `json:"parts"`
}

type GeminiResponse struct {
	Candidates []Candidate `json:"candidates"`
}

type Candidate struct {
	Content Content `json:"content"`
}

// GeminiClient handles communication with the Generative Language REST API
type GeminiClient struct {
	APIKey     string
	Model      string
	HTTPClient *http.Client
}

func NewGeminiClient(apiKey string) *GeminiClient {
	return &GeminiClient{
		APIKey: apiKey,
		Model:  "models/gemma-4-26b-a4b-it",
		HTTPClient: &http.Client{
			Timeout: 45 * time.Second,
		},
	}
}

func (c *GeminiClient) GetToolDeclarations() []Tool {
	return []Tool{
		{
			FunctionDeclarations: []FunctionDeclaration{
				{
					Name:        "core_memory_append",
					Description: "Append content to a core memory section (either 'human' or 'persona'). Use this to save new details you learned.",
					Parameters: SchemaType{
						Type: "OBJECT",
						Properties: map[string]SchemaProp{
							"section": {
								Type:        "STRING",
								Description: "The section of core memory to edit",
								Enum:        []string{"human", "persona"},
							},
							"content": {
								Type:        "STRING",
								Description: "The text to append to this section",
							},
						},
						Required: []string{"section", "content"},
					},
				},
				{
					Name:        "core_memory_replace",
					Description: "Replace a specific substring in a core memory section with new text. Use this to update old information or correct mistakes.",
					Parameters: SchemaType{
						Type: "OBJECT",
						Properties: map[string]SchemaProp{
							"section": {
								Type:        "STRING",
								Description: "The section of core memory to edit",
								Enum:        []string{"human", "persona"},
							},
							"old_content": {
								Type:        "STRING",
								Description: "The exact substring you want to replace",
							},
							"new_content": {
								Type:        "STRING",
								Description: "The new text to replace old_content with",
							},
						},
						Required: []string{"section", "old_content", "new_content"},
					},
				},
				{
					Name:        "archival_memory_insert",
					Description: "Write a snippet of text to archival memory. Useful for archiving facts, logs, or notes that do not fit in Core Memory.",
					Parameters: SchemaType{
						Type: "OBJECT",
						Properties: map[string]SchemaProp{
							"content": {
								Type:        "STRING",
								Description: "The snippet of text to insert",
							},
						},
						Required: []string{"content"},
					},
				},
				{
					Name:        "archival_memory_search",
					Description: "Search archival memory for entries containing the query.",
					Parameters: SchemaType{
						Type: "OBJECT",
						Properties: map[string]SchemaProp{
							"query": {
								Type:        "STRING",
								Description: "The keyword search query",
							},
						},
						Required: []string{"query"},
					},
				},
				{
					Name:        "recall_memory_search",
					Description: "Search conversational recall history for messages containing the query.",
					Parameters: SchemaType{
						Type: "OBJECT",
						Properties: map[string]SchemaProp{
							"query": {
								Type:        "STRING",
								Description: "The keyword search query",
							},
						},
						Required: []string{"query"},
					},
				},
			},
		},
	}
}

func (c *GeminiClient) GenerateContent(contents []Content, systemInstruction string) (*GeminiResponse, error) {
	url := fmt.Sprintf("https://generativelanguage.googleapis.com/v1beta/%s:generateContent?key=%s", c.Model, c.APIKey)

	reqPayload := GeminiRequest{
		Contents: contents,
		Tools:    c.GetToolDeclarations(),
	}

	if systemInstruction != "" {
		reqPayload.SystemInstruction = &SystemInstruction{
			Parts: []Part{{Text: systemInstruction}},
		}
	}

	payloadBytes, err := json.Marshal(reqPayload)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	req, err := http.NewRequest("POST", url, bytes.NewBuffer(payloadBytes))
	if err != nil {
		return nil, fmt.Errorf("failed to create http request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("http request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		var errBuf bytes.Buffer
		errBuf.ReadFrom(resp.Body)
		return nil, fmt.Errorf("gemini api returned status %d: %s", resp.StatusCode, errBuf.String())
	}

	var geminiResp GeminiResponse
	if err := json.NewDecoder(resp.Body).Decode(&geminiResp); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	return &geminiResp, nil
}
