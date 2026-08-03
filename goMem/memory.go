package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// getDataPath returns the absolute path for the DB file, keeping it inside goMem folder
func getDataPath(filename string) string {
	// Check if we are running from the workspace root or from goMem
	if _, err := os.Stat("goMem"); err == nil {
		return filepath.Join("goMem", filename)
	}
	return filename
}

// CoreMemory represents fixed-size, context-bound memory
type CoreMemory struct {
	Persona  string `json:"persona"`
	Human    string `json:"human"`
	FilePath string `json:"-"`
}

func NewCoreMemory() *CoreMemory {
	cm := &CoreMemory{
		Persona:  "You are MemGPT-Gemma, an AI agent with self-editing memory modeled after the MemGPT architecture.",
		Human:    "",
		FilePath: getDataPath("core_memory.json"),
	}
	cm.Load()
	return cm
}

func (cm *CoreMemory) Load() {
	if _, err := os.Stat(cm.FilePath); err == nil {
		data, err := os.ReadFile(cm.FilePath)
		if err == nil {
			var temp struct {
				Persona string `json:"persona"`
				Human   string `json:"human"`
			}
			if err := json.Unmarshal(data, &temp); err == nil {
				cm.Persona = temp.Persona
				cm.Human = temp.Human
			}
		}
	}
}

func (cm *CoreMemory) Save() error {
	data, err := json.MarshalIndent(cm, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(cm.FilePath, data, 0644)
}

func (cm *CoreMemory) Append(section, content string) error {
	content = strings.TrimSpace(content)
	if section == "persona" {
		cm.Persona = strings.TrimSpace(cm.Persona + "\n" + content)
	} else if section == "human" {
		cm.Human = strings.TrimSpace(cm.Human + "\n" + content)
	} else {
		return fmt.Errorf("unknown section: %s", section)
	}
	return cm.Save()
}

func (cm *CoreMemory) Replace(section, oldContent, newContent string) error {
	if section == "persona" {
		if !strings.Contains(cm.Persona, oldContent) {
			return fmt.Errorf("content '%s' not found in persona core memory", oldContent)
		}
		cm.Persona = strings.Replace(cm.Persona, oldContent, newContent, -1)
	} else if section == "human" {
		if !strings.Contains(cm.Human, oldContent) {
			return fmt.Errorf("content '%s' not found in human core memory", oldContent)
		}
		cm.Human = strings.Replace(cm.Human, oldContent, newContent, -1)
	} else {
		return fmt.Errorf("unknown section: %s", section)
	}
	return cm.Save()
}

func (cm *CoreMemory) ToString() string {
	return fmt.Sprintf("=== CORE MEMORY ===\n[PERSONA]\n%s\n\n[HUMAN]\n%s\n===================", cm.Persona, cm.Human)
}

// ArchivalMemory represents search-optimized, out-of-context memory
type ArchivalMemory struct {
	Records  []string `json:"records"`
	FilePath string   `json:"-"`
}

func NewArchivalMemory() *ArchivalMemory {
	am := &ArchivalMemory{
		Records:  []string{},
		FilePath: getDataPath("archival_memory.json"),
	}
	am.Load()
	return am
}

func (am *ArchivalMemory) Load() {
	if _, err := os.Stat(am.FilePath); err == nil {
		data, err := os.ReadFile(am.FilePath)
		if err == nil {
			var records []string
			if err := json.Unmarshal(data, &records); err == nil {
				am.Records = records
			}
		}
	}
}

func (am *ArchivalMemory) Save() error {
	data, err := json.MarshalIndent(am.Records, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(am.FilePath, data, 0644)
}

func (am *ArchivalMemory) Insert(content string) (bool, error) {
	content = strings.TrimSpace(content)
	for _, r := range am.Records {
		if r == content {
			return false, nil // Already exists
		}
	}
	am.Records = append(am.Records, content)
	err := am.Save()
	return true, err
}

func (am *ArchivalMemory) Search(query string, limit int) []string {
	query = strings.ToLower(query)
	var results []string
	for _, r := range am.Records {
		if strings.Contains(strings.ToLower(r), query) {
			results = append(results, r)
			if len(results) >= limit {
				break
			}
		}
	}
	return results
}

// RecallMessage is a record of messages inside RecallMemory
type RecallMessage struct {
	Role      string     `json:"role"`
	Content   string     `json:"content"`
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
}

type ToolCall struct {
	Name string                 `json:"name"`
	Args map[string]interface{} `json:"args"`
}

// RecallMemory represents search-optimized chat history
type RecallMemory struct {
	Messages []RecallMessage `json:"messages"`
	FilePath string          `json:"-"`
}

func NewRecallMemory() *RecallMemory {
	rm := &RecallMemory{
		Messages: []RecallMessage{},
		FilePath: getDataPath("recall_memory.json"),
	}
	rm.Load()
	return rm
}

func (rm *RecallMemory) Load() {
	if _, err := os.Stat(rm.FilePath); err == nil {
		data, err := os.ReadFile(rm.FilePath)
		if err == nil {
			var messages []RecallMessage
			if err := json.Unmarshal(data, &messages); err == nil {
				rm.Messages = messages
			}
		}
	}
}

func (rm *RecallMemory) Save() error {
	data, err := json.MarshalIndent(rm.Messages, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(rm.FilePath, data, 0644)
}

func (rm *RecallMemory) Append(role, content string, toolCalls []ToolCall) error {
	msg := RecallMessage{
		Role:    role,
		Content: content,
	}
	if len(toolCalls) > 0 {
		msg.ToolCalls = toolCalls
	}
	rm.Messages = append(rm.Messages, msg)
	return rm.Save()
}

func (rm *RecallMemory) Search(query string, limit int) []RecallMessage {
	query = strings.ToLower(query)
	var results []RecallMessage
	for _, msg := range rm.Messages {
		if strings.Contains(strings.ToLower(msg.Content), query) {
			results = append(results, msg)
		}
	}
	// Return the most recent matches up to the limit
	if len(results) > limit {
		results = results[len(results)-limit:]
	}
	return results
}
