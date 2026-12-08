package app

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"
)

const (
	defaultOllamaEndpoint = "http://localhost:11434"
	ollamaProbeTimeout    = 300 * time.Millisecond
)

type ollamaTagsResponse struct {
	Models []ollamaTagModel `json:"models"`
}

type ollamaTagModel struct {
	Name    string `json:"name"`
	Model   string `json:"model"`
	Details struct {
		Families []string `json:"families"`
	} `json:"details"`
}

// probeOllamaEndpoint checks whether Ollama is running locally with a vision-capable model
// using a fast 300ms timeout so UI and Mode 3 discovery never stall when Ollama is absent.
func probeOllamaEndpoint(ctx context.Context, endpoint string, client *http.Client) OllamaStatusDTO {
	ep := strings.TrimSpace(endpoint)
	if ep == "" {
		ep = defaultOllamaEndpoint
	}
	ep = strings.TrimRight(ep, "/")

	reqCtx, cancel := context.WithTimeout(ctx, ollamaProbeTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, ep+"/api/tags", nil)
	if err != nil {
		return OllamaStatusDTO{Available: false, Endpoint: ep}
	}

	if client == nil {
		client = &http.Client{Timeout: ollamaProbeTimeout}
	}
	resp, err := client.Do(req)
	if err != nil {
		return OllamaStatusDTO{Available: false, Endpoint: ep}
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return OllamaStatusDTO{Available: false, Endpoint: ep}
	}

	var parsed ollamaTagsResponse
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return OllamaStatusDTO{Available: false, Endpoint: ep}
	}

	visionModel := pickBestVisionModel(parsed.Models)
	if visionModel == "" {
		return OllamaStatusDTO{Available: false, Endpoint: ep}
	}
	return OllamaStatusDTO{
		Available: true,
		Endpoint:  ep,
		Model:     visionModel,
	}
}

func pickBestVisionModel(models []ollamaTagModel) string {
	preferredPrefixes := []string{
		"qwen2.5vl",
		"qwen2.5-vl",
		"llama3.2-vision",
		"llava",
		"moondream",
		"minicpm-v",
	}

	var visionCandidates []string
	for _, m := range models {
		name := strings.TrimSpace(m.Name)
		if name == "" {
			name = strings.TrimSpace(m.Model)
		}
		if name == "" || !isOllamaVisionModel(name, m.Details.Families) {
			continue
		}
		visionCandidates = append(visionCandidates, name)
	}
	if len(visionCandidates) == 0 {
		return ""
	}

	for _, pref := range preferredPrefixes {
		for _, cand := range visionCandidates {
			if strings.Contains(strings.ToLower(cand), pref) {
				return cand
			}
		}
	}
	return visionCandidates[0]
}

func isOllamaVisionModel(name string, families []string) bool {
	lowerName := strings.ToLower(name)
	visionTokens := []string{
		"qwen2.5vl",
		"qwen2.5-vl",
		"qwen2-vl",
		"qwen3-vl",
		"llama3.2-vision",
		"llama-vision",
		"llava",
		"bakllava",
		"moondream",
		"minicpm-v",
		"internvl",
		"cogvlm",
		"pixtral",
		"granite3.2-vision",
		"-vl",
		"-vision",
	}
	for _, tok := range visionTokens {
		if strings.Contains(lowerName, tok) {
			return true
		}
	}
	for _, fam := range families {
		switch strings.ToLower(strings.TrimSpace(fam)) {
		case "clip", "mllama", "qwen25vl", "qwen2vl", "qwen3vl", "vision":
			return true
		}
	}
	return false
}
