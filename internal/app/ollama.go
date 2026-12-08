package app

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"
)

const (
	defaultOllamaEndpoint = "http://localhost:11434"
	fallbackOllamaIPv4    = "http://127.0.0.1:11434"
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

type ollamaShowResponse struct {
	Capabilities []string `json:"capabilities"`
}

// probeOllamaEndpoint checks whether Ollama is running locally with a vision-capable model
// using a fast ~300ms timeout so UI and Mode 3 discovery never stall when Ollama is absent.
func probeOllamaEndpoint(ctx context.Context, endpoint string, client *http.Client) OllamaStatusDTO {
	ep := strings.TrimSpace(endpoint)
	candidates := []string{strings.TrimRight(ep, "/")}
	if ep == "" {
		candidates = []string{defaultOllamaEndpoint, fallbackOllamaIPv4}
	} else if strings.Contains(ep, "localhost") {
		candidates = append(candidates, strings.Replace(strings.TrimRight(ep, "/"), "localhost", "127.0.0.1", 1))
	}

	if client == nil {
		client = &http.Client{Timeout: ollamaProbeTimeout}
	}

	for _, candEp := range candidates {
		status, reachable := probeSingleOllamaEndpoint(ctx, candEp, client)
		if status.Available || reachable {
			return status
		}
	}
	return OllamaStatusDTO{Available: false, Endpoint: candidates[0]}
}

func probeSingleOllamaEndpoint(ctx context.Context, ep string, client *http.Client) (OllamaStatusDTO, bool) {
	reqCtx, cancel := context.WithTimeout(ctx, ollamaProbeTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, ep+"/api/tags", nil)
	if err != nil {
		return OllamaStatusDTO{Available: false, Endpoint: ep}, false
	}

	resp, err := client.Do(req)
	if err != nil {
		return OllamaStatusDTO{Available: false, Endpoint: ep}, false
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return OllamaStatusDTO{Available: false, Endpoint: ep}, false
	}

	var parsed ollamaTagsResponse
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return OllamaStatusDTO{Available: false, Endpoint: ep}, true
	}

	visionModel := pickBestVisionModel(ctx, ep, parsed.Models, client)
	if visionModel == "" {
		return OllamaStatusDTO{Available: false, Endpoint: ep}, true
	}
	return OllamaStatusDTO{
		Available: true,
		Endpoint:  ep,
		Model:     visionModel,
	}, true
}

func pickBestVisionModel(ctx context.Context, ep string, models []ollamaTagModel, client *http.Client) string {
	preferredPrefixes := []string{
		"qwen3-vl",
		"qwen3vl",
		"qwen2.5vl",
		"qwen2.5-vl",
		"llama3.2-vision",
		"llava",
		"gemma3",
		"moondream",
		"minicpm-v",
	}

	var visionCandidates []string
	var unknownCandidates []string
	for _, m := range models {
		name := strings.TrimSpace(m.Name)
		if name == "" {
			name = strings.TrimSpace(m.Model)
		}
		if name == "" {
			continue
		}
		if isOllamaVisionModel(name, m.Details.Families) {
			visionCandidates = append(visionCandidates, name)
		} else {
			unknownCandidates = append(unknownCandidates, name)
		}
	}

	// If no model matched known vision names/families, inspect /api/show capabilities
	// (Ollama exposes "vision" in capabilities for models like gemma3:4b+, ministral-3, or custom tags).
	if len(visionCandidates) == 0 && len(unknownCandidates) > 0 && client != nil {
		showCtx, cancel := context.WithTimeout(ctx, ollamaProbeTimeout)
		defer cancel()
		for _, name := range unknownCandidates {
			if queryModelHasVisionCapability(showCtx, ep, name, client) {
				visionCandidates = append(visionCandidates, name)
			}
		}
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

func queryModelHasVisionCapability(ctx context.Context, ep, modelName string, client *http.Client) bool {
	payload, err := json.Marshal(map[string]string{"model": modelName})
	if err != nil {
		return false
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, ep+"/api/show", bytes.NewReader(payload))
	if err != nil {
		return false
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false
	}
	var parsed ollamaShowResponse
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return false
	}
	for _, capName := range parsed.Capabilities {
		if strings.EqualFold(strings.TrimSpace(capName), "vision") {
			return true
		}
	}
	return false
}

func isOllamaVisionModel(name string, families []string) bool {
	lowerName := strings.ToLower(name)
	visionTokens := []string{
		"qwen3vl",
		"qwen3-vl",
		"qwen2.5vl",
		"qwen2.5-vl",
		"qwen2vl",
		"qwen2-vl",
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
		"mistral-small3.1",
		"ministral-3",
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
