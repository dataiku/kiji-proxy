package providers

import (
	"fmt"
	"log"
	"net/http"
	"strings"

	pii "github.com/dataiku/kiji-proxy/src/backend/pii/detectors"
)

const (
	ProviderTypeMistral      ProviderType = "mistral"
	ProviderSubpathMistral   string       = "/v1/chat/completions"
	ProviderAPIDomainMistral string       = "api.mistral.ai"
	ProviderNameMistral      string       = "Mistral"
)

type MistralProvider struct {
	apiDomain         string
	apiKey            string
	additionalHeaders map[string]string
}

func NewMistralProvider(apiDomain string, apiKey string, additionalHeaders map[string]string) *MistralProvider {
	return &MistralProvider{apiDomain: apiDomain, apiKey: apiKey, additionalHeaders: additionalHeaders}
}

func (p *MistralProvider) GetName() string {
	return ProviderNameMistral
}

func (p *MistralProvider) GetType() ProviderType {
	return ProviderTypeMistral
}

func (p *MistralProvider) GetBaseURL(useHttps bool) string {
	return normalizeBaseURL(p.apiDomain, useHttps)
}

func (p *MistralProvider) ExtractRequestText(data map[string]interface{}) (string, error) {
	// Mistral uses same "messages" format as OpenAI
	messages, ok := data["messages"].([]interface{})
	if !ok {
		return "", fmt.Errorf("no messages field in Mistral request")
	}

	var result strings.Builder
	for _, msg := range messages {
		msgMap, ok := msg.(map[string]interface{})
		if !ok {
			continue
		}
		writeMistralContentText(&result, msgMap["content"])
	}
	return result.String(), nil
}

func writeMistralContentText(result *strings.Builder, content interface{}) {
	switch c := content.(type) {
	case string:
		result.WriteString(c + "\n")
	case []interface{}:
		for _, part := range c {
			partMap, ok := part.(map[string]interface{})
			if !ok {
				continue
			}
			if text, ok := partMap["text"].(string); ok {
				result.WriteString(text + "\n")
			}
			if thinkingParts, ok := partMap["thinking"].([]interface{}); ok {
				for _, tp := range thinkingParts {
					tpMap, ok := tp.(map[string]interface{})
					if !ok {
						continue
					}
					if text, ok := tpMap["text"].(string); ok {
						result.WriteString(text + "\n")
					}
				}
			}
		}
	}
}

func (p *MistralProvider) ExtractResponseText(data map[string]interface{}) (string, error) {
	// Mistral uses same "choices" format as OpenAI
	choices, ok := data["choices"].([]interface{})
	if !ok || len(choices) == 0 {
		return "", fmt.Errorf("no choices in Mistral response")
	}

	var result strings.Builder
	for i := range choices {
		choice := choices[i].(map[string]interface{})

		message, ok := choice["message"].(map[string]interface{})
		if !ok {
			continue
		}
		writeMistralContentText(&result, message["content"])
	}

	return result.String(), nil
}

func (p *MistralProvider) CreateMaskedRequest(maskedRequest map[string]interface{}, maskPIIInText maskPIIInTextType) (map[string]string, *[]pii.Entity, error) {
	// Mistral uses same "messages" format as OpenAI
	maskedToOriginal := make(map[string]string)
	var entities []pii.Entity

	messages, ok := maskedRequest["messages"].([]interface{})
	if !ok {
		return maskedToOriginal, &entities, fmt.Errorf("no messages field in request")
	}

	for _, msg := range messages {
		msgMap, ok := msg.(map[string]interface{})
		if !ok {
			continue
		}
		maskChatMessageContent(msgMap, maskPIIInText, maskedToOriginal, &entities)
		maskMistralThinking(msgMap["content"], maskPIIInText, maskedToOriginal, &entities)
	}

	return maskedToOriginal, &entities, nil
}

// maskMistralThinking masks the nested text of "thinking" content parts, in
// place. RestoreMaskedResponse puts the original PII back there, so a client
// that replays the assistant message would otherwise send it unmasked.
func maskMistralThinking(content interface{}, maskPIIInText maskPIIInTextType, maskedToOriginal map[string]string, entities *[]pii.Entity) {
	parts, ok := content.([]interface{})
	if !ok {
		return
	}
	for _, part := range parts {
		partMap, ok := part.(map[string]interface{})
		if !ok {
			continue
		}
		// "thinking" is itself an array of content parts.
		if thinking, ok := partMap["thinking"].([]interface{}); ok {
			maskChatMessageContent(map[string]interface{}{messageContentKey: thinking}, maskPIIInText, maskedToOriginal, entities)
		}
	}
}

//nolint:dupl
func (p *MistralProvider) RestoreMaskedResponse(maskedResponse map[string]interface{}, maskedToOriginal map[string]string, interceptionNotice string, restorePII restorePIIType, getLogResponses getLogResponsesType, getLogVerbose getLogVerboseType, getAddProxyNotice getAddProxyNotice) error {
	// Mistral uses same "choices" format as OpenAI
	choices, ok := maskedResponse["choices"].([]interface{})
	if !ok || len(choices) == 0 {
		return fmt.Errorf("no choices in Mistral response")
	}

	restoreText := func(content string) string {
		restoredContent := restorePII(content, maskedToOriginal)
		if restoredContent != content && getLogResponses() {
			log.Printf("PII restored in response content")
			if getLogVerbose() {
				log.Printf("Original response content: %s", content)
				log.Printf("Restored response content: %s", restoredContent)
			}
		}
		return restoredContent
	}
	addNotice := getAddProxyNotice()

	err := fmt.Errorf("no PII to reverse in Mistral response 'choices' field")
	for i := range choices {
		choice := choices[i].(map[string]interface{})

		message, ok := choice["message"].(map[string]interface{})
		if !ok {
			log.Printf("No message in 'choice', continuing to next 'choice'.")
			continue
		}

		switch content := message["content"].(type) {
		case string:
			// Reverse the PII in the 'content' of the current 'choice'
			restored := restoreText(content)
			if addNotice {
				restored += interceptionNotice
			}
			message["content"] = restored
			err = nil
		case []interface{}:
			var lastTextPart map[string]interface{}
			for _, part := range content {
				partMap, ok := part.(map[string]interface{})
				if !ok {
					continue
				}
				if text, ok := partMap["text"].(string); ok {
					partMap["text"] = restoreText(text)
					lastTextPart = partMap
					err = nil
				}
				if thinkingParts, ok := partMap["thinking"].([]interface{}); ok {
					for _, tp := range thinkingParts {
						tpMap, ok := tp.(map[string]interface{})
						if !ok {
							continue
						}
						if text, ok := tpMap["text"].(string); ok {
							tpMap["text"] = restoreText(text)
							err = nil
						}
					}
				}
			}
			if addNotice && lastTextPart != nil {
				if text, ok := lastTextPart["text"].(string); ok {
					lastTextPart["text"] = text + interceptionNotice
				}
			}
		default:
			log.Printf("No content in message, continuing to next 'choice'.")
			continue
		}
	}

	return err
}

func (p *MistralProvider) SetAuthHeaders(req *http.Request) {
	// Check if API key already present in request
	if apiKey := req.Header.Get("Authorization"); apiKey != "" {
		return
	}
	req.Header.Set("Authorization", "Bearer "+p.apiKey)
}

func (p *MistralProvider) SetAddlHeaders(req *http.Request) {
	for key, value := range p.additionalHeaders {
		req.Header.Set(key, value)
	}
}
