package classify

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// OpenAI implements Embedder and Decider against the OpenAI HTTP API. It is
// optional: the tests and the demo use the fakes, and this file only runs
// when an API key is configured.
type OpenAI struct {
	APIKey         string
	BaseURL        string // defaults to https://api.openai.com/v1
	EmbeddingModel string // e.g. text-embedding-3-small
	DecisionModel  string // e.g. gpt-4.1-mini
	Index          *Index // optional: adds each candidate's name and description
	HTTP           *http.Client
}

func (o OpenAI) base() string {
	if o.BaseURL != "" {
		return strings.TrimRight(o.BaseURL, "/")
	}
	return "https://api.openai.com/v1"
}

func (o OpenAI) client() *http.Client {
	if o.HTTP != nil {
		return o.HTTP
	}
	return &http.Client{Timeout: 30 * time.Second}
}

func (o OpenAI) post(ctx context.Context, path string, body, out any) error {
	b, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, o.base()+path, bytes.NewReader(b))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+o.APIKey)
	req.Header.Set("Content-Type", "application/json")
	res, err := o.client().Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return fmt.Errorf("openai %s: status %d", path, res.StatusCode)
	}
	return json.NewDecoder(res.Body).Decode(out)
}

// Embed calls the embeddings endpoint once for a batch of texts.
func (o OpenAI) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	var res struct {
		Data []struct {
			Index     int       `json:"index"`
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
	}
	err := o.post(ctx, "/embeddings", map[string]any{"model": o.EmbeddingModel, "input": texts}, &res)
	if err != nil {
		return nil, err
	}
	out := make([][]float32, len(texts))
	for _, d := range res.Data {
		if d.Index < 0 || d.Index >= len(out) {
			return nil, fmt.Errorf("openai: embedding index %d out of range", d.Index)
		}
		out[d.Index] = d.Embedding
	}
	return out, nil
}

// decisionPrompt is a generic instruction, not the one used in production.
const decisionPrompt = `You classify a travel product into a subcategory.
Choose only from the numbered candidates. Answer with JSON:
{"primary": "<id>", "primary_confidence": <0-1>, "secondary": "<id or empty>", "secondary_confidence": <0-1>}
Add a secondary only if the product clearly belongs to two subcategories.`

// Decide asks the model to choose among the candidates, at temperature 0,
// with a JSON response. The answer is still checked by the caller: an id
// outside the candidates sends the product to the doubtful zone.
func (o OpenAI) Decide(ctx context.Context, text string, cands []Candidate) (Pick, error) {
	var list strings.Builder
	for i, c := range cands {
		fmt.Fprintf(&list, "%d. %s", i+1, c.SubcategoryID)
		if o.Index != nil {
			if sub, ok := o.Index.Subcategory(c.SubcategoryID); ok {
				fmt.Fprintf(&list, ": %s", sub.Text())
			}
		}
		list.WriteString("\n")
	}
	body := map[string]any{
		"model":           o.DecisionModel,
		"temperature":     0,
		"response_format": map[string]string{"type": "json_object"},
		"messages": []map[string]string{
			{"role": "system", "content": decisionPrompt},
			{"role": "user", "content": "Product:\n" + text + "\n\nCandidates:\n" + list.String()},
		},
	}
	var res struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := o.post(ctx, "/chat/completions", body, &res); err != nil {
		return Pick{}, err
	}
	if len(res.Choices) == 0 {
		return Pick{}, fmt.Errorf("openai: empty response")
	}
	var p Pick
	if err := json.Unmarshal([]byte(res.Choices[0].Message.Content), &p); err != nil {
		return Pick{}, fmt.Errorf("openai: invalid JSON answer: %w", err)
	}
	return p, nil
}
