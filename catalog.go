// Package classify shows the core patterns behind a production catalog
// reclassification: embeddings propose candidate subcategories, a language
// model picks among them twice in opposite orders, the agreement sets a
// confidence zone, attributes are kept only with a verbatim quote, a blind
// judge with an arbiter measures accuracy per zone, and the doubtful zone
// goes to people.
//
// Rewritten from scratch: no employer code, prompts, taxonomy or data. The
// models sit behind small interfaces with deterministic fakes, so everything
// compiles and runs with no credentials.
package classify

import (
	"html"
	"regexp"
	"strings"
)

// Product is the text a classifier gets to see. Nothing else.
type Product struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	ShortDesc string `json:"short_description"`
	LongDesc  string `json:"long_description"`
}

// Subcategory is one leaf of the target taxonomy. Its name and description
// are what the product is compared against, so the description is written
// for the model, not for the website.
type Subcategory struct {
	ID          string `json:"id"`
	Category    string `json:"category"`
	Name        string `json:"name"`
	Description string `json:"description"`
}

// Text returns what gets embedded for a subcategory.
func (s Subcategory) Text() string { return s.Name + ". " + s.Description }

const (
	// longDescChars keeps the opening of the long description, where
	// operators say what the product is, and drops the itinerary detail that
	// follows and pulls every product toward the same generic neighbours.
	longDescChars = 450
	// maxTextChars caps the whole text so one verbose product can't dominate
	// the embedding budget or the prompt.
	maxTextChars = 1200
)

var tags = regexp.MustCompile(`<[^>]*>`)
var spaces = regexp.MustCompile(`\s+`)

// clean strips HTML and collapses whitespace. Without it, markup words such
// as "strong" or "nbsp" end up inside embeddings and quotes.
func clean(s string) string {
	s = tags.ReplaceAllString(s, " ")
	s = html.UnescapeString(s)
	return strings.TrimSpace(spaces.ReplaceAllString(s, " "))
}

// truncate cuts at a rune boundary.
func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n])
}

// ProductText builds the single text used for the embedding, the prompt and
// the quote check, so all three see exactly the same words.
func ProductText(p Product) string {
	parts := []string{clean(p.Name), clean(p.ShortDesc), truncate(clean(p.LongDesc), longDescChars)}
	var kept []string
	for _, s := range parts {
		if s != "" {
			kept = append(kept, s)
		}
	}
	return truncate(strings.Join(kept, ". "), maxTextChars)
}
