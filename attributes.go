package classify

import (
	"slices"
	"strings"
	"unicode"
)

// Attribute is a value the model extracted from a product, with the exact
// words that support it.
type Attribute struct {
	Name  string `json:"name"`
	Value string `json:"value"`
	Quote string `json:"quote"`
}

// Rejection explains why an attribute was dropped.
type Rejection struct {
	Attribute Attribute `json:"attribute"`
	Reason    string    `json:"reason"`
}

// Vocabulary lists the allowed values per attribute name.
type Vocabulary map[string][]string

// minQuoteRunes stops one-word "quotes" like "a" or "tour" from passing.
const minQuoteRunes = 4

// VerifyAttributes keeps an attribute only if its value is in the vocabulary
// and its quote appears, word for word, in the product text. A model asked
// to fill a field will fill it; requiring a quote that a few lines of code
// can check turns "sounds plausible" into "is written there".
func VerifyAttributes(productText string, attrs []Attribute, vocab Vocabulary) (kept []Attribute, rejected []Rejection) {
	haystack := normalize(productText)
	for _, a := range attrs {
		switch {
		case !slices.Contains(vocab[a.Name], a.Value):
			rejected = append(rejected, Rejection{a, "value not in vocabulary"})
		case len([]rune(strings.TrimSpace(a.Quote))) < minQuoteRunes:
			rejected = append(rejected, Rejection{a, "quote too short"})
		case !strings.Contains(haystack, normalize(a.Quote)):
			rejected = append(rejected, Rejection{a, "quote not found in product text"})
		default:
			kept = append(kept, a)
		}
	}
	return kept, rejected
}

// accents folds common accented Latin letters, so a multilingual catalog
// can be checked without pulling in a Unicode library.
var accents = map[rune]rune{
	'á': 'a', 'à': 'a', 'â': 'a', 'ã': 'a', 'ä': 'a',
	'é': 'e', 'è': 'e', 'ê': 'e', 'ë': 'e',
	'í': 'i', 'ì': 'i', 'î': 'i', 'ï': 'i',
	'ó': 'o', 'ò': 'o', 'ô': 'o', 'õ': 'o', 'ö': 'o',
	'ú': 'u', 'ù': 'u', 'û': 'u', 'ü': 'u',
	'ñ': 'n', 'ç': 'c',
}

// normalize lowercases, removes accents and collapses punctuation and
// whitespace, so "Ski-in / ski-out" matches "ski in ski out" but a
// paraphrase still doesn't match.
func normalize(s string) string {
	var b strings.Builder
	space := true
	for _, r := range strings.ToLower(s) {
		if base, ok := accents[r]; ok {
			r = base
		}
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			b.WriteRune(r)
			space = false
		default:
			if !space {
				b.WriteByte(' ')
				space = true
			}
		}
	}
	return strings.TrimSpace(b.String())
}
