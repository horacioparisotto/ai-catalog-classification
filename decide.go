package classify

import (
	"context"
	"fmt"
	"slices"
)

// Pick is what the model returns for one product: a main subcategory, an
// optional secondary one, and a confidence for each.
type Pick struct {
	Primary             string  `json:"primary"`
	PrimaryConfidence   float64 `json:"primary_confidence"`
	Secondary           string  `json:"secondary,omitempty"`
	SecondaryConfidence float64 `json:"secondary_confidence,omitempty"`
}

// Decider chooses among candidates. In production a language model at
// temperature 0 answering in JSON; tests use scripted fakes.
type Decider interface {
	Decide(ctx context.Context, productText string, candidates []Candidate) (Pick, error)
}

// Zone says how much to trust a classification.
type Zone string

const (
	// Safe: both passes and the nearest embedding agree, with high confidence.
	Safe Zone = "safe"
	// Medium: both passes agree, but the embedding or the confidence doesn't.
	Medium Zone = "medium"
	// Doubtful: the passes disagree, or the model answered outside the
	// candidates. These go to people.
	Doubtful Zone = "doubtful"
)

// Thresholds chosen on a tuning sample.
const (
	safeConfidence      = 0.90
	secondaryConfidence = 0.70
	// A secondary must be nearly as close as the main one by embeddings, so
	// the model can't attach a loosely related category just because it can.
	secondarySimilarityRatio = 0.90
)

// Result is one classified product.
type Result struct {
	ProductID string      `json:"product_id"`
	Primary   string      `json:"primary"`
	Secondary string      `json:"secondary,omitempty"`
	Zone      Zone        `json:"zone"`
	Nearest   string      `json:"nearest"`
	Forward   Pick        `json:"forward"`
	Reversed  Pick        `json:"reversed"`
	Reasons   []string    `json:"reasons,omitempty"`
	Top       []Candidate `json:"-"`
}

// Classifier wires the two steps together.
type Classifier struct {
	Index    *Index
	Embedder Embedder
	Decider  Decider
	TopK     int
}

// Classify embeds the product, takes the nearest candidates and asks the
// model twice: once in similarity order and once reversed. Language models
// favour options that appear first; if the answer changes when the order
// does, the model wasn't sure, whatever confidence it reported.
func (c *Classifier) Classify(ctx context.Context, p Product) (Result, error) {
	text := ProductText(p)
	vecs, err := c.Embedder.Embed(ctx, []string{text})
	if err != nil {
		return Result{}, fmt.Errorf("embed %s: %w", p.ID, err)
	}
	k := c.TopK
	if k <= 0 {
		k = DefaultTopK
	}
	top := c.Index.Nearest(vecs[0], k)

	forward, err := c.Decider.Decide(ctx, text, top)
	if err != nil {
		return Result{}, fmt.Errorf("decide %s (forward): %w", p.ID, err)
	}
	reversed := slices.Clone(top)
	slices.Reverse(reversed)
	backward, err := c.Decider.Decide(ctx, text, reversed)
	if err != nil {
		return Result{}, fmt.Errorf("decide %s (reversed): %w", p.ID, err)
	}

	r := Result{ProductID: p.ID, Nearest: top[0].SubcategoryID, Forward: forward, Reversed: backward, Top: top}
	r.Zone, r.Reasons = zone(forward, backward, top)
	r.Primary = forward.Primary
	if r.Zone != Doubtful {
		r.Secondary = secondary(forward, backward, top)
	}
	return r, nil
}

// zone applies the agreement rules and says why, so a reviewer can see what
// went wrong instead of only a label.
func zone(a, b Pick, top []Candidate) (Zone, []string) {
	var reasons []string
	if !inCandidates(a.Primary, top) || !inCandidates(b.Primary, top) {
		return Doubtful, append(reasons, "answer outside the candidates")
	}
	if a.Primary != b.Primary {
		return Doubtful, append(reasons, "passes disagree")
	}
	if a.Primary != top[0].SubcategoryID {
		reasons = append(reasons, "differs from nearest embedding")
	}
	if min(a.PrimaryConfidence, b.PrimaryConfidence) < safeConfidence {
		reasons = append(reasons, "confidence below 0.90")
	}
	if len(reasons) > 0 {
		return Medium, reasons
	}
	return Safe, nil
}

// secondary keeps an extra subcategory only when both passes name it, the
// model is confident enough, and its similarity is close to the main one's.
func secondary(a, b Pick, top []Candidate) string {
	if a.Secondary == "" || a.Secondary != b.Secondary || a.Secondary == a.Primary {
		return ""
	}
	if min(a.SecondaryConfidence, b.SecondaryConfidence) < secondaryConfidence {
		return ""
	}
	main, okMain := similarity(a.Primary, top)
	sec, okSec := similarity(a.Secondary, top)
	if !okMain || !okSec || sec < secondarySimilarityRatio*main {
		return ""
	}
	return a.Secondary
}

func inCandidates(id string, top []Candidate) bool {
	_, ok := similarity(id, top)
	return ok
}

func similarity(id string, top []Candidate) (float64, bool) {
	for _, c := range top {
		if c.SubcategoryID == id {
			return c.Similarity, true
		}
	}
	return 0, false
}
