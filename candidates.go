package classify

import (
	"context"
	"errors"
	"math"
	"sort"
)

// Embedder turns texts into vectors. In production this is an embeddings
// API; tests and the demo use HashEmbedder.
type Embedder interface {
	Embed(ctx context.Context, texts []string) ([][]float32, error)
}

// Candidate is a subcategory proposed for a product, with its cosine
// similarity to the product text.
type Candidate struct {
	SubcategoryID string  `json:"subcategory_id"`
	Similarity    float64 `json:"similarity"`
}

// DefaultTopK is how many candidates the model chooses from. Ninety options
// in one prompt was unreliable; the right answer was almost always among the
// 30 nearest, and 30 keeps the prompt short.
const DefaultTopK = 30

// Index holds the embedded taxonomy. Subcategories are embedded once per run,
// products one by one.
type Index struct {
	subs    []Subcategory
	vectors [][]float32
}

// NewIndex embeds every subcategory.
func NewIndex(ctx context.Context, e Embedder, subs []Subcategory) (*Index, error) {
	if len(subs) == 0 {
		return nil, errors.New("classify: empty taxonomy")
	}
	texts := make([]string, len(subs))
	for i, s := range subs {
		texts[i] = s.Text()
	}
	vecs, err := e.Embed(ctx, texts)
	if err != nil {
		return nil, err
	}
	if len(vecs) != len(subs) {
		return nil, errors.New("classify: embedder returned the wrong number of vectors")
	}
	return &Index{subs: subs, vectors: vecs}, nil
}

// Subcategory looks up a leaf by id.
func (ix *Index) Subcategory(id string) (Subcategory, bool) {
	for _, s := range ix.subs {
		if s.ID == id {
			return s, true
		}
	}
	return Subcategory{}, false
}

// Nearest returns the k subcategories closest to a product vector, best
// first. Ties are broken by id so runs are reproducible.
func (ix *Index) Nearest(v []float32, k int) []Candidate {
	out := make([]Candidate, len(ix.subs))
	for i, s := range ix.subs {
		out[i] = Candidate{SubcategoryID: s.ID, Similarity: Cosine(v, ix.vectors[i])}
	}
	sort.Slice(out, func(a, b int) bool {
		if out[a].Similarity != out[b].Similarity {
			return out[a].Similarity > out[b].Similarity
		}
		return out[a].SubcategoryID < out[b].SubcategoryID
	})
	if k > 0 && k < len(out) {
		out = out[:k]
	}
	return out
}

// Cosine similarity; zero vectors score 0 instead of NaN.
func Cosine(a, b []float32) float64 {
	if len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}
