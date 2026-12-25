package classify

import (
	"context"
	"hash/fnv"
	"math"
	"sort"
	"strings"
)

// The fakes below stand in for the models so the patterns run with no
// credentials. They are deliberately simple, and one of them is deliberately
// biased: that is what the two-pass check exists to catch.

// HashEmbedder is a bag-of-words embedder: each word is hashed into one of
// Dims buckets. Similar wording gives similar vectors, which is enough to
// exercise retrieval.
type HashEmbedder struct{ Dims int }

func (h HashEmbedder) Embed(_ context.Context, texts []string) ([][]float32, error) {
	dims := h.Dims
	if dims <= 0 {
		dims = 512
	}
	out := make([][]float32, len(texts))
	for i, t := range texts {
		v := make([]float32, dims)
		for _, w := range words(t) {
			f := fnv.New32a()
			f.Write([]byte(w))
			v[f.Sum32()%uint32(dims)]++
		}
		out[i] = v
	}
	return out, nil
}

// stop lists words too common to say anything about a subcategory.
var stop = map[string]bool{
	"a": true, "an": true, "and": true, "the": true, "of": true, "in": true, "on": true,
	"to": true, "for": true, "with": true, "by": true, "at": true, "from": true, "or": true,
	"is": true, "are": true, "your": true, "you": true, "our": true, "we": true, "this": true,
	"tour": true, "tours": true, "experience": true, "day": true,
}

// words lowercases, folds accents, drops stop words and trims a plural "s".
func words(s string) []string {
	var out []string
	for _, w := range strings.Fields(normalize(s)) {
		if stop[w] || len(w) < 3 {
			continue
		}
		if len(w) > 4 && strings.HasSuffix(w, "s") {
			w = w[:len(w)-1]
		}
		out = append(out, w)
	}
	return out
}

// KeywordDecider picks the candidate whose name and description share the
// most words with the product. FirstBias adds a bonus to whichever candidate
// is listed first, imitating the position bias of real language models.
type KeywordDecider struct {
	Index     *Index
	FirstBias float64
}

func (k KeywordDecider) Decide(_ context.Context, text string, cands []Candidate) (Pick, error) {
	product := map[string]bool{}
	for _, w := range words(text) {
		product[w] = true
	}
	s := make([]scored, len(cands))
	for i, c := range cands {
		sub, _ := k.Index.Subcategory(c.SubcategoryID)
		seen := map[string]bool{}
		for _, w := range words(sub.Text()) {
			if product[w] && !seen[w] {
				s[i].score++
				seen[w] = true
			}
		}
		if i == 0 {
			s[i].score += k.FirstBias
		}
		s[i].id = c.SubcategoryID
	}
	// Stable sort keeps the listed order on ties, which is exactly where
	// a biased model drifts toward the first option.
	sort.SliceStable(s, func(a, b int) bool { return s[a].score > s[b].score })

	p := Pick{Primary: s[0].id, PrimaryConfidence: confidence(s[0].score, next(s, 1))}
	if len(s) > 1 && s[1].score > 0 {
		p.Secondary = s[1].id
		p.SecondaryConfidence = confidence(s[1].score, next(s, 2))
	}
	return p, nil
}

type scored struct {
	id    string
	score float64
}

func next(s []scored, i int) float64 {
	if i < len(s) {
		return s[i].score
	}
	return 0
}

// confidence grows with the lead over the runner-up: a clear winner is
// confident, a tie is a coin flip.
func confidence(score, runnerUp float64) float64 {
	if score <= 0 {
		return 0
	}
	return math.Round((0.6+0.4*(score-runnerUp)/score)*100) / 100
}

// SameCategoryArbiter accepts a disagreement when both answers belong to the
// same top-level category: a near miss, not a wrong answer.
type SameCategoryArbiter struct{ Index *Index }

func (a SameCategoryArbiter) Acceptable(_ context.Context, _, pipeline, validator string) (bool, error) {
	p, ok1 := a.Index.Subcategory(pipeline)
	v, ok2 := a.Index.Subcategory(validator)
	return ok1 && ok2 && p.Category == v.Category, nil
}

// NearestDecider answers with the closest candidate by similarity, ignoring
// the order it was given. The demo uses it as an independent validator: it
// never sees the pipeline's answer and reasons differently from the
// keyword fake, so the two can disagree.
type NearestDecider struct{}

func (NearestDecider) Decide(_ context.Context, _ string, cands []Candidate) (Pick, error) {
	if len(cands) == 0 {
		return Pick{}, nil
	}
	best := cands[0]
	for _, c := range cands[1:] {
		if c.Similarity > best.Similarity || (c.Similarity == best.Similarity && c.SubcategoryID < best.SubcategoryID) {
			best = c
		}
	}
	return Pick{Primary: best.SubcategoryID, PrimaryConfidence: 1}, nil
}
