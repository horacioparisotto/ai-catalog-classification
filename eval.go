package classify

import (
	"context"
	"fmt"
)

// Arbiter settles a disagreement between the pipeline and the validator: is
// the pipeline's answer acceptable for this product, even if it isn't the
// one the validator chose?
type Arbiter interface {
	Acceptable(ctx context.Context, productText, pipelinePick, validatorPick string) (bool, error)
}

// Graded is the evaluation of one product.
type Graded struct {
	ProductID  string `json:"product_id"`
	Zone       Zone   `json:"zone"`
	Match      bool   `json:"match"`
	Acceptable bool   `json:"acceptable"`
}

// ZoneScore is accuracy within one confidence zone.
type ZoneScore struct {
	N          int     `json:"n"`
	Acceptable float64 `json:"acceptable"`
}

// Report summarizes an evaluation run.
type Report struct {
	N          int                `json:"n"`
	Match      float64            `json:"match"`
	Acceptable float64            `json:"acceptable"`
	ByZone     map[Zone]ZoneScore `json:"by_zone"`
}

// Evaluator grades pipeline results with a stronger model that never sees
// the pipeline's answer. It picks on its own from the same candidates; only
// when the two differ does an arbiter look at both. Showing the judge the
// answer first would measure how often it agrees, not whether it's right.
type Evaluator struct {
	Validator Decider
	Arbiter   Arbiter
}

// Evaluate grades a sample of results. The products must be the ones the
// results came from.
func (e *Evaluator) Evaluate(ctx context.Context, products map[string]Product, results []Result) ([]Graded, Report, error) {
	graded := make([]Graded, 0, len(results))
	for _, r := range results {
		p, ok := products[r.ProductID]
		if !ok {
			return nil, Report{}, fmt.Errorf("evaluate: unknown product %s", r.ProductID)
		}
		text := ProductText(p)
		v, err := e.Validator.Decide(ctx, text, r.Top)
		if err != nil {
			return nil, Report{}, fmt.Errorf("validate %s: %w", r.ProductID, err)
		}
		g := Graded{ProductID: r.ProductID, Zone: r.Zone, Match: v.Primary == r.Primary}
		g.Acceptable = g.Match
		if !g.Match {
			g.Acceptable, err = e.Arbiter.Acceptable(ctx, text, r.Primary, v.Primary)
			if err != nil {
				return nil, Report{}, fmt.Errorf("arbitrate %s: %w", r.ProductID, err)
			}
		}
		graded = append(graded, g)
	}
	return graded, Summarize(graded), nil
}

// Summarize computes overall and per-zone rates. Per-zone numbers are the
// point: an overall 85% hides whether the errors sit where people will look.
func Summarize(graded []Graded) Report {
	rep := Report{N: len(graded), ByZone: map[Zone]ZoneScore{}}
	if len(graded) == 0 {
		return rep
	}
	var match, ok int
	counts := map[Zone][2]int{}
	for _, g := range graded {
		c := counts[g.Zone]
		c[0]++
		if g.Match {
			match++
		}
		if g.Acceptable {
			ok++
			c[1]++
		}
		counts[g.Zone] = c
	}
	rep.Match = float64(match) / float64(len(graded))
	rep.Acceptable = float64(ok) / float64(len(graded))
	for z, c := range counts {
		rep.ByZone[z] = ZoneScore{N: c[0], Acceptable: float64(c[1]) / float64(c[0])}
	}
	return rep
}
