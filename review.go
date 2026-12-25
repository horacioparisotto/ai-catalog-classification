package classify

import (
	"errors"
	"fmt"
	"sort"
)

// Choice is a reviewer's decision on a doubtful product.
type Choice string

const (
	ChooseForward  Choice = "forward"  // the first pass was right
	ChooseReversed Choice = "reversed" // the second pass was right
	ChooseBoth     Choice = "both"     // both apply: main and secondary
	ChooseOther    Choice = "other"    // neither; the reviewer names one
)

// ReviewItem is what a reviewer sees: the product, both answers and the
// reason it was flagged. No confidence scores, which anchor people.
type ReviewItem struct {
	ProductID string   `json:"product_id"`
	Text      string   `json:"text"`
	Forward   string   `json:"forward"`
	Reversed  string   `json:"reversed"`
	Reasons   []string `json:"reasons"`
}

// Decision is a reviewer's answer, kept with who made it.
type Decision struct {
	ProductID string `json:"product_id"`
	Choice    Choice `json:"choice"`
	Other     string `json:"other,omitempty"`
	Reviewer  string `json:"reviewer"`
}

// ReviewQueue lists the doubtful products for people, in a stable order.
// Safe and medium results are not queued: reviewing everything is how a
// review stops being read.
func ReviewQueue(products map[string]Product, results []Result) []ReviewItem {
	var q []ReviewItem
	for _, r := range results {
		if r.Zone != Doubtful {
			continue
		}
		q = append(q, ReviewItem{
			ProductID: r.ProductID,
			Text:      ProductText(products[r.ProductID]),
			Forward:   r.Forward.Primary,
			Reversed:  r.Reversed.Primary,
			Reasons:   r.Reasons,
		})
	}
	sort.Slice(q, func(a, b int) bool { return q[a].ProductID < q[b].ProductID })
	return q
}

// Apply writes a reviewer's decision onto the result. A human decision
// always wins and moves the product out of the doubtful zone.
func Apply(r *Result, d Decision, ix *Index) error {
	if d.Reviewer == "" {
		return errors.New("review: decision without a reviewer")
	}
	switch d.Choice {
	case ChooseForward:
		r.Primary, r.Secondary = r.Forward.Primary, ""
	case ChooseReversed:
		r.Primary, r.Secondary = r.Reversed.Primary, ""
	case ChooseBoth:
		r.Primary, r.Secondary = r.Forward.Primary, r.Reversed.Primary
	case ChooseOther:
		if _, ok := ix.Subcategory(d.Other); !ok {
			return fmt.Errorf("review: unknown subcategory %q", d.Other)
		}
		r.Primary, r.Secondary = d.Other, ""
	default:
		return fmt.Errorf("review: unknown choice %q", d.Choice)
	}
	r.Zone = Safe
	r.Reasons = []string{"reviewed by " + d.Reviewer}
	return nil
}

// FirstPickKept counts decisions where the reviewer kept the model's first
// pick as the main subcategory (forward or both). It tells you whether the
// model was close on the hard cases, which a strict exact-match rate hides.
func FirstPickKept(decisions []Decision) (kept, total int) {
	for _, d := range decisions {
		total++
		if d.Choice == ChooseForward || d.Choice == ChooseBoth {
			kept++
		}
	}
	return kept, total
}
