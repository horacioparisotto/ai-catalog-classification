// Command demo classifies the invented catalog in testdata with the fake
// models and prints the zones, the review queue and the evaluation. With
// OPENAI_API_KEY set it uses OpenAI instead (costs a few cents).
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"sort"

	classify "github.com/horacioparisotto/ai-catalog-classification"
)

func load(path string, v any) {
	b, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		log.Fatalf("%s: %v", path, err)
	}
}

func main() {
	ctx := context.Background()
	var subs []classify.Subcategory
	var products []classify.Product
	load("testdata/taxonomy.json", &subs)
	load("testdata/products.json", &products)

	var embedder classify.Embedder = classify.HashEmbedder{}
	if key := os.Getenv("OPENAI_API_KEY"); key != "" {
		embedder = classify.OpenAI{APIKey: key, EmbeddingModel: "text-embedding-3-small", DecisionModel: "gpt-4.1-mini"}
	}
	ix, err := classify.NewIndex(ctx, embedder, subs)
	if err != nil {
		log.Fatal(err)
	}

	var decider, validator classify.Decider
	// The demo's arbiter accepts near misses within the same top-level
	// category; in production the arbiter was a second strong model.
	var arbiter classify.Arbiter = classify.SameCategoryArbiter{Index: ix}
	if o, ok := embedder.(classify.OpenAI); ok {
		o.Index = ix
		decider = o
		v := o
		v.DecisionModel = "gpt-4.1"
		validator = v
	} else {
		// The fake decision model favours the first option, like real ones.
		decider = classify.KeywordDecider{Index: ix, FirstBias: 0.9}
		validator = classify.NearestDecider{}
	}

	c := classify.Classifier{Index: ix, Embedder: embedder, Decider: decider, TopK: 6}
	byID := map[string]classify.Product{}
	var results []classify.Result
	zones := map[classify.Zone]int{}
	for _, p := range products {
		byID[p.ID] = p
		r, err := c.Classify(ctx, p)
		if err != nil {
			log.Fatal(err)
		}
		results = append(results, r)
		zones[r.Zone]++
	}

	fmt.Printf("Classified %d products: %d safe, %d medium, %d doubtful\n\n",
		len(results), zones[classify.Safe], zones[classify.Medium], zones[classify.Doubtful])
	for _, r := range results {
		sec := ""
		if r.Secondary != "" {
			sec = " + " + r.Secondary
		}
		fmt.Printf("  %-4s %-9s %-18s %s\n", r.ProductID, r.Zone, r.Primary, sec)
	}

	fmt.Println("\nReview queue (doubtful only):")
	for _, item := range classify.ReviewQueue(byID, results) {
		fmt.Printf("  %s: forward %s, reversed %s (%v)\n", item.ProductID, item.Forward, item.Reversed, item.Reasons)
	}

	_, rep, err := (&classify.Evaluator{Validator: validator, Arbiter: arbiter}).Evaluate(ctx, byID, results)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\nEvaluation on %d products: %.0f%% match the blind validator, %.0f%% acceptable\n",
		rep.N, 100*rep.Match, 100*rep.Acceptable)
	var zs []string
	for z := range rep.ByZone {
		zs = append(zs, string(z))
	}
	sort.Strings(zs)
	for _, z := range zs {
		s := rep.ByZone[classify.Zone(z)]
		fmt.Printf("  %-9s %2d products, %.0f%% acceptable\n", z, s.N, 100*s.Acceptable)
	}

	text := classify.ProductText(byID["p01"])
	kept, rejected := classify.VerifyAttributes(text, []classify.Attribute{
		{Name: "difficulty", Value: "challenging", Quote: "climbs to the ice"},
		{Name: "includes_meal", Value: "yes", Quote: "Includes lunch box"},
		{Name: "includes_meal", Value: "yes", Quote: "a hot lunch at a mountain hut"},
	}, classify.Vocabulary{"difficulty": {"easy", "moderate", "challenging"}, "includes_meal": {"yes", "no"}})
	fmt.Printf("\nAttributes for p01: %d kept, %d rejected\n", len(kept), len(rejected))
	for _, r := range rejected {
		fmt.Printf("  dropped %s=%s: %s\n", r.Attribute.Name, r.Attribute.Value, r.Reason)
	}
}
