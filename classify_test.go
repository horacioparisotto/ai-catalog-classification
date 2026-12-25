package classify

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

var ctx = context.Background()

func testTaxonomy(t *testing.T) []Subcategory {
	t.Helper()
	var subs []Subcategory
	b, err := os.ReadFile("testdata/taxonomy.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &subs); err != nil {
		t.Fatal(err)
	}
	return subs
}

func testIndex(t *testing.T) *Index {
	t.Helper()
	ix, err := NewIndex(ctx, HashEmbedder{}, testTaxonomy(t))
	if err != nil {
		t.Fatal(err)
	}
	return ix
}

// --- product text ---

func TestProductTextStripsHTMLAndCapsLength(t *testing.T) {
	p := Product{
		Name:     "Glacier <b>trek</b>",
		LongDesc: "<p>Walk&nbsp;on <strong>ice</strong></p>" + strings.Repeat("x", 2000),
	}
	got := ProductText(p)
	if strings.Contains(got, "<") || strings.Contains(got, "strong") || strings.Contains(got, "nbsp") {
		t.Fatalf("markup leaked into text: %q", got[:60])
	}
	if !strings.HasPrefix(got, "Glacier trek. Walk") {
		t.Fatalf("unexpected start: %q", got[:30])
	}
	if n := len([]rune(got)); n > maxTextChars {
		t.Fatalf("text is %d runes, cap is %d", n, maxTextChars)
	}
}

func TestProductTextKeepsOnlyTheOpeningOfTheLongDescription(t *testing.T) {
	long := strings.Repeat("a", longDescChars) + " ITINERARY"
	if strings.Contains(ProductText(Product{Name: "n", LongDesc: long}), "ITINERARY") {
		t.Fatal("text past the first 450 characters of the long description was kept")
	}
}

// --- candidates ---

func TestNearestRanksTheObviousSubcategoryFirst(t *testing.T) {
	ix := testIndex(t)
	v, _ := HashEmbedder{}.Embed(ctx, []string{"Scuba diving course with an instructor, snorkeling gear included"})
	top := ix.Nearest(v[0], 3)
	if len(top) != 3 || top[0].SubcategoryID != "water.diving" {
		t.Fatalf("top = %+v", top)
	}
	if top[0].Similarity < top[1].Similarity {
		t.Fatal("candidates are not sorted by similarity")
	}
}

func TestCosineOfZeroVectorIsZero(t *testing.T) {
	if got := Cosine([]float32{0, 0}, []float32{1, 1}); got != 0 {
		t.Fatalf("got %v", got)
	}
}

// --- two passes and zones ---

// scripted answers one pick for the forward order and another for the
// reversed order, detected by which candidate comes first.
type scripted struct {
	first          string
	forward, rever Pick
}

func (s scripted) Decide(_ context.Context, _ string, c []Candidate) (Pick, error) {
	if c[0].SubcategoryID == s.first {
		return s.forward, nil
	}
	return s.rever, nil
}

func classifyWith(t *testing.T, d Decider, name string) Result {
	t.Helper()
	ix := testIndex(t)
	c := Classifier{Index: ix, Embedder: HashEmbedder{}, Decider: d, TopK: 5}
	r, err := c.Classify(ctx, Product{ID: "p", Name: name})
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func nearestFor(t *testing.T, name string) []Candidate {
	ix := testIndex(t)
	v, _ := HashEmbedder{}.Embed(ctx, []string{ProductText(Product{Name: name})})
	return ix.Nearest(v[0], 5)
}

func TestSafeWhenPassesAndEmbeddingAgreeConfidently(t *testing.T) {
	name := "Scuba diving course, underwater excursion"
	top := nearestFor(t, name)
	pick := Pick{Primary: top[0].SubcategoryID, PrimaryConfidence: 0.95}
	r := classifyWith(t, scripted{first: top[0].SubcategoryID, forward: pick, rever: pick}, name)
	if r.Zone != Safe {
		t.Fatalf("zone = %s, reasons %v", r.Zone, r.Reasons)
	}
}

func TestMediumWhenPassesAgreeButConfidenceIsLow(t *testing.T) {
	name := "Scuba diving course, underwater excursion"
	top := nearestFor(t, name)
	pick := Pick{Primary: top[0].SubcategoryID, PrimaryConfidence: 0.8}
	r := classifyWith(t, scripted{first: top[0].SubcategoryID, forward: pick, rever: pick}, name)
	if r.Zone != Medium {
		t.Fatalf("zone = %s", r.Zone)
	}
}

func TestMediumWhenPassesAgreeOnSomethingOtherThanTheNearest(t *testing.T) {
	name := "Scuba diving course, underwater excursion"
	top := nearestFor(t, name)
	pick := Pick{Primary: top[1].SubcategoryID, PrimaryConfidence: 0.99}
	r := classifyWith(t, scripted{first: top[0].SubcategoryID, forward: pick, rever: pick}, name)
	if r.Zone != Medium || r.Reasons[0] != "differs from nearest embedding" {
		t.Fatalf("zone = %s, reasons %v", r.Zone, r.Reasons)
	}
}

func TestDoubtfulWhenOrderChangesTheAnswer(t *testing.T) {
	name := "Boat trip with a snorkeling stop"
	top := nearestFor(t, name)
	r := classifyWith(t, scripted{
		first:   top[0].SubcategoryID,
		forward: Pick{Primary: top[0].SubcategoryID, PrimaryConfidence: 0.97},
		rever:   Pick{Primary: top[1].SubcategoryID, PrimaryConfidence: 0.97},
	}, name)
	if r.Zone != Doubtful {
		t.Fatalf("high confidence must not hide a disagreement; zone = %s", r.Zone)
	}
}

func TestDoubtfulWhenTheModelAnswersOutsideTheCandidates(t *testing.T) {
	name := "Boat trip with a snorkeling stop"
	top := nearestFor(t, name)
	made := Pick{Primary: "water.submarine", PrimaryConfidence: 1}
	r := classifyWith(t, scripted{first: top[0].SubcategoryID, forward: made, rever: made}, name)
	if r.Zone != Doubtful {
		t.Fatalf("zone = %s", r.Zone)
	}
}

func TestBiasedModelIsCaughtByTheReversedPass(t *testing.T) {
	ix := testIndex(t)
	// Strong enough bias to always answer the first option.
	c := Classifier{Index: ix, Embedder: HashEmbedder{}, Decider: KeywordDecider{Index: ix, FirstBias: 10}, TopK: 5}
	r, err := c.Classify(ctx, Product{ID: "p", Name: "Boat trip with a snorkeling stop"})
	if err != nil {
		t.Fatal(err)
	}
	if r.Zone != Doubtful {
		t.Fatalf("a model that always picks the first option must land in doubtful, got %s", r.Zone)
	}
}

func TestSecondaryNeedsAgreementConfidenceAndSimilarity(t *testing.T) {
	top := []Candidate{{"a", 0.80}, {"b", 0.76}, {"c", 0.50}}
	ok := Pick{Primary: "a", Secondary: "b", SecondaryConfidence: 0.8}
	if got := secondary(ok, ok, top); got != "b" {
		t.Fatalf("expected b, got %q", got)
	}
	far := Pick{Primary: "a", Secondary: "c", SecondaryConfidence: 0.9}
	if got := secondary(far, far, top); got != "" {
		t.Fatal("a secondary far below the main similarity must be dropped")
	}
	unsure := Pick{Primary: "a", Secondary: "b", SecondaryConfidence: 0.6}
	if got := secondary(unsure, unsure, top); got != "" {
		t.Fatal("a secondary under 0.70 confidence must be dropped")
	}
	other := Pick{Primary: "a", Secondary: "c", SecondaryConfidence: 0.9}
	if got := secondary(ok, other, top); got != "" {
		t.Fatal("passes that name different secondaries must keep none")
	}
}

type failing struct{}

func (failing) Decide(context.Context, string, []Candidate) (Pick, error) {
	return Pick{}, errors.New("rate limited")
}

func TestClassifyReportsModelErrors(t *testing.T) {
	ix := testIndex(t)
	c := Classifier{Index: ix, Embedder: HashEmbedder{}, Decider: failing{}}
	if _, err := c.Classify(ctx, Product{ID: "p", Name: "x"}); err == nil || !strings.Contains(err.Error(), "rate limited") {
		t.Fatalf("err = %v", err)
	}
}

// --- attributes ---

func TestAttributesNeedAVerbatimQuote(t *testing.T) {
	text := "Ski-in / ski-out chalet. Breakfast included. Ideal for families."
	vocab := Vocabulary{"meal": {"breakfast", "none"}, "access": {"ski-in"}, "audience": {"families"}}
	kept, rejected := VerifyAttributes(text, []Attribute{
		{"meal", "breakfast", "Breakfast included"}, // exact
		{"access", "ski-in", "ski in ski out"},      // punctuation differs: still a quote
		{"audience", "families", "great for kids"},  // paraphrase: rejected
		{"meal", "dinner", "Breakfast included"},    // value outside vocabulary
		{"audience", "families", "for"},             // too short to prove anything
	}, vocab)
	if len(kept) != 2 {
		t.Fatalf("kept %d, want 2: %+v", len(kept), kept)
	}
	want := []string{"quote not found in product text", "value not in vocabulary", "quote too short"}
	for i, r := range rejected {
		if r.Reason != want[i] {
			t.Errorf("rejection %d: %q, want %q", i, r.Reason, want[i])
		}
	}
}

func TestQuoteMatchIgnoresAccentsAndCase(t *testing.T) {
	kept, _ := VerifyAttributes("Excursión al GLACIAR con almuerzo", []Attribute{{"meal", "lunch", "excursion al glaciar"}}, Vocabulary{"meal": {"lunch"}})
	if len(kept) != 1 {
		t.Fatal("accents or case blocked a real quote")
	}
}

// --- evaluation ---

type fixedArbiter struct {
	ok    bool
	calls *int
}

func (a fixedArbiter) Acceptable(context.Context, string, string, string) (bool, error) {
	*a.calls++
	return a.ok, nil
}

func TestEvaluatorOnlyCallsTheArbiterOnDisagreement(t *testing.T) {
	products := map[string]Product{"p1": {ID: "p1", Name: "a"}, "p2": {ID: "p2", Name: "b"}}
	top := []Candidate{{"x", 0.9}, {"y", 0.8}}
	results := []Result{
		{ProductID: "p1", Primary: "x", Zone: Safe, Top: top},
		{ProductID: "p2", Primary: "y", Zone: Doubtful, Top: top},
	}
	calls := 0
	e := Evaluator{Validator: NearestDecider{}, Arbiter: fixedArbiter{ok: false, calls: &calls}}
	_, rep, err := e.Evaluate(ctx, products, results)
	if err != nil {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Fatalf("arbiter called %d times, want 1", calls)
	}
	if rep.Match != 0.5 || rep.ByZone[Safe].Acceptable != 1 || rep.ByZone[Doubtful].Acceptable != 0 {
		t.Fatalf("report = %+v", rep)
	}
}

func TestSummarizeEmpty(t *testing.T) {
	if rep := Summarize(nil); rep.N != 0 || len(rep.ByZone) != 0 {
		t.Fatalf("rep = %+v", rep)
	}
}

// --- review ---

func TestReviewQueueHoldsOnlyDoubtful(t *testing.T) {
	results := []Result{{ProductID: "b", Zone: Doubtful}, {ProductID: "a", Zone: Safe}, {ProductID: "c", Zone: Doubtful}}
	q := ReviewQueue(map[string]Product{}, results)
	if len(q) != 2 || q[0].ProductID != "b" || q[1].ProductID != "c" {
		t.Fatalf("queue = %+v", q)
	}
}

func TestApplyDecision(t *testing.T) {
	ix := testIndex(t)
	base := Result{Forward: Pick{Primary: "water.boat"}, Reversed: Pick{Primary: "water.diving"}, Zone: Doubtful}

	r := base
	if err := Apply(&r, Decision{Choice: ChooseBoth, Reviewer: "cs"}, ix); err != nil {
		t.Fatal(err)
	}
	if r.Primary != "water.boat" || r.Secondary != "water.diving" || r.Zone != Safe {
		t.Fatalf("both: %+v", r)
	}

	r = base
	if err := Apply(&r, Decision{Choice: ChooseOther, Other: "nope", Reviewer: "cs"}, ix); err == nil {
		t.Fatal("an unknown subcategory must be refused")
	}
	if err := Apply(&r, Decision{Choice: ChooseForward}, ix); err == nil {
		t.Fatal("a decision without a reviewer must be refused")
	}
}

func TestFirstPickKept(t *testing.T) {
	kept, total := FirstPickKept([]Decision{{Choice: ChooseForward}, {Choice: ChooseBoth}, {Choice: ChooseReversed}, {Choice: ChooseOther}})
	if kept != 2 || total != 4 {
		t.Fatalf("kept %d of %d", kept, total)
	}
}

// --- OpenAI adapter, against a local server ---

func TestOpenAIDecideSendsJSONModeAtTemperatureZero(t *testing.T) {
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer k" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		json.NewDecoder(r.Body).Decode(&body)
		w.Write([]byte(`{"choices":[{"message":{"content":"{\"primary\":\"water.boat\",\"primary_confidence\":0.93}"}}]}`))
	}))
	defer srv.Close()

	o := OpenAI{APIKey: "k", BaseURL: srv.URL, DecisionModel: "m", Index: testIndex(t)}
	p, err := o.Decide(ctx, "Catamaran cruise", []Candidate{{"water.boat", 0.9}})
	if err != nil {
		t.Fatal(err)
	}
	if p.Primary != "water.boat" || p.PrimaryConfidence != 0.93 {
		t.Fatalf("pick = %+v", p)
	}
	if body["temperature"].(float64) != 0 || body["response_format"].(map[string]any)["type"] != "json_object" {
		t.Fatalf("request = %v", body)
	}
	msgs := body["messages"].([]any)
	if !strings.Contains(msgs[1].(map[string]any)["content"].(string), "Boat trips and cruises") {
		t.Fatal("candidate descriptions missing from the prompt")
	}
}

func TestOpenAIErrorsOnBadStatus(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer srv.Close()
	_, err := OpenAI{BaseURL: srv.URL}.Embed(ctx, []string{"x"})
	if err == nil || !strings.Contains(err.Error(), "429") {
		t.Fatalf("err = %v", err)
	}
}
