package arcflare

import (
	"math"
	"math/rand"
	"testing"
)

func makeData(n, dim int, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	data := make([]float32, n*dim)
	for i := range data {
		data[i] = float32(rng.NormFloat64())
	}
	return data
}

func TestNewIndex(t *testing.T) {
	const (
		dim = 32
		n   = 200
	)
	data := makeData(n, dim, 42)

	idx, err := New(
		WithDim(dim),
		WithAlpha(float32(1.2)),
		WithMaxEdges(32),
		WithKClusters(64),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, n, WithBuildNThreads(1)); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(0); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}
	if got := idx.Size(); got != n {
		t.Errorf("Size() = %d, want %d", got, n)
	}
}

func TestSearch(t *testing.T) {
	const (
		dim = 32
		n   = 200
		k   = 10
	)
	data := makeData(n, dim, 42)

	idx, err := New(
		WithDim(dim),
		WithAlpha(float32(1.2)),
		WithMaxEdges(32),
		WithKClusters(64),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, n, WithBuildNThreads(1)); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(0); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}

	// query = data[0]: 最近傍は自分自身
	results, err := idx.Search(data[:dim], WithK(k))
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(results) != k {
		t.Errorf("len(results) = %d, want %d", len(results), k)
	}
	if results[0].ID != 0 {
		t.Errorf("top result ID = %d, want 0", results[0].ID)
	}
	// fp16量子化後は自己距離が 0 にならないため < 1.0 を閾値とする
	if results[0].Distance >= 1.0 {
		t.Errorf("distance = %f, want < 1.0", results[0].Distance)
	}
}

func TestSearchBatch(t *testing.T) {
	const (
		dim = 32
		n   = 500
		nq  = 5
		k   = 10
	)
	data := makeData(n, dim, 1)

	idx, err := New(WithDim(dim), WithKClusters(64))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, n); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(0); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}

	// query = data[0..nq-1]: それぞれ自分自身が最近傍
	results, err := idx.SearchBatch(data[:nq*dim], nq,
		WithK(k),
		WithNThreads(1),
	)
	if err != nil {
		t.Fatalf("SearchBatch: %v", err)
	}
	if len(results) != nq*k {
		t.Errorf("len(results) = %d, want %d", len(results), nq*k)
	}
	for qi := 0; qi < nq; qi++ {
		if got := results[qi*k].ID; got != uint32(qi) {
			t.Errorf("query[%d] top ID = %d, want %d", qi, got, qi)
		}
	}
}

func TestSaveLoad(t *testing.T) {
	const (
		dim = 32
		n   = 200
		k   = 10
	)
	data := makeData(n, dim, 42)

	idx, err := New(
		WithDim(dim),
		WithAlpha(float32(1.2)),
		WithMaxEdges(32),
		WithKClusters(64),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, n, WithBuildNThreads(1)); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(0); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}

	results, err := idx.Search(data[:dim], WithK(k))
	if err != nil {
		t.Fatalf("Search before save: %v", err)
	}

	dir := t.TempDir()
	if err := idx.Save(dir); err != nil {
		t.Fatalf("Save: %v", err)
	}

	idx2, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer idx2.Close()

	if idx2.Size() != n {
		t.Errorf("Size after load = %d, want %d", idx2.Size(), n)
	}

	results2, err := idx2.Search(data[:dim], WithK(k))
	if err != nil {
		t.Fatalf("Search after Load: %v", err)
	}
	if results2[0].ID != results[0].ID {
		t.Errorf("ID mismatch after load: %d != %d", results2[0].ID, results[0].ID)
	}
}

func TestSearchParams(t *testing.T) {
	const (
		dim = 32
		n   = 200
		k   = 5
	)
	data := makeData(n, dim, 7)

	idx, err := New(WithDim(dim), WithKClusters(64))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, n); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(0); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}

	results, err := idx.Search(data[:dim],
		WithK(k),
		WithGammaEnq(float32(0.15)),
		WithGammaTerm(float32(0.35)),
	)
	if err != nil {
		t.Fatalf("Search with custom params: %v", err)
	}
	if len(results) != k {
		t.Errorf("len(results) = %d, want %d", len(results), k)
	}
	if math.IsInf(float64(results[0].Distance), 1) {
		t.Error("top distance is Inf; search may have failed silently")
	}
}
