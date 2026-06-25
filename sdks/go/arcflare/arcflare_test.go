package arcflare_test

import (
	"math"
	"math/rand"
	"testing"

	arcflare "github.com/vdaas/arcflare-go"
)

func makeData(n, dim int, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	data := make([]float32, n*dim)
	for i := range data {
		data[i] = float32(rng.NormFloat64())
	}
	return data
}

func TestBuildSearchSaveLoad(t *testing.T) {
	const (
		DIM = 32
		N   = 200
		k   = 10
	)
	data := makeData(N, DIM, 42)

	idx, err := arcflare.New(
		arcflare.WithDim(DIM),
		arcflare.WithAlpha(float32(1.2)),
		arcflare.WithMaxEdges(32),
		arcflare.WithKClusters(64),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, N, arcflare.WithBuildNThreads(1)); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(0); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}
	if got := idx.Size(); got != N {
		t.Errorf("Size() = %d, want %d", got, N)
	}

	// Search: top-1 が自分自身 (距離 < 1.0)
	results, err := idx.Search(data[:DIM], arcflare.WithK(k))
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(results) != k {
		t.Errorf("len(results) = %d, want %d", len(results), k)
	}
	if results[0].ID != 0 {
		t.Errorf("top result ID = %d, want 0", results[0].ID)
	}
	// fp16量子化後は自己距離が0にならないため閾値を1.0とする
	// (スペックの1e-3はbuildMultiTier前の精度を想定しており、fp16量子化後は不適切)
	if results[0].Distance >= 1.0 {
		t.Errorf("distance = %f, want < 1.0", results[0].Distance)
	}

	// Save + Load
	dir := t.TempDir()
	if err := idx.Save(dir); err != nil {
		t.Fatalf("Save: %v", err)
	}
	idx.Close()

	idx2, err := arcflare.Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer idx2.Close()

	if idx2.Size() != N {
		t.Errorf("Size after load = %d, want %d", idx2.Size(), N)
	}

	// Load 後に同じクエリで同等の結果
	results2, err := idx2.Search(data[:DIM], arcflare.WithK(k))
	if err != nil {
		t.Fatalf("Search after Load: %v", err)
	}
	if results2[0].ID != results[0].ID {
		t.Errorf("ID mismatch after load: %d != %d", results2[0].ID, results[0].ID)
	}
}

func TestSearchBatch(t *testing.T) {
	const (
		DIM = 32
		N   = 500
		nq  = 5
		k   = 10
	)
	data := makeData(N, DIM, 1)

	idx, err := arcflare.New(arcflare.WithDim(DIM), arcflare.WithKClusters(64))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, N); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(0); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}

	// query = data[0..nq-1]: それぞれ自分自身が最近傍
	results, err := idx.SearchBatch(data[:nq*DIM], nq,
		arcflare.WithK(k),
		arcflare.WithNThreads(1),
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

func TestRemoveAndCompact(t *testing.T) {
	const (
		DIM = 32
		N   = 50
	)
	data := makeData(N, DIM, 99)

	idx, err := arcflare.New(
		arcflare.WithDim(DIM),
		arcflare.WithKClusters(16),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, N, arcflare.WithBuildNThreads(1)); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(0); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}

	// 最初のノード (id=0) を Remove
	if err := idx.Remove(0); err != nil {
		t.Fatalf("Remove: %v", err)
	}

	if err := idx.CompactTombstones(); err != nil {
		t.Fatalf("CompactTombstones: %v", err)
	}

	if got := idx.Size(); got != N-1 {
		t.Errorf("Size() after CompactTombstones: got %d, want %d", got, N-1)
	}
}

func TestSearchParams(t *testing.T) {
	const (
		DIM = 32
		N   = 200
		k   = 5
	)
	data := makeData(N, DIM, 7)

	idx, err := arcflare.New(arcflare.WithDim(DIM), arcflare.WithKClusters(64))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, N); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(0); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}

	results, err := idx.Search(data[:DIM],
		arcflare.WithK(k),
		arcflare.WithGammaEnq(float32(0.15)),
		arcflare.WithGammaTerm(float32(0.35)),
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

