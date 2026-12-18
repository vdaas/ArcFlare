package arcflare

import (
	"math/rand"
	"os"
	"testing"
)

func TestUnifiedDenseAndSaveLoad(t *testing.T) {
	const n, d = 300, 32
	rng := rand.New(rand.NewSource(42))
	data := make([]float32, n*d)
	for i := range data {
		data[i] = float32(rng.NormFloat64())
	}

	cfg := DefaultConfig(d, MetricL2)
	cfg.M = 16
	cfg.EfConstruction = 100
	cfg.Advanced.NThreads = 1

	idx, err := NewWithConfig(cfg)
	if err != nil {
		t.Fatalf("NewWithConfig: %v", err)
	}
	defer idx.Close()

	if err := idx.Build(data); err != nil {
		t.Fatalf("Build: %v", err)
	}
	if idx.Size() != n {
		t.Fatalf("expected size %d, got %d", n, idx.Size())
	}

	sc := DefaultSearchConfig(5, 64)
	res, err := idx.Query(data[:d], sc)
	if err != nil || len(res) == 0 || res[0].ID != 0 {
		t.Fatalf("Query failed: res=%v err=%v", res, err)
	}

	batch, err := idx.QueryBatch(data[:2*d], 2, sc)
	if err != nil || len(batch) != 2 || batch[1][0].ID != 1 {
		t.Fatalf("QueryBatch failed: batch=%v err=%v", batch, err)
	}

	dir := "/tmp/af_go_unified_dense"
	_ = os.RemoveAll(dir)
	defer os.RemoveAll(dir)
	if err := idx.SaveUnified(dir); err != nil {
		t.Fatalf("SaveUnified: %v", err)
	}
	loaded, err := LoadUnified(dir)
	if err != nil {
		t.Fatalf("LoadUnified: %v", err)
	}
	defer loaded.Close()

	res2, err := loaded.Query(data[:d], sc)
	if err != nil || len(res2) == 0 || res2[0].ID != 0 {
		t.Fatalf("loaded Query failed: res=%v err=%v", res2, err)
	}
}

func TestUnifiedHamming(t *testing.T) {
	const n, bits = 250, 128
	const rowBytes = bits / 8
	rng := rand.New(rand.NewSource(7))
	data := make([]byte, n*rowBytes)
	rng.Read(data)

	cfg := DefaultConfig(bits, MetricHamming)
	cfg.M = 16
	cfg.EfConstruction = 100
	cfg.Advanced.NThreads = 1

	idx, err := NewWithConfig(cfg)
	if err != nil {
		t.Fatalf("NewWithConfig hamming: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildBinary(data); err != nil {
		t.Fatalf("BuildBinary: %v", err)
	}
	sc := DefaultSearchConfig(5, 64)
	res, err := idx.QueryBinary(data[3*rowBytes:4*rowBytes], sc)
	if err != nil || len(res) == 0 || res[0].ID != 3 || res[0].Distance != 0 {
		t.Fatalf("QueryBinary failed: res=%v err=%v", res, err)
	}
	batch, err := idx.QueryBinaryBatch(data[:2*rowBytes], 2, sc)
	if err != nil || len(batch) != 2 || batch[1][0].ID != 1 {
		t.Fatalf("QueryBinaryBatch failed: batch=%v err=%v", batch, err)
	}
}
