package arcflare

import (
	"errors"
	"math/rand"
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

	idx, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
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

	// Dynamic batch insert
	extra := make([]float32, 16*d)
	for i := range extra {
		extra[i] = float32(rng.NormFloat64())
	}
	if err := idx.InsertBatch(extra, 2); err != nil {
		t.Fatalf("InsertBatch: %v", err)
	}
	if idx.Size() != n+16 {
		t.Fatalf("expected size %d after InsertBatch, got %d", n+16, idx.Size())
	}

	dir := t.TempDir()
	if err := idx.Save(dir); err != nil {
		t.Fatalf("Save: %v", err)
	}
	loaded, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer loaded.Close()

	res2, err := loaded.Query(data[:d], sc)
	if err != nil || len(res2) == 0 || res2[0].ID != 0 {
		t.Fatalf("loaded Query failed: res=%v err=%v", res2, err)
	}

	// Sentinel error checks
	if _, err := loaded.Query(data[:d-1], sc); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("expected ErrInvalidArg for short query, got %v", err)
	}
	if err := loaded.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := loaded.Query(data[:d], sc); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed after Close, got %v", err)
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

	idx, err := New(cfg)
	if err != nil {
		t.Fatalf("New hamming: %v", err)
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

	// Hamming filtered single & batch (BitsetFilter + Filter AST)
	words := make([]uint64, (n+63)/64)
	for i := 0; i < n; i += 2 {
		words[i>>6] |= 1 << uint(i&63)
		if err := idx.SetAttrString(uint32(i), "tag", "even"); err != nil {
			t.Fatalf("SetAttrString: %v", err)
		}
	}
	hf := NewBitsetFilter(words, n)
	hfhits, err := idx.QueryBinaryFiltered(data[:rowBytes], hf, sc)
	if err != nil || len(hfhits) != 5 {
		t.Fatalf("QueryBinaryFiltered: len=%d err=%v", len(hfhits), err)
	}
	for _, h := range hfhits {
		if h.ID%2 != 0 {
			t.Fatalf("QueryBinaryFiltered leaked odd id=%d", h.ID)
		}
	}
	hfbhits, err := idx.QueryBinaryBatchFiltered(data[:2*rowBytes], 2, hf, sc)
	if err != nil || len(hfbhits) != 2 {
		t.Fatalf("QueryBinaryBatchFiltered: len=%d err=%v", len(hfbhits), err)
	}
	for _, row := range hfbhits {
		for _, h := range row {
			if h.ID%2 != 0 {
				t.Fatalf("QueryBinaryBatchFiltered leaked odd id=%d", h.ID)
			}
		}
	}
	hast := FilterEq("tag", "even")
	if hh, err := idx.QueryBinaryWithFilter(data[:rowBytes], hast, sc); err != nil || len(hh) != 5 {
		t.Fatalf("QueryBinaryWithFilter: len=%d err=%v", len(hh), err)
	}
	if hbh, err := idx.QueryBinaryBatchWithFilter(data[:2*rowBytes], 2, hast, sc); err != nil || len(hbh) != 2 {
		t.Fatalf("QueryBinaryBatchWithFilter: len=%d err=%v", len(hbh), err)
	}
}

func TestUnifiedUint8OODAndFiltered(t *testing.T) {
	const n, d = 250, 32
	u8 := make([]uint8, n*d)
	for i := range u8 {
		u8[i] = uint8(i % 251)
	}
	learn := make([]float32, 20*d)
	for i := range learn {
		learn[i] = float32(u8[i])
	}
	nbrs := make([]int32, 20*4)
	for i := range nbrs {
		nbrs[i] = int32(i % n)
	}
	cfg := DefaultConfig(d, MetricL2)
	cfg.M = 16
	cfg.EfConstruction = 80
	cfg.Advanced.NThreads = 1
	cfg.Advanced.ReorderMode = ReorderBFS

	idx, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()
	if err := idx.BuildOODUint8(u8, learn, nbrs, 4); err != nil {
		t.Fatalf("BuildOODUint8: %v", err)
	}
	q := make([]float32, d)
	for i := range q {
		q[i] = float32(u8[i])
	}
	res, err := idx.Query(q, DefaultSearchConfig(5, 64))
	if err != nil || len(res) == 0 || res[0].ID != 0 {
		t.Fatalf("Query after BuildOODUint8 failed: res=%v err=%v", res, err)
	}

	// Filtered single & batch query (even IDs only)
	words := make([]uint64, (n+63)/64)
	for i := 0; i < n; i += 2 {
		words[i>>6] |= 1 << uint(i&63)
	}
	filter := NewBitsetFilter(words, n)
	fhits, err := idx.QueryFiltered(q, filter, DefaultSearchConfig(5, 64))
	if err != nil {
		t.Fatalf("QueryFiltered: %v", err)
	}
	if len(fhits) != 5 {
		t.Fatalf("QueryFiltered len=%d, want 5", len(fhits))
	}
	for _, h := range fhits {
		if h.ID%2 != 0 {
			t.Fatalf("QueryFiltered leaked odd id=%d", h.ID)
		}
	}

	queries := make([]float32, 2*d)
	copy(queries[:d], q)
	copy(queries[d:], q)
	bhits, err := idx.QueryBatchFiltered(queries, 2, filter, DefaultSearchConfig(5, 64))
	if err != nil {
		t.Fatalf("QueryBatchFiltered: %v", err)
	}
	if len(bhits) != 2 {
		t.Fatalf("QueryBatchFiltered len=%d, want 2", len(bhits))
	}
	for qi, row := range bhits {
		for _, h := range row {
			if h.ID%2 != 0 {
				t.Fatalf("QueryBatchFiltered[%d] leaked odd id=%d", qi, h.ID)
			}
		}
	}

	// String & numeric attribute Filter AST
	for i := uint32(0); i < n; i++ {
		env := "dev"
		if i%2 == 0 {
			env = "prod"
		}
		if err := idx.SetAttrString(i, "env", env); err != nil {
			t.Fatalf("SetAttrString: %v", err)
		}
		if err := idx.SetAttrInt(i, "tenant", int64(i%5)); err != nil {
			t.Fatalf("SetAttrInt: %v", err)
		}
		if err := idx.SetAttrFloat(i, "score", float64(i)); err != nil {
			t.Fatalf("SetAttrFloat: %v", err)
		}
	}
	expr := FilterIn("env", "prod").
		And(FilterBetween("score", 20.0, 200.0)).
		And(FilterEq("tenant", 4).Not())
	astHits, err := idx.QueryWithFilter(q, expr, DefaultSearchConfig(5, 64))
	if err != nil {
		t.Fatalf("QueryWithFilter: %v", err)
	}
	if len(astHits) != 5 {
		t.Fatalf("QueryWithFilter len=%d, want 5", len(astHits))
	}
	for _, h := range astHits {
		if h.ID%2 != 0 || h.ID < 20 || h.ID > 200 || h.ID%5 == 4 {
			t.Fatalf("QueryWithFilter leaked id=%d", h.ID)
		}
	}
	astBatch, err := idx.QueryBatchWithFilter(queries, 2, expr, DefaultSearchConfig(5, 64))
	if err != nil || len(astBatch) != 2 {
		t.Fatalf("QueryBatchWithFilter: len=%d err=%v", len(astBatch), err)
	}
	for qi, row := range astBatch {
		for _, h := range row {
			if h.ID%2 != 0 || h.ID < 20 || h.ID > 200 || h.ID%5 == 4 {
				t.Fatalf("QueryBatchWithFilter[%d] leaked id=%d", qi, h.ID)
			}
		}
	}

	upd := make([]float32, d)
	for i := range upd {
		upd[i] = 123.0
	}
	if err := idx.Update(20, upd); err != nil {
		t.Fatalf("Update: %v", err)
	}
	if err := idx.Update(999999, upd); err == nil {
		t.Fatalf("Update on invalid ID should fail")
	}
	tmpDir := t.TempDir()
	if err := idx.FlushTo(tmpDir); err != nil {
		t.Fatalf("FlushTo: %v", err)
	}
	uhits, err := idx.Query(upd, DefaultSearchConfig(5, 64))
	if err != nil || len(uhits) == 0 || uhits[0].ID != 20 {
		t.Fatalf("Query after Update failed: hits=%v err=%v", uhits, err)
	}
}
