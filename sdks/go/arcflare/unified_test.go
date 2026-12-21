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

	dir := "/tmp/af_go_unified_dense"
	_ = os.RemoveAll(dir)
	defer os.RemoveAll(dir)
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

	idsOut := make([]uint32, sc.K)
	distsOut := make([]float32, sc.K)
	allocs := testing.AllocsPerRun(20, func() {
		if err := loaded.QueryInto(data[:d], sc, idsOut, distsOut); err != nil {
			t.Fatalf("QueryInto: %v", err)
		}
	})
	if allocs > 1 || idsOut[0] != 0 {
		t.Fatalf("QueryInto allocs=%v id0=%d", allocs, idsOut[0])
	}

	bIDs := make([]uint32, 3*sc.K)
	bDists := make([]float32, 3*sc.K)
	bAllocs := testing.AllocsPerRun(20, func() {
		if err := loaded.QueryBatchInto(data[:3*d], 3, sc, bIDs, bDists); err != nil {
			t.Fatalf("QueryBatchInto: %v", err)
		}
	})
	if bAllocs > 1 || bIDs[0] != 0 || bIDs[sc.K] != 1 {
		t.Fatalf("QueryBatchInto allocs=%v bIDs=%v", bAllocs, bIDs[:2*sc.K])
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
	hIDs := make([]int64, sc.K)
	hDists := make([]uint32, sc.K)
	if err := idx.QueryBinaryInto(data[3*rowBytes:4*rowBytes], sc, hIDs, hDists); err != nil || hIDs[0] != 3 {
		t.Fatalf("QueryBinaryInto failed: ids=%v err=%v", hIDs, err)
	}
	hbIDs := make([]int64, 2*sc.K)
	if err := idx.QueryBinaryBatchInto(data[:2*rowBytes], 2, sc, hbIDs, nil); err != nil || hbIDs[0] != 0 || hbIDs[sc.K] != 1 {
		t.Fatalf("QueryBinaryBatchInto failed: ids=%v err=%v", hbIDs, err)
	}
}

func TestUnifiedUint8OODAndReorderBFS(t *testing.T) {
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
}
