package main

import (
	"fmt"
	"log"
	"math/rand"

	"github.com/vdaas/arcflare-go"
)

func run() error {
	const n, dim = 500, 64
	rng := rand.New(rand.NewSource(42))
	data := make([]float32, n*dim)
	for i := range data {
		data[i] = float32(rng.NormFloat64())
	}

	idx, err := arcflare.New(arcflare.DefaultConfig(dim, arcflare.MetricL2))
	if err != nil {
		return err
	}
	defer idx.Close()

	if err := idx.Build(data); err != nil {
		return err
	}

	// 1. String & numeric attribute Filter AST
	for i := uint32(0); i < n; i++ {
		env := "dev"
		if i%2 == 0 {
			env = "prod"
		}
		if err := idx.SetAttrString(i, "env", env); err != nil {
			return err
		}
		if err := idx.SetAttrFloat(i, "score", float64(i)); err != nil {
			return err
		}
	}
	expr := arcflare.FilterEq("env", "prod").And(arcflare.FilterBetween("score", 100.0, 400.0))
	astHits, err := idx.QueryWithFilter(data[:dim], expr, arcflare.DefaultSearchConfig(5, 64))
	if err != nil {
		return err
	}
	fmt.Printf("go filtered_search (AST) top-1 id=%d dist=%.4f\n", astHits[0].ID, astHits[0].Distance)

	// 2. External bitset filter
	bitset := make([]uint64, (n+63)/64)
	for i := 0; i < n; i += 2 {
		bitset[i>>6] |= 1 << uint(i&63)
	}
	filter := arcflare.NewBitsetFilter(bitset, n)

	hits, err := idx.QueryFiltered(data[:dim], filter, arcflare.DefaultSearchConfig(5, 64))
	if err != nil {
		return err
	}
	fmt.Printf("go filtered_search (bitset) top-1 id=%d dist=%.4f\n", hits[0].ID, hits[0].Distance)

	batchHits, err := idx.QueryBatchFiltered(data[:2*dim], 2, filter, arcflare.DefaultSearchConfig(5, 64))
	if err != nil {
		return err
	}
	fmt.Printf("go batch_filtered queries=%d q0_top1=%d\n", len(batchHits), batchHits[0][0].ID)
	return nil
}

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}
