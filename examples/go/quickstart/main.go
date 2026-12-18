package main

import (
	"fmt"
	"log"
	"math/rand"

	"github.com/vdaas/arcflare-go"
)

func main() {
	const n, dim = 500, 64
	rng := rand.New(rand.NewSource(42))
	data := make([]float32, n*dim)
	for i := range data {
		data[i] = float32(rng.NormFloat64())
	}

	cfg := arcflare.DefaultConfig(dim, arcflare.MetricCosine)
	idx, err := arcflare.NewWithConfig(cfg)
	if err != nil {
		log.Fatal(err)
	}
	defer idx.Close()

	if err := idx.Build(data); err != nil {
		log.Fatal(err)
	}
	hits, err := idx.Query(data[:dim], arcflare.DefaultSearchConfig(10, 64))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("go quickstart top-1 id=%d dist=%.4f\n", hits[0].ID, hits[0].Distance)

	// Unified Hamming example
	const bits = 256
	const rowBytes = bits / 8
	binData := make([]byte, n*rowBytes)
	rng.Read(binData)
	bIdx, err := arcflare.NewWithConfig(arcflare.DefaultConfig(bits, arcflare.MetricHamming))
	if err != nil {
		log.Fatal(err)
	}
	defer bIdx.Close()
	if err := bIdx.BuildBinary(binData); err != nil {
		log.Fatal(err)
	}
	bhits, err := bIdx.QueryBinary(binData[2*rowBytes:3*rowBytes], arcflare.DefaultSearchConfig(5, 64))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("go hamming top-1 id=%d dist=%.0f\n", bhits[0].ID, bhits[0].Distance)
}
