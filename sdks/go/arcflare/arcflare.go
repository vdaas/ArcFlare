package arcflare

/*
#cgo CFLAGS:  -I${SRCDIR}/../../c/include
#cgo LDFLAGS: -L${SRCDIR}/lib -larcflare_c -lstdc++ -lm -lomp
// NOTE: -lomp requires LLVM libomp (Arch Linux, Clang builds).
// For GCC builds use -lgomp. Override via CGO_LDFLAGS environment variable.
#include "arcflare_c.h"
#include <stdlib.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

var (
	// ErrClosed is returned when an operation is called after Close.
	ErrClosed = errors.New("arcflare: index is closed")
	// ErrInvalidArg is returned when caller-supplied dimensions or lengths are invalid.
	ErrInvalidArg = errors.New("arcflare: invalid argument")
)

// SearchResult holds a single nearest-neighbor search hit.
type SearchResult struct {
	ID       uint32
	Distance float32
}

// Index is a handle to a unified ArcFlare ANN index.
type Index struct {
	ptr    unsafe.Pointer
	dim    int
	metric Metric
	once   sync.Once
}

func lastError() error {
	return fmt.Errorf("arcflare: %s", C.GoString(C.arcflare_last_error()))
}

// Insert dynamically inserts a single float32 vector into a dense index.
func (idx *Index) Insert(vec []float32) (uint32, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return 0, ErrClosed
	}
	if len(vec) == 0 {
		return 0, fmt.Errorf("%w: empty vector", ErrInvalidArg)
	}
	if len(vec) != idx.dim {
		return 0, fmt.Errorf("%w: vector length %d != dim %d", ErrInvalidArg, len(vec), idx.dim)
	}
	var id C.uint32_t
	rc := C.arcflare_insert(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&vec[0])),
		&id,
	)
	if rc != 0 {
		return 0, lastError()
	}
	return uint32(id), nil
}

// InsertBatch dynamically inserts row-major float32 vectors [n * dim] in parallel.
func (idx *Index) InsertBatch(data []float32, nThreads int) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	if len(data) == 0 {
		return nil
	}
	if len(data)%idx.dim != 0 {
		return fmt.Errorf("%w: data length %d is not a multiple of dim %d", ErrInvalidArg, len(data), idx.dim)
	}
	n := len(data) / idx.dim
	rc := C.arcflare_insert_batch(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&data[0])),
		C.size_t(n),
		C.int(nThreads),
	)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// Update replaces the vector stored at an existing live external ID (preserving ID and attributes).
func (idx *Index) Update(id uint32, vec []float32) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	if len(vec) != idx.dim {
		return fmt.Errorf("%w: vector length %d != dim %d", ErrInvalidArg, len(vec), idx.dim)
	}
	if C.arcflare_update((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(id), (*C.float)(unsafe.Pointer(&vec[0]))) != 0 {
		return lastError()
	}
	return nil
}

// Flush consolidates pending in-memory mutations and persists to the bound directory if set.
func (idx *Index) Flush() error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	if C.arcflare_flush((*C.ArcFlare_Index)(idx.ptr)) != 0 {
		return lastError()
	}
	return nil
}

// FlushTo consolidates pending in-memory mutations and atomically persists to dir.
func (idx *Index) FlushTo(dir string) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	cdir := C.CString(dir)
	defer C.free(unsafe.Pointer(cdir))
	if C.arcflare_flush_to((*C.ArcFlare_Index)(idx.ptr), cdir) != 0 {
		return lastError()
	}
	return nil
}

// Remove marks the vector with the given ID as deleted.
func (idx *Index) Remove(id uint32) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_remove((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(id))
	if rc != 0 {
		return lastError()
	}
	return nil
}

// Size returns the number of live vectors in the index.
func (idx *Index) Size() int {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return 0
	}
	return int(C.arcflare_size((*C.ArcFlare_Index)(idx.ptr)))
}

// Dim returns the configured index dimension (or bit count for Hamming).
func (idx *Index) Dim() int {
	return idx.dim
}

// Close releases the underlying native index. Safe to call multiple times.
func (idx *Index) Close() error {
	idx.once.Do(func() {
		C.arcflare_free((*C.ArcFlare_Index)(idx.ptr))
		idx.ptr = nil
	})
	return nil
}
