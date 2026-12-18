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

// ErrClosed is returned when an operation is called after Close.
var ErrClosed = errors.New("arcflare: index is closed")

// SearchResult holds a single nearest-neighbor search hit.
type SearchResult struct {
	ID       uint32
	Distance float32
}

// Index is a handle to a unified ArcFlare ANN index.
type Index struct {
	ptr  unsafe.Pointer
	dim  int
	once sync.Once
}

func lastError() error {
	return fmt.Errorf("arcflare: %s", C.GoString(C.arcflare_last_error()))
}

// Insert dynamically inserts a single float32 vector into a dense index.
func (idx *Index) Insert(vec []float32) (uint32, error) {
	if idx.ptr == nil {
		return 0, ErrClosed
	}
	if len(vec) == 0 {
		return 0, fmt.Errorf("arcflare: empty vector")
	}
	if len(vec) != idx.dim {
		return 0, fmt.Errorf("arcflare: vector length %d != dim %d", len(vec), idx.dim)
	}
	var id C.uint32_t
	rc := C.arcflare_insert(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&vec[0])),
		&id,
	)
	runtime.KeepAlive(idx)
	if rc != 0 {
		return 0, lastError()
	}
	return uint32(id), nil
}

// Remove marks the vector with the given ID as deleted.
func (idx *Index) Remove(id uint32) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_remove((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(id))
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// Size returns the number of live vectors in the index.
func (idx *Index) Size() int {
	if idx.ptr == nil {
		return 0
	}
	sz := int(C.arcflare_size((*C.ArcFlare_Index)(idx.ptr)))
	runtime.KeepAlive(idx)
	return sz
}

// Dim returns the configured index dimension (or bit count for Hamming).
func (idx *Index) Dim() int {
	return idx.dim
}

// Close releases the underlying native index. Safe to call multiple times.
func (idx *Index) Close() {
	idx.once.Do(func() {
		C.arcflare_free((*C.ArcFlare_Index)(idx.ptr))
		idx.ptr = nil
	})
}
