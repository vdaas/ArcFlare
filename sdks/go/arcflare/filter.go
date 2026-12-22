package arcflare

/*
#include "arcflare_c.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

// SetAttrInt attaches an int64 attribute under a string field name to vector id.
func (idx *Index) SetAttrInt(id uint32, field string, val int64) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	cfield := C.CString(field)
	defer C.free(unsafe.Pointer(cfield))
	if C.arcflare_set_attr_int((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(id), cfield, C.int64_t(val)) != 0 {
		return lastError()
	}
	return nil
}

// SetAttrFloat attaches a float64 attribute under a string field name to vector id.
func (idx *Index) SetAttrFloat(id uint32, field string, val float64) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	cfield := C.CString(field)
	defer C.free(unsafe.Pointer(cfield))
	if C.arcflare_set_attr_double((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(id), cfield, C.double(val)) != 0 {
		return lastError()
	}
	return nil
}

// SetAttrString attaches a string attribute under a string field name to vector id.
func (idx *Index) SetAttrString(id uint32, field string, val string) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	cfield := C.CString(field)
	defer C.free(unsafe.Pointer(cfield))
	cval := C.CString(val)
	defer C.free(unsafe.Pointer(cval))
	if C.arcflare_set_attr_str((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(id), cfield, cval) != 0 {
		return lastError()
	}
	return nil
}

// RemoveAttrs removes all attributes associated with vector id.
func (idx *Index) RemoveAttrs(id uint32) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	if C.arcflare_remove_attrs((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(id)) != 0 {
		return lastError()
	}
	return nil
}

type filterOp uint8

const (
	filterOpNone filterOp = iota
	filterOpEq
	filterOpNe
	filterOpLt
	filterOpLe
	filterOpGt
	filterOpGe
	filterOpBetween
	filterOpIn
	filterOpAnd
	filterOpOr
	filterOpNot
)

// Filter is an immutable declarative boolean AST over vector attributes (string, int64, float64).
type Filter struct {
	op    filterOp
	field string
	val1  any
	val2  any
	vals  []any
	left  *Filter
	right *Filter
}

// FilterEq matches field == val (string, int, int64, float32, or float64).
func FilterEq(field string, val any) Filter { return Filter{op: filterOpEq, field: field, val1: val} }

// FilterNe matches field != val (string, int, int64, float32, or float64).
func FilterNe(field string, val any) Filter { return Filter{op: filterOpNe, field: field, val1: val} }

// FilterLt matches field < val (int, int64, float32, or float64).
func FilterLt(field string, val any) Filter { return Filter{op: filterOpLt, field: field, val1: val} }

// FilterLe matches field <= val (int, int64, float32, or float64).
func FilterLe(field string, val any) Filter { return Filter{op: filterOpLe, field: field, val1: val} }

// FilterGt matches field > val (int, int64, float32, or float64).
func FilterGt(field string, val any) Filter { return Filter{op: filterOpGt, field: field, val1: val} }

// FilterGe matches field >= val (int, int64, float32, or float64).
func FilterGe(field string, val any) Filter { return Filter{op: filterOpGe, field: field, val1: val} }

// FilterBetween matches lo <= field <= hi (int/int64 or float32/float64).
func FilterBetween(field string, lo, hi any) Filter {
	return Filter{op: filterOpBetween, field: field, val1: lo, val2: hi}
}

// FilterIn matches field in vals (all elements must share string, integer, or float category).
func FilterIn(field string, vals ...any) Filter {
	cp := make([]any, len(vals))
	copy(cp, vals)
	return Filter{op: filterOpIn, field: field, vals: cp}
}

// And combines two filters with logical AND.
func (f Filter) And(other Filter) Filter {
	return Filter{op: filterOpAnd, left: &f, right: &other}
}

// Or combines two filters with logical OR.
func (f Filter) Or(other Filter) Filter {
	return Filter{op: filterOpOr, left: &f, right: &other}
}

// Not negates the filter.
func (f Filter) Not() Filter {
	return Filter{op: filterOpNot, left: &f}
}

func normalizeAttrVal(v any) (kind string, iVal int64, fVal float64, sVal string, err error) {
	switch x := v.(type) {
	case int:
		return "int", int64(x), 0, "", nil
	case int32:
		return "int", int64(x), 0, "", nil
	case int64:
		return "int", x, 0, "", nil
	case uint32:
		return "int", int64(x), 0, "", nil
	case float32:
		return "float", 0, float64(x), "", nil
	case float64:
		return "float", 0, x, "", nil
	case string:
		return "str", 0, 0, x, nil
	default:
		return "", 0, 0, "", fmt.Errorf("%w: unsupported filter value type %T", ErrInvalidArg, v)
	}
}

func (f Filter) toC() (*C.ArcFlare_Filter, error) {
	if f.op == filterOpNone {
		return nil, nil
	}
	if f.op == filterOpAnd || f.op == filterOpOr {
		if f.left == nil || f.right == nil {
			return nil, fmt.Errorf("%w: incomplete binary filter", ErrInvalidArg)
		}
		l, err := f.left.toC()
		if err != nil {
			return nil, err
		}
		defer C.arcflare_filter_free(l)
		r, err := f.right.toC()
		if err != nil {
			return nil, err
		}
		defer C.arcflare_filter_free(r)
		var out *C.ArcFlare_Filter
		if f.op == filterOpAnd {
			out = C.arcflare_filter_and(l, r)
		} else {
			out = C.arcflare_filter_or(l, r)
		}
		if out == nil {
			return nil, lastError()
		}
		return out, nil
	}
	if f.op == filterOpNot {
		if f.left == nil {
			return nil, fmt.Errorf("%w: incomplete not filter", ErrInvalidArg)
		}
		l, err := f.left.toC()
		if err != nil {
			return nil, err
		}
		defer C.arcflare_filter_free(l)
		out := C.arcflare_filter_not(l)
		if out == nil {
			return nil, lastError()
		}
		return out, nil
	}

	cfield := C.CString(f.field)
	defer C.free(unsafe.Pointer(cfield))

	switch f.op {
	case filterOpEq, filterOpNe, filterOpLt, filterOpLe, filterOpGt, filterOpGe:
		kind, iv, fv, sv, err := normalizeAttrVal(f.val1)
		if err != nil {
			return nil, err
		}
		var out *C.ArcFlare_Filter
		switch kind {
		case "int":
			switch f.op {
			case filterOpEq:
				out = C.arcflare_filter_eq_int(cfield, C.int64_t(iv))
			case filterOpNe:
				out = C.arcflare_filter_ne_int(cfield, C.int64_t(iv))
			case filterOpLt:
				out = C.arcflare_filter_lt_int(cfield, C.int64_t(iv))
			case filterOpLe:
				out = C.arcflare_filter_le_int(cfield, C.int64_t(iv))
			case filterOpGt:
				out = C.arcflare_filter_gt_int(cfield, C.int64_t(iv))
			case filterOpGe:
				out = C.arcflare_filter_ge_int(cfield, C.int64_t(iv))
			}
		case "float":
			switch f.op {
			case filterOpEq:
				out = C.arcflare_filter_eq_double(cfield, C.double(fv))
			case filterOpNe:
				out = C.arcflare_filter_ne_double(cfield, C.double(fv))
			case filterOpLt:
				out = C.arcflare_filter_lt_double(cfield, C.double(fv))
			case filterOpLe:
				out = C.arcflare_filter_le_double(cfield, C.double(fv))
			case filterOpGt:
				out = C.arcflare_filter_gt_double(cfield, C.double(fv))
			case filterOpGe:
				out = C.arcflare_filter_ge_double(cfield, C.double(fv))
			}
		case "str":
			csv := C.CString(sv)
			defer C.free(unsafe.Pointer(csv))
			switch f.op {
			case filterOpEq:
				out = C.arcflare_filter_eq_str(cfield, csv)
			case filterOpNe:
				out = C.arcflare_filter_ne_str(cfield, csv)
			default:
				return nil, fmt.Errorf("%w: range operator %d is not supported for string values", ErrInvalidArg, f.op)
			}
		}
		if out == nil {
			return nil, lastError()
		}
		return out, nil

	case filterOpBetween:
		k1, i1, d1, _, err := normalizeAttrVal(f.val1)
		if err != nil {
			return nil, err
		}
		k2, i2, d2, _, err := normalizeAttrVal(f.val2)
		if err != nil {
			return nil, err
		}
		var out *C.ArcFlare_Filter
		if k1 == "int" && k2 == "int" {
			out = C.arcflare_filter_between_int(cfield, C.int64_t(i1), C.int64_t(i2))
		} else if (k1 == "int" || k1 == "float") && (k2 == "int" || k2 == "float") {
			if k1 == "int" {
				d1 = float64(i1)
			}
			if k2 == "int" {
				d2 = float64(i2)
			}
			out = C.arcflare_filter_between_double(cfield, C.double(d1), C.double(d2))
		} else {
			return nil, fmt.Errorf("%w: between requires numeric bounds", ErrInvalidArg)
		}
		if out == nil {
			return nil, lastError()
		}
		return out, nil

	case filterOpIn:
		if len(f.vals) == 0 {
			out := C.arcflare_filter_in_int(cfield, nil, 0)
			if out == nil {
				return nil, lastError()
			}
			return out, nil
		}
		k0, _, _, _, err := normalizeAttrVal(f.vals[0])
		if err != nil {
			return nil, err
		}
		switch k0 {
		case "int":
			arr := make([]C.int64_t, len(f.vals))
			for idx, v := range f.vals {
				k, iv, _, _, err := normalizeAttrVal(v)
				if err != nil || k != "int" {
					return nil, fmt.Errorf("%w: mixed types in FilterIn", ErrInvalidArg)
				}
				arr[idx] = C.int64_t(iv)
			}
			out := C.arcflare_filter_in_int(cfield, &arr[0], C.size_t(len(arr)))
			if out == nil {
				return nil, lastError()
			}
			return out, nil
		case "float":
			arr := make([]C.double, len(f.vals))
			for idx, v := range f.vals {
				k, _, fv, _, err := normalizeAttrVal(v)
				if err != nil || k != "float" {
					return nil, fmt.Errorf("%w: mixed types in FilterIn", ErrInvalidArg)
				}
				arr[idx] = C.double(fv)
			}
			out := C.arcflare_filter_in_double(cfield, &arr[0], C.size_t(len(arr)))
			if out == nil {
				return nil, lastError()
			}
			return out, nil
		case "str":
			cstrs := make([]*C.char, len(f.vals))
			for idx, v := range f.vals {
				k, _, _, sv, err := normalizeAttrVal(v)
				if err != nil || k != "str" {
					for j := 0; j < idx; j++ {
						C.free(unsafe.Pointer(cstrs[j]))
					}
					return nil, fmt.Errorf("%w: mixed types in FilterIn", ErrInvalidArg)
				}
				cstrs[idx] = C.CString(sv)
			}
			defer func() {
				for _, p := range cstrs {
					C.free(unsafe.Pointer(p))
				}
			}()
			out := C.arcflare_filter_in_str(cfield, &cstrs[0], C.size_t(len(cstrs)))
			if out == nil {
				return nil, lastError()
			}
			return out, nil
		}
	}
	return nil, fmt.Errorf("%w: unknown filter operator", ErrInvalidArg)
}

// QueryWithFilter searches a single float32 vector filtered by an attribute Filter AST.
func (idx *Index) QueryWithFilter(q []float32, filter Filter, cfg SearchConfig) ([]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if len(q) < idx.dim {
		return nil, fmt.Errorf("%w: query length %d < dim %d", ErrInvalidArg, len(q), idx.dim)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cf, err := filter.toC()
	if err != nil {
		return nil, err
	}
	if cf != nil {
		defer C.arcflare_filter_free(cf)
	}
	cs := cfg.toC()
	out := make([]C.ArcFlare_SearchResult, cfg.K)
	got := int(C.arcflare_query_filter((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&q[0])), cf, &cs, &out[0]))
	if got < 0 {
		return nil, lastError()
	}
	res := make([]SearchResult, got)
	for i := 0; i < got; i++ {
		res[i] = SearchResult{ID: uint32(out[i].id), Distance: float32(out[i].distance)}
	}
	return res, nil
}

// QueryBatchWithFilter searches nq float32 queries in parallel filtered by an attribute Filter AST.
func (idx *Index) QueryBatchWithFilter(queries []float32, nq int, filter Filter, cfg SearchConfig) ([][]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if nq <= 0 {
		return nil, nil
	}
	if len(queries) < nq*idx.dim {
		return nil, fmt.Errorf("%w: queries length %d < %d", ErrInvalidArg, len(queries), nq*idx.dim)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cf, err := filter.toC()
	if err != nil {
		return nil, err
	}
	if cf != nil {
		defer C.arcflare_filter_free(cf)
	}
	cs := cfg.toC()
	ids := make([]C.uint32_t, nq*cfg.K)
	dists := make([]C.float, nq*cfg.K)
	if C.arcflare_query_batch_filter((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&queries[0])), C.size_t(nq), cf, &cs,
		&ids[0], &dists[0]) != 0 {
		return nil, lastError()
	}
	backing := make([]SearchResult, 0, nq*cfg.K)
	res := make([][]SearchResult, nq)
	for i := 0; i < nq; i++ {
		start := len(backing)
		base := i * cfg.K
		for j := 0; j < cfg.K; j++ {
			id := uint32(ids[base+j])
			if id == math.MaxUint32 {
				break
			}
			backing = append(backing, SearchResult{ID: id, Distance: float32(dists[base+j])})
		}
		res[i] = backing[start:len(backing):len(backing)]
	}
	return res, nil
}

// QueryBinaryWithFilter searches a packed binary query filtered by an attribute Filter AST.
func (idx *Index) QueryBinaryWithFilter(q []byte, filter Filter, cfg SearchConfig) ([]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if len(q) < idx.dim/8 {
		return nil, fmt.Errorf("%w: binary query length %d < %d", ErrInvalidArg, len(q), idx.dim/8)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cf, err := filter.toC()
	if err != nil {
		return nil, err
	}
	if cf != nil {
		defer C.arcflare_filter_free(cf)
	}
	cs := cfg.toC()
	out := make([]C.ArcFlare_SearchResult, cfg.K)
	got := int(C.arcflare_query_binary_filter((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&q[0])), cf, &cs, &out[0]))
	if got < 0 {
		return nil, lastError()
	}
	res := make([]SearchResult, got)
	for i := 0; i < got; i++ {
		res[i] = SearchResult{ID: uint32(out[i].id), Distance: float32(out[i].distance)}
	}
	return res, nil
}

// QueryBinaryBatchWithFilter searches nq packed binary queries in parallel filtered by an attribute Filter AST.
func (idx *Index) QueryBinaryBatchWithFilter(queries []byte, nq int, filter Filter, cfg SearchConfig) ([][]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if nq <= 0 {
		return nil, nil
	}
	rowBytes := idx.dim / 8
	if len(queries) < nq*rowBytes {
		return nil, fmt.Errorf("%w: binary queries length %d < %d", ErrInvalidArg, len(queries), nq*rowBytes)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cf, err := filter.toC()
	if err != nil {
		return nil, err
	}
	if cf != nil {
		defer C.arcflare_filter_free(cf)
	}
	cs := cfg.toC()
	ids := make([]C.int64_t, nq*cfg.K)
	dists := make([]C.uint32_t, nq*cfg.K)
	if C.arcflare_query_binary_batch_filter((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&queries[0])), C.size_t(nq), cf, &cs,
		&ids[0], &dists[0]) != 0 {
		return nil, lastError()
	}
	backing := make([]SearchResult, 0, nq*cfg.K)
	res := make([][]SearchResult, nq)
	for i := 0; i < nq; i++ {
		start := len(backing)
		base := i * cfg.K
		for j := 0; j < cfg.K; j++ {
			if ids[base+j] < 0 {
				break
			}
			backing = append(backing, SearchResult{ID: uint32(ids[base+j]), Distance: float32(dists[base+j])})
		}
		res[i] = backing[start:len(backing):len(backing)]
	}
	return res, nil
}
