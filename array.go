package coreml

import (
	"encoding/binary"
	"fmt"
	"math"
)

// DType is the element type of a multi-array.
//
// Only the two floating-point types the Neural Engine computes in are
// supported. Core ML's other array types (double, int32, int8) are reported as
// DTypeOther so that a caller is told, rather than left guessing, that this
// package cannot feed or read them.
type DType int

const (
	// DTypeOther is every array type this package does not handle.
	DTypeOther DType = iota
	// Float16 is IEEE binary16, two bytes per element.
	Float16
	// Float32 is IEEE binary32, four bytes per element.
	Float32
)

// String names a type.
func (d DType) String() string {
	switch d {
	case Float16:
		return "float16"
	case Float32:
		return "float32"
	}
	return "an array type this package does not handle"
}

// size is the width of one element in bytes, or 0 for a type that is not
// handled.
func (d DType) size() int {
	switch d {
	case Float16:
		return 2
	case Float32:
		return 4
	}
	return 0
}

// Array is a multi-array output, expanded to float32 whatever the model stored
// it as. Values is row-major over Shape: the strides Core ML chose are undone
// on the way out, so the caller never sees them.
type Array struct {
	DType  DType
	Shape  []int
	Values []float32
}

const (
	// maxRank bounds the dimensions of an array. Core ML's own limit is far
	// below it; the bound is what keeps the index arithmetic below small.
	maxRank = 16
	// maxBytes bounds one array. A shape is untrusted input -- it is read back
	// from a model -- and a product of dimensions is the classic way to ask for
	// an allocation nobody meant.
	//
	// It is 1<<31 - 1, so it is an int on every platform, including the 32-bit
	// ones; every product below is nevertheless taken in int64, because an int
	// of 32 bits cannot hold (dimension-1)*stride.
	maxBytes = 1<<31 - 1
	// hostBytes is the size of one element once decoded: a float32, whatever
	// the array's own type, so a half array is bounded by what it grows into.
	hostBytes = 4
)

// layout checks a shape and a set of strides (in elements) against a buffer of
// bufLen bytes, and returns the number of elements. It is the single place
// where "does every index land inside the buffer" is decided, so the encoder
// and the decoder cannot disagree about it.
func layout(dt DType, shape, strides []int, bufLen int) (int, error) {
	sz := dt.size()
	if sz == 0 {
		return 0, fmt.Errorf("coreml: %v", dt)
	}
	if len(shape) == 0 || len(shape) > maxRank {
		return 0, fmt.Errorf("coreml: an array of rank %d (1 to %d is supported)", len(shape), maxRank)
	}
	if len(strides) != len(shape) {
		return 0, fmt.Errorf("coreml: %d strides for a rank-%d array", len(strides), len(shape))
	}
	// Everything below is int64: on a 32-bit platform an int cannot hold a
	// product of two dimensions, let alone (dimension-1)*stride.
	n := int64(1)
	for _, d := range shape {
		if d < 1 {
			return 0, fmt.Errorf("coreml: an array dimension of %d", d)
		}
		// n*d*max(sz, hostBytes) > maxBytes, without overflowing
		if n > maxBytes/int64(max(sz, hostBytes))/int64(d) {
			return 0, fmt.Errorf("coreml: an array of more than %d bytes", int64(maxBytes))
		}
		n *= int64(d)
	}
	// The largest element offset is sum((dim-1)*stride). Every term is below
	// 2^31 * 2^31, and the running sum is checked after each one, so nothing
	// here can overflow an int64.
	last := int64(0)
	for i, s := range strides {
		if s < 0 || int64(s) > maxBytes {
			return 0, fmt.Errorf("coreml: a stride of %d", s)
		}
		last += int64(shape[i]-1) * int64(s)
		if last > int64(bufLen)/int64(sz) {
			return 0, fmt.Errorf("coreml: strides reach past a %d-byte buffer", bufLen)
		}
	}
	if (last+1)*int64(sz) > int64(bufLen) {
		return 0, fmt.Errorf("coreml: %d bytes for an array that reaches element %d of %d bytes each", bufLen, last, sz)
	}
	return int(n), nil
}

// walk calls f with each element's offset, in row-major order of the logical
// index. layout has already proved every offset is inside the buffer.
func walk(shape, strides []int, f func(i, off int)) {
	idx := make([]int, len(shape))
	off := 0
	for i := 0; ; i++ {
		f(i, off)
		d := len(shape) - 1
		for ; d >= 0; d-- {
			idx[d]++
			off += strides[d]
			if idx[d] < shape[d] {
				break
			}
			off -= idx[d] * strides[d]
			idx[d] = 0
		}
		if d < 0 {
			return
		}
	}
}

// decodeArray reads an array out of the memory Core ML owns. strides are in
// elements, as MLMultiArray.strides reports them.
func decodeArray(src []byte, dt DType, shape, strides []int) ([]float32, error) {
	n, err := layout(dt, shape, strides, len(src))
	if err != nil {
		return nil, err
	}
	out := make([]float32, n)
	sz := dt.size()
	walk(shape, strides, func(i, off int) {
		b := src[off*sz:]
		if dt == Float16 {
			out[i] = half(binary.LittleEndian.Uint16(b))
		} else {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b))
		}
	})
	return out, nil
}

// encodeArray writes vals, row-major over shape, into memory Core ML owns,
// at the strides it reports. Elements the strides do not reach are left alone.
func encodeArray(dst []byte, dt DType, shape, strides []int, vals []float32) error {
	n, err := layout(dt, shape, strides, len(dst))
	if err != nil {
		return err
	}
	if len(vals) != n {
		return fmt.Errorf("coreml: %d values for a shape holding %d", len(vals), n)
	}
	sz := dt.size()
	walk(shape, strides, func(i, off int) {
		b := dst[off*sz:]
		if dt == Float16 {
			binary.LittleEndian.PutUint16(b, halfBits(vals[i]))
		} else {
			binary.LittleEndian.PutUint32(b, math.Float32bits(vals[i]))
		}
	})
	return nil
}

// contiguous is the strides of a first-major array: the last dimension moves
// fastest. It is Core ML's default layout, and the one a caller's slice has.
func contiguous(shape []int) []int {
	s := make([]int, len(shape))
	acc := 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = acc
		acc *= shape[i]
	}
	return s
}

// halfBits rounds a float32 to the nearest IEEE binary16, ties to even, which
// is what the hardware does. Anything past the range of a half becomes an
// infinity, and a number that is not a number stays one.
//
// For an integer of magnitude up to 2048 the result is exact, which is what a
// matrix-product probe feeds it.
func halfBits(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23) & 0xff
	mant := b & 0x7fffff
	if exp == 0xff {
		if mant != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	e := exp - 127 + 15 // the biased exponent of the half
	if e >= 0x1f {
		return sign | 0x7c00
	}
	if e <= 0 { // a subnormal half, or zero
		if e < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - e)
		h := mant >> shift
		rem := mant & (1<<shift - 1)
		mid := uint32(1) << (shift - 1)
		if rem > mid || (rem == mid && h&1 == 1) {
			h++
		}
		return sign | uint16(h)
	}
	h := uint32(e)<<10 | mant>>13
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && h&1 == 1) {
		h++ // a carry out of the mantissa is the next exponent, and the top one is infinity
	}
	return sign | uint16(h)
}

// array builds the Value for an array input. The shape is copied; vals is kept
// by reference, so the caller must not change it between this call and
// Predict. Nothing is validated here: check does it, in arrayFeature, before
// the binding touches Core ML.
func array(dt DType, shape []int, vals []float32) Value {
	return Value{arr: &arrayIn{dt: dt, shape: append([]int(nil), shape...), vals: vals}}
}

type arrayIn struct {
	dt    DType
	shape []int
	vals  []float32
}

// Float32Array is a multi-array to feed a model, row-major over shape.
func Float32Array(shape []int, vals []float32) Value { return array(Float32, shape, vals) }

// Float16Array is a multi-array of half floats to feed a model, row-major over
// shape. Each value is rounded to the nearest half, ties to even; an integer
// of magnitude up to 2048 survives exactly, and anything of 65520 or more
// becomes an infinity (what lies between 65504 and 65520 rounds to 65504).
func Float16Array(shape []int, vals []float32) Value { return array(Float16, shape, vals) }

// check reports whether the array input is well formed.
func (a *arrayIn) check() error {
	n, err := layout(a.dt, a.shape, contiguous(a.shape), maxBytes)
	if err != nil {
		return err
	}
	if len(a.vals) != n {
		return fmt.Errorf("coreml: %d values for a shape holding %d", len(a.vals), n)
	}
	return nil
}
