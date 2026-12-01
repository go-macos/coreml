package coreml

import (
	"fmt"
	"unsafe"

	"github.com/go-macos/objc"
)

// MLMultiArrayDataType, from MLMultiArray.h: 0x10000|bits for floats.
const (
	mlFloat16 = 0x10000 | 16
	mlFloat32 = 0x10000 | 32
)

func dtypeOf(t int) DType {
	switch t {
	case mlFloat16:
		return Float16
	case mlFloat32:
		return Float32
	}
	return DTypeOther
}

func (d DType) ml() int {
	if d == Float16 {
		return mlFloat16
	}
	return mlFloat32
}

// Seams: a real Core ML never fails these, so a test replaces them to prove the
// error each one guards is carried out to the caller.
var (
	encodeInto = encodeArray
	decodeFrom = decodeArray
	arrayDType = dtypeOf
)

// ints reads an NSArray of NSNumber (a nil array has a count of 0).
func ints(a objc.ID) []int {
	n := int(a.Send(objc.Sel("count")))
	out := make([]int, n)
	for i := range out {
		out[i] = objc.Send[int](a.Send(objc.Sel("objectAtIndex:"), uintptr(i)), objc.Sel("longLongValue"))
	}
	return out
}

func nsInts(v []int) objc.ID {
	a := objc.ClassID("NSMutableArray").Send(objc.Sel("array"))
	for _, x := range v {
		a.Send(objc.Sel("addObject:"),
			objc.ClassID("NSNumber").Send(objc.Sel("numberWithLongLong:"), uintptr(x)))
	}
	return a
}

// arrayFeature turns an array input into an MLFeatureValue.
//
// The array is allocated by Core ML and filled through
// getMutableBytesWithHandler:, using the strides the handler reports -- the
// header says the method may switch to a backing buffer with different strides,
// so the layout is read there and never assumed.
func arrayFeature(a *arrayIn) (objc.ID, error) {
	if err := a.check(); err != nil {
		return 0, err
	}
	var e objc.ID
	// A refused array is nil, and every message to nil answers nil: Predict
	// then reports an input that could not be made.
	arr := objc.ClassID("MLMultiArray").Send(objc.Sel("alloc")).
		Send(objc.Sel("initWithShape:dataType:error:"), nsInts(a.shape), uintptr(a.dt.ml()), unsafe.Pointer(&e))
	defer arr.Send(objc.Sel("release"))
	var ferr error
	blk := objc.NewBlock(func(b objc.Block, p unsafe.Pointer, size int, strides objc.ID) {
		ferr = encodeInto(unsafe.Slice((*byte)(p), size), a.dt, a.shape, ints(strides), a.vals)
	})
	arr.Send(objc.Sel("getMutableBytesWithHandler:"), blk)
	blk.Release()
	if ferr != nil {
		return 0, ferr
	}
	return objc.ClassID("MLFeatureValue").Send(objc.Sel("featureValueWithMultiArray:"), arr), nil
}

// Array reads one named output as a multi-array of float32.
func (r *Result) Array(name string) (Array, error) {
	if r == nil || r.id == 0 {
		return Array{}, fmt.Errorf("coreml: reading from a closed result")
	}
	v := objc.ID(r.id).Send(objc.Sel("featureValueForName:"), objc.NSString(name))
	if v == 0 {
		return Array{}, fmt.Errorf("coreml: this model returned nothing called %q", name)
	}
	// Not an array at all: no array, whose data type reads as 0, which is not
	// one this package handles either.
	arr := v.Send(objc.Sel("multiArrayValue"))
	dt := arrayDType(objc.Send[int](arr, objc.Sel("dataType")))
	if dt == DTypeOther {
		return Array{}, fmt.Errorf("coreml: %q is not a float16 or float32 multi-array", name)
	}
	shape := ints(arr.Send(objc.Sel("shape")))
	strides := ints(arr.Send(objc.Sel("strides")))
	var out []float32
	var ferr error
	blk := objc.NewBlock(func(b objc.Block, p unsafe.Pointer, size int) {
		out, ferr = decodeFrom(unsafe.Slice((*byte)(p), size), dt, shape, strides)
	})
	arr.Send(objc.Sel("getBytesWithHandler:"), blk)
	blk.Release()
	if ferr != nil {
		return Array{}, ferr
	}
	return Array{DType: dt, Shape: shape, Values: out}, nil
}
