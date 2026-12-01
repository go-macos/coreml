package coreml

import (
	"encoding/binary"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func TestADTypeNamesItselfAndItsWidth(t *testing.T) {
	for _, c := range []struct {
		d    DType
		name string
		size int
	}{{Float16, "float16", 2}, {Float32, "float32", 4}, {DTypeOther, "an array type this package does not handle", 0}} {
		if c.d.String() != c.name || c.d.size() != c.size {
			t.Errorf("%d: %q width %d", c.d, c.d.String(), c.d.size())
		}
	}
}

func TestHalfBitsInvertsHalfForEveryBinary16(t *testing.T) {
	for h := 0; h < 1<<16; h++ {
		f := half(uint16(h))
		got := halfBits(f)
		if math.IsNaN(float64(f)) {
			if got&0x7c00 != 0x7c00 || got&0x3ff == 0 || got&0x8000 != uint16(h)&0x8000 {
				t.Fatalf("NaN %#04x became %#04x", h, got)
			}
			continue
		}
		if got != uint16(h) {
			t.Fatalf("%#04x -> %v -> %#04x", h, f, got)
		}
	}
}

// Halfway between two adjacent halves the answer is the one with an even
// mantissa: the midpoint is exact in float32, so there is no doubt about it.
func TestHalfBitsRoundsTiesToEven(t *testing.T) {
	for h := 0; h < 0x7bff; h++ { // every finite non-negative half and its successor
		mid := (half(uint16(h)) + half(uint16(h)+1)) / 2
		want := uint16(h)
		if h&1 == 1 {
			want = uint16(h) + 1
		}
		if got := halfBits(mid); got != want {
			t.Fatalf("midpoint of %#04x and %#04x (%v) -> %#04x, want %#04x", h, h+1, mid, got, want)
		}
		if got := halfBits(-mid); got != want|0x8000 {
			t.Fatalf("negative midpoint of %#04x: %#04x", h, got)
		}
	}
}

func TestHalfBitsEdges(t *testing.T) {
	inf := float32(math.Inf(1))
	for _, c := range []struct {
		in   float32
		want uint16
	}{
		{0, 0}, {float32(math.Copysign(0, -1)), 0x8000},
		{1, 0x3c00}, {-2, 0xc000}, {2048, 0x6800}, {2049, 0x6800}, {2051, 0x6802},
		{65504, 0x7bff}, {65519, 0x7bff}, {65520, 0x7c00}, {1e9, 0x7c00}, {-1e9, 0xfc00},
		{inf, 0x7c00}, {-inf, 0xfc00},
		{float32(math.Ldexp(1, -24)), 1},          // smallest subnormal
		{float32(math.Ldexp(1, -25)), 0},          // a tie between 0 and it: even is 0
		{float32(math.Ldexp(1.5, -25)), 1},        // past the tie
		{float32(math.Ldexp(1, -26)), 0},          // below half the smallest
		{float32(math.Ldexp(1, -40)), 0},          // far below
		{float32(math.Ldexp(1023, -24)), 0x3ff},   // largest subnormal
		{float32(math.Ldexp(1023.5, -24)), 0x400}, // tie that carries into the smallest normal
		{-float32(math.Ldexp(1, -30)), 0x8000},
	} {
		if got := halfBits(c.in); got != c.want {
			t.Errorf("halfBits(%v) = %#04x, want %#04x", c.in, got, c.want)
		}
	}
	if got := halfBits(float32(math.NaN())); got != 0x7e00 {
		t.Errorf("NaN -> %#04x", got)
	}
	if got := halfBits(-float32(math.NaN())); got&0x7e00 != 0x7e00 || got&0x8000 == 0 {
		t.Errorf("-NaN -> %#04x", got)
	}
}

func TestEveryIntegerUpTo2048SurvivesAHalf(t *testing.T) {
	for i := -2048; i <= 2048; i++ {
		if got := half(halfBits(float32(i))); got != float32(i) {
			t.Fatalf("%d came back %v", i, got)
		}
	}
}

func TestContiguousIsFirstMajor(t *testing.T) {
	if got := contiguous([]int{2, 3, 4}); !slices.Equal(got, []int{12, 4, 1}) {
		t.Fatalf("%v", got)
	}
}

func TestEncodeThenDecodeRoundTripsAtAnyStrides(t *testing.T) {
	vals := []float32{1, -2, 3, 4, 5, -6}
	for _, dt := range []DType{Float16, Float32} {
		for _, c := range []struct {
			shape, strides []int
			buf            int // elements
		}{
			{[]int{2, 3}, []int{3, 1}, 6},         // dense
			{[]int{2, 3}, []int{4, 1}, 8},         // rows padded, as Core ML does for alignment
			{[]int{2, 3}, []int{1, 2}, 6},         // column-major
			{[]int{6}, []int{1}, 6},               // rank 1
			{[]int{1, 2, 3}, []int{16, 8, 2}, 24}, // rank 3, sparse
		} {
			buf := make([]byte, c.buf*dt.size())
			if err := encodeArray(buf, dt, c.shape, c.strides, vals); err != nil {
				t.Fatal(err)
			}
			got, err := decodeArray(buf, dt, c.shape, c.strides)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, vals) {
				t.Errorf("%v %v/%v: %v", dt, c.shape, c.strides, got)
			}
		}
	}
}

// Padding between rows must be neither read nor written.
func TestPaddingIsNeitherReadNorWritten(t *testing.T) {
	buf := make([]byte, 8*4)
	for i := range buf {
		buf[i] = 0xaa
	}
	if err := encodeArray(buf, Float32, []int{2, 3}, []int{4, 1}, []float32{1, 2, 3, 4, 5, 6}); err != nil {
		t.Fatal(err)
	}
	for _, pad := range []int{3, 7} {
		if binary.LittleEndian.Uint32(buf[pad*4:]) != 0xaaaaaaaa {
			t.Errorf("padding element %d was written", pad)
		}
	}
}

func TestTheLayoutRefusesWhatWouldReadOutsideTheBuffer(t *testing.T) {
	ok := []int{1}
	for name, c := range map[string]struct {
		dt             DType
		shape, strides []int
		buf            int
		want           string
	}{
		"other type":      {DTypeOther, []int{1}, ok, 8, "does not handle"},
		"rank zero":       {Float32, nil, nil, 8, "rank 0"},
		"rank too big":    {Float32, make([]int, maxRank+1), make([]int, maxRank+1), 8, "rank 17"},
		"stride count":    {Float32, []int{2, 2}, ok, 16, "1 strides"},
		"zero dimension":  {Float32, []int{0}, ok, 8, "dimension of 0"},
		"negative dim":    {Float32, []int{-3}, ok, 8, "dimension of -3"},
		"too many bytes":  {Float32, []int{1 << 20, 1 << 20}, []int{1, 1}, 8, "more than"},
		"negative stride": {Float32, []int{2}, []int{-1}, 16, "stride of -1"},
		"reaches past":    {Float32, []int{4}, []int{2}, 16, "reach past"},
		"ragged buffer":   {Float32, []int{2}, []int{1}, 5, "bytes for an array"},
		// A half array decodes to float32, so it is bounded by what it grows to:
		// 2^29 halves are 1 GiB as read, 2 GiB as decoded.
		"decoded copy too big": {Float16, []int{1 << 29}, []int{1}, 1 << 30, "more than"},
	} {
		if _, err := layout(c.dt, c.shape, c.strides, c.buf); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", name, err)
		}
		if c.buf > 1<<20 { // a gibibyte of test buffer would prove nothing more
			continue
		}
		if _, err := decodeArray(make([]byte, c.buf), c.dt, c.shape, c.strides); err == nil {
			t.Errorf("%s: decode accepted it", name)
		}
	}
	// a stride whose product with a huge dimension would overflow a small int:
	// on a 32-bit platform this product wraps in an int, and the wrapped value
	// is small enough to pass. It is taken in int64, so it is refused on both.
	if _, err := layout(Float16, []int{1 << 20, 4}, []int{maxBytes, maxBytes}, 1<<20); err == nil || !strings.Contains(err.Error(), "reach past") {
		t.Errorf("an overflowing offset was accepted: %v", err)
	}
	// The same, past what an int can say: on 64-bit only, a stride beyond the cap.
	if strconv.IntSize == 64 {
		over := int64(maxBytes) + 1
		if _, err := layout(Float32, []int{2}, []int{int(over)}, 16); err == nil || !strings.Contains(err.Error(), "stride of") {
			t.Errorf("a stride past the cap: %v", err)
		}
	}
}

func TestEncodeRefusesTheWrongNumberOfValues(t *testing.T) {
	if err := encodeArray(make([]byte, 16), Float32, []int{2, 2}, []int{2, 1}, []float32{1, 2, 3}); err == nil {
		t.Fatal("3 values for 4 slots")
	}
	if err := encodeArray(make([]byte, 4), Float32, []int{2, 2}, []int{2, 1}, nil); err == nil {
		t.Fatal("a buffer too small")
	}
}

func TestArrayInputsAreCheckedBeforeTheyReachCoreML(t *testing.T) {
	good := Float16Array([]int{2, 2}, []float32{1, 2, 3, 4})
	if good.arr == nil || good.arr.dt != Float16 || good.arr.check() != nil {
		t.Fatalf("%+v", good.arr)
	}
	shape := []int{2, 2}
	v := Float32Array(shape, []float32{1, 2, 3, 4})
	shape[0] = 9 // the caller's slice must not alias the value's
	if v.arr.shape[0] != 2 || v.arr.check() != nil {
		t.Fatal("the shape was aliased")
	}
	if err := Float32Array([]int{2, 2}, []float32{1}).arr.check(); err == nil {
		t.Error("1 value for 4")
	}
	if err := Float32Array([]int{0}, nil).arr.check(); err == nil {
		t.Error("an empty dimension")
	}
}

func TestDeviceNamesAreReadable(t *testing.T) {
	for in, want := range map[string]string{
		"MLNeuralEngineComputeDevice": "neural-engine",
		"MLGPUComputeDevice":          "gpu",
		"MLCPUComputeDevice":          "cpu",
		"Something":                   "Something",
	} {
		if got := deviceName(in); got != want {
			t.Errorf("%s -> %s", in, got)
		}
	}
	if !(Placement{Preferred: "neural-engine"}).OnNeuralEngine() || (Placement{Preferred: "cpu"}).OnNeuralEngine() {
		t.Error("OnNeuralEngine")
	}
}

// Whatever the bytes, shape and strides, decoding returns an error or exactly
// as many values as the shape holds: never a panic, never a read outside.
func FuzzDecodeArray(f *testing.F) {
	f.Add([]byte{0, 0x3c, 0, 0x40}, byte(1), []byte{2}, []byte{1})
	f.Add(make([]byte, 32), byte(2), []byte{2, 2}, []byte{4, 1})
	f.Add([]byte{1, 2, 3}, byte(2), []byte{1, 1, 1}, []byte{0xff, 0xff, 0xff})
	f.Fuzz(func(t *testing.T, mem []byte, dt byte, shape, strides []byte) {
		sh, st := make([]int, len(shape)), make([]int, len(strides))
		for i, s := range shape {
			sh[i] = int(int8(s))
		}
		for i, s := range strides {
			st[i] = int(int8(s))
		}
		got, err := decodeArray(mem, DType(dt%3), sh, st)
		if err != nil {
			return
		}
		n := 1
		for _, d := range sh {
			n *= d
		}
		if len(got) != n {
			t.Fatalf("%d values for %v", len(got), sh)
		}
		// and what was read can be written back to a buffer of the same size
		out := make([]byte, len(mem))
		if err := encodeArray(out, DType(dt%3), sh, st, got); err != nil {
			t.Fatal(err)
		}
	})
}

func FuzzHalfBits(f *testing.F) {
	f.Add(uint32(0x3f800000))
	f.Add(uint32(0x7f800001))
	f.Fuzz(func(t *testing.T, bits uint32) {
		x := math.Float32frombits(bits)
		h := halfBits(x)
		back := half(h)
		if math.IsNaN(float64(x)) {
			if !math.IsNaN(float64(back)) {
				t.Fatalf("NaN lost: %#08x -> %#04x", bits, h)
			}
			return
		}
		// the nearest half: no other half is strictly closer
		for _, o := range []uint16{h - 1, h + 1} {
			if c := half(o); !math.IsNaN(float64(c)) && !math.IsInf(float64(back), 0) && !math.IsInf(float64(c), 0) &&
				math.Abs(float64(c)-float64(x)) < math.Abs(float64(back)-float64(x)) {
				t.Fatalf("%v -> %v, but %v is nearer", x, back, c)
			}
		}
	})
}
