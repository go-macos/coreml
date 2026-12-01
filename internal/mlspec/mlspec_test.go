package mlspec

import (
	"slices"
	"testing"
)

// field is one decoded protobuf field: a varint value or a length-delimited body.
type field struct {
	num  int
	wire int
	v    uint64
	body []byte
}

// parse is a reader written from the protobuf wire format alone, independent of
// the writer under test. It fails the test on anything malformed.
func parse(t *testing.T, b []byte) []field {
	t.Helper()
	var out []field
	varint := func() uint64 {
		var v uint64
		for shift := 0; ; shift += 7 {
			if len(b) == 0 || shift > 63 {
				t.Fatal("truncated varint")
			}
			c := b[0]
			b = b[1:]
			v |= uint64(c&0x7f) << shift
			if c < 0x80 {
				return v
			}
		}
	}
	for len(b) > 0 {
		key := varint()
		f := field{num: int(key >> 3), wire: int(key & 7)}
		switch f.wire {
		case 0:
			f.v = varint()
		case 2:
			n := int(varint())
			if n > len(b) {
				t.Fatalf("field %d: %d bytes of %d", f.num, n, len(b))
			}
			f.body, b = b[:n], b[n:]
		default:
			t.Fatalf("field %d: wire type %d", f.num, f.wire)
		}
		out = append(out, f)
	}
	return out
}

func only(t *testing.T, fs []field, num int) field {
	t.Helper()
	var got []field
	for _, f := range fs {
		if f.num == num {
			got = append(got, f)
		}
	}
	if len(got) != 1 {
		t.Fatalf("field %d appears %d times", num, len(got))
	}
	return got[0]
}

func all(fs []field, num int) (out []field) {
	for _, f := range fs {
		if f.num == num {
			out = append(out, f)
		}
	}
	return out
}

func TestBatchedMatMulDecodesToTheDeclaredModel(t *testing.T) {
	b, err := BatchedMatMul(Float16, Float32, 3, 8, 64, 5)
	if err != nil {
		t.Fatal(err)
	}
	model := parse(t, b)
	if v := only(t, model, 1).v; v != 7 {
		t.Errorf("specification version %d", v)
	}
	desc := parse(t, only(t, model, 2).body)
	type io struct {
		name  string
		dt    uint64
		shape []uint64
	}
	read := func(f field) io {
		ff := parse(t, f.body)
		arr := parse(t, only(t, parse(t, only(t, ff, 3).body), 5).body)
		var shape []uint64
		packed := only(t, arr, 1).body
		for len(packed) > 0 {
			var v uint64
			for shift := 0; ; shift += 7 {
				c := packed[0]
				packed = packed[1:]
				v |= uint64(c&0x7f) << shift
				if c < 0x80 {
					break
				}
			}
			shape = append(shape, v)
		}
		return io{string(only(t, ff, 1).body), only(t, arr, 2).v, shape}
	}
	ins := all(desc, 1)
	if len(ins) != 2 {
		t.Fatalf("%d inputs", len(ins))
	}
	if a := read(ins[0]); a.name != "a" || a.dt != Float16 || !slices.Equal(a.shape, []uint64{3, 8, 64}) {
		t.Errorf("a: %+v", a)
	}
	if bb := read(ins[1]); bb.name != "b" || bb.dt != Float16 || !slices.Equal(bb.shape, []uint64{3, 64, 5}) {
		t.Errorf("b: %+v", bb)
	}
	if c := read(only(t, desc, 10)); c.name != "c" || c.dt != Float32 || !slices.Equal(c.shape, []uint64{3, 8, 5}) {
		t.Errorf("c: %+v", c)
	}

	nn := parse(t, only(t, model, 500).body)
	if only(t, nn, 5).v != 1 {
		t.Error("array mapping is not EXACT_ARRAY_MAPPING")
	}
	layer := parse(t, only(t, nn, 1).body)
	if string(only(t, layer, 1).body) != "matmul" {
		t.Error("layer name")
	}
	var in []string
	for _, f := range all(layer, 2) {
		in = append(in, string(f.body))
	}
	if !slices.Equal(in, []string{"a", "b"}) || string(only(t, layer, 3).body) != "c" {
		t.Errorf("wiring %v", in)
	}
	if mm := only(t, layer, 1045); len(mm.body) != 0 {
		t.Errorf("BatchedMatMulLayerParams is not the default (no transposes): %v", mm.body)
	}
}

func TestBatchedMatMulRefusesWhatItCannotWrite(t *testing.T) {
	for name, c := range map[string][6]int{
		"input type":  {1, Float32, 1, 1, 1, 1},
		"output type": {Float16, 2, 1, 1, 1, 1},
		"batch":       {Float16, Float16, 0, 1, 1, 1},
		"m":           {Float16, Float16, 1, -1, 1, 1},
		"k":           {Float16, Float16, 1, 1, 0, 1},
		"n":           {Float16, Float16, 1, 1, 1, 0},
	} {
		if b, err := BatchedMatMul(c[0], c[1], c[2], c[3], c[4], c[5]); err == nil || b != nil {
			t.Errorf("%s: %v %v", name, b, err)
		}
	}
}

func TestThePipelineWrapsTheSameModelAsItsOnlyStage(t *testing.T) {
	inner, err := BatchedMatMul(Float16, Float32, 1, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	b, err := PipelinedBatchedMatMul(Float16, Float32, 1, 2, 3, 4)
	if err != nil {
		t.Fatal(err)
	}
	model := parse(t, b)
	if len(all(model, 500)) != 0 {
		t.Error("a pipeline model has no neural network of its own")
	}
	stages := all(parse(t, only(t, model, 202).body), 1) // Pipeline.models
	if len(stages) != 1 || !slices.Equal(stages[0].body, inner) {
		t.Errorf("the stage is not the matmul model: %d stages", len(stages))
	}
	if !slices.Equal(only(t, model, 2).body, only(t, parse(t, inner), 2).body) {
		t.Error("the description differs from the stage's")
	}
	if b, err := PipelinedBatchedMatMul(Float16, Float32, 0, 2, 3, 4); err == nil || b != nil {
		t.Errorf("a bad dimension: %v %v", b, err)
	}
}

func TestVarintsAreLittleEndianBase128(t *testing.T) {
	for v, want := range map[uint64][]byte{
		0: {0}, 1: {1}, 127: {0x7f}, 128: {0x80, 1}, 300: {0xac, 2}, 8192: {0x80, 0x40},
		65568: {0xa0, 0x80, 0x04},
	} {
		if got := appendVarint(nil, v); !slices.Equal(got, want) {
			t.Errorf("%d: % x, want % x", v, got, want)
		}
	}
	// A dimension of 8192 must survive a trip through the shape of a real model.
	b, err := BatchedMatMul(Float16, Float16, 1, 8, 8192, 8)
	if err != nil || len(b) == 0 {
		t.Fatal(err)
	}
}
