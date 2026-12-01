package coreml

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/go-macos/coreml/internal/mlspec"
)

// The probe: does the Neural Engine compute a matrix product of small integers
// EXACTLY, and up to what magnitude? Ozaki scheme II needs both an exact
// accumulator and an exact output.
//
// A result about the Neural Engine is only that if the plan says the matmul is
// planned for it. Where it is not (a CI runner is a virtual machine without
// one), the probe reports the placement and skips: it must never present a CPU
// or GPU result as a Neural Engine one.

const probeM, probeN = 8, 8

type probeModel struct {
	m         *Model
	k         int
	in, out   DType
	placement Placement
	onANE     bool
}

var probeCache = map[string]*probeModel{}

func dt2spec(d DType) int {
	if d == Float16 {
		return mlspec.Float16
	}
	return mlspec.Float32
}

// openProbe writes, compiles, plans and opens the one-matmul model.
func openProbe(t *testing.T, in, out DType, k int) *probeModel {
	t.Helper()
	key := fmt.Sprintf("%v/%v/%d", in, out, k)
	if pm, ok := probeCache[key]; ok {
		return pm
	}
	spec, err := mlspec.BatchedMatMul(dt2spec(in), dt2spec(out), 1, probeM, k, probeN)
	if err != nil {
		t.Fatal(err)
	}
	dir, err := os.MkdirTemp("", "coreml-probe")
	if err != nil {
		t.Fatal(err)
	}
	src := filepath.Join(dir, "mm.mlmodel")
	if err := os.WriteFile(src, spec, 0o600); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dir, "mm.mlmodelc")
	if err := Compile(src, dst); err != nil {
		t.Fatalf("compile (%s): %v", key, err)
	}
	pl, err := Placements(dst, CPUAndNeuralEngine)
	if err != nil {
		t.Fatalf("placements (%s): %v", key, err)
	}
	pm := &probeModel{k: k, in: in, out: out}
	for _, p := range pl {
		if p.Name == "matmul" {
			pm.placement = p
			pm.onANE = p.OnNeuralEngine()
		}
	}
	m, err := Open(dst, CPUAndNeuralEngine)
	if err != nil {
		t.Fatalf("open (%s): %v", key, err)
	}
	pm.m = m
	probeCache[key] = pm
	return pm
}

func (pm *probeModel) run(t *testing.T, a, b []float32) []float32 {
	t.Helper()
	mk := Float32Array
	if pm.in == Float16 {
		mk = Float16Array
	}
	res, err := pm.m.Predict(map[string]Value{
		"a": mk([]int{1, probeM, pm.k}, a),
		"b": mk([]int{1, pm.k, probeN}, b),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer res.Close()
	arr, err := res.Array("c")
	if err != nil {
		t.Fatal(err)
	}
	if arr.DType != pm.out {
		t.Fatalf("output is %v, wanted %v", arr.DType, pm.out)
	}
	return arr.Values
}

// truth is the exact int64 product.
func truth(a, b []float32, k int) []int64 {
	out := make([]int64, probeM*probeN)
	for i := 0; i < probeM; i++ {
		for j := 0; j < probeN; j++ {
			var s int64
			for l := 0; l < k; l++ {
				s += int64(a[i*k+l]) * int64(b[l*probeN+j])
			}
			out[i*probeN+j] = s
		}
	}
	return out
}

// roundTo is what a perfect accumulator followed by one round-to-nearest-even
// into the output type would hold.
func roundTo(d DType, v int64) float32 {
	if d == Float16 {
		return half(halfBits(float32(v)))
	}
	return float32(v)
}

// representable reports whether the output type can hold v exactly: only then
// can "exact" be asked of the hardware.
func representable(d DType, v int64) bool { return float64(roundTo(d, v)) == float64(v) }

// faithful reports whether o is the value the output type rounds v to, or the
// representable neighbour on the other side of v: the accumulator was exact
// and only the last rounding differs. An overflow may saturate or be infinite.
func faithful(d DType, o float32, v int64) bool {
	r := roundTo(d, v)
	if o == r {
		return true
	}
	sign := float32(1)
	if v < 0 {
		sign = -1
	}
	av, ao, ar := math.Abs(float64(v)), math.Abs(float64(o)), math.Abs(float64(r))
	if (o < 0) != (v < 0) {
		return false
	}
	var next, prev float64
	if d == Float16 {
		rb := halfBits(float32(ar))
		next, prev = float64(half(rb+1)), float64(half(rb-1))
		if rb == 0 {
			prev = 0
		}
		if math.IsInf(ar, 0) { // overflowed: the largest finite half is as good as infinity
			return ao == 65504 || math.IsInf(ao, 0)
		}
	} else {
		next = float64(math.Nextafter32(float32(ar), float32(math.Inf(1))))
		prev = float64(math.Nextafter32(float32(ar), 0))
	}
	_ = sign
	if ar <= av {
		return ao == next
	}
	return ao == prev
}

// judge reports how many entries are not exact, and how many of those are not
// even faithful. Only entries whose truth the output type can hold count
// towards the first number: demanding 2049 of a half is asking for the
// impossible.
type outcome struct{ inexactRepresentable, notFaithful int }

func judge(out []float32, tr []int64, d DType) outcome {
	var o outcome
	for i, got := range out {
		if float64(got) == float64(tr[i]) {
			continue
		}
		if representable(d, tr[i]) {
			o.inexactRepresentable++
		}
		if !faithful(d, got, tr[i]) {
			o.notFaithful++
		}
	}
	return o
}

func filled(n int, v float32) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = v
	}
	return s
}

// The control: the judge must be able to fail, or "exact" means nothing.
func TestProbeJudgeCanFail(t *testing.T) {
	tr := []int64{4096, 7}
	if o := judge([]float32{4096, 7}, tr, Float16); o != (outcome{}) {
		t.Fatalf("equal values were judged %+v", o)
	}
	if o := judge([]float32{4096, 8}, tr, Float16); o.inexactRepresentable != 1 || o.notFaithful != 1 {
		t.Fatalf("a perturbed value was judged %+v", o)
	}
	// 2049 is not a half. 2048 is the tie-to-even answer and 2050 the other
	// neighbour: both faithful, neither exact, and neither the impossible.
	for _, got := range []float32{2048, 2050} {
		if o := judge([]float32{got}, []int64{2049}, Float16); o != (outcome{}) {
			t.Fatalf("%v for 2049 was judged %+v", got, o)
		}
	}
	if o := judge([]float32{2052}, []int64{2049}, Float16); o.notFaithful != 1 {
		t.Fatalf("2052 for 2049 passed as faithful: %+v", o)
	}
	if o := judge([]float32{16777216}, []int64{16777217}, Float32); o != (outcome{}) {
		t.Fatalf("fp32 rounds 2^24+1 to 2^24: %+v", o)
	}
	if o := judge([]float32{float32(math.Inf(1))}, []int64{70000}, Float16); o != (outcome{}) {
		t.Fatalf("overflow to +Inf is faithful: %+v", o)
	}
	if o := judge([]float32{-2050}, []int64{-2049}, Float16); o != (outcome{}) {
		t.Fatalf("negative neighbours: %+v", o)
	}
	if o := judge([]float32{2050}, []int64{-2049}, Float16); o.notFaithful != 1 {
		t.Fatalf("a wrong sign passed: %+v", o)
	}
}

type combo struct{ in, out DType }

var combos = []combo{{Float16, Float16}, {Float16, Float32}, {Float32, Float16}, {Float32, Float32}}

// voids counts, per type pair, the cases whose matmul was planned somewhere
// other than the Neural Engine. Those cases measure nothing about it, so they
// are skipped one by one and counted, never folded into a result.
var voids = map[string][]string{}

// onANE reports whether the case may be treated as a Neural Engine result.
func onANE(pm *probeModel) bool {
	if pm.onANE {
		return true
	}
	key := fmt.Sprintf("%v->%v", pm.in, pm.out)
	voids[key] = append(voids[key], fmt.Sprintf("K=%d:%s", pm.k, pm.placement.Preferred))
	return false
}

func tag(o outcome) string {
	switch {
	case o.inexactRepresentable > 0:
		return "BAD"
	case o.notFaithful > 0:
		return "UNFAITHFUL"
	}
	return "ok"
}

// ksFor returns the K values to probe for an all-max input of magnitude v: a
// sweep of powers of two plus the values straddling each output bound.
func ksFor(v int64) []int {
	set := map[int]bool{}
	for k := 1; k <= 8192; k *= 2 {
		set[k] = true
	}
	for _, bound := range []int64{1 << 11, 1 << 24} {
		k := bound / (v * v)
		for _, kk := range []int64{k - 1, k, k + 1, k + 2} {
			if kk >= 1 && kk <= 8192 {
				set[int(kk)] = true
			}
		}
	}
	out := make([]int, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

// TestProbeAllMax feeds a = b = v everywhere, so every output is K*v^2, the
// largest an accumulator of that length sees. It logs, per type pair and v,
// the first K where an entry the output could hold exactly was not, and the
// first K where the answer was not even faithful.
func TestProbeAllMax(t *testing.T) {
	vs := []int64{1, 2, 3, 8, 16, 45, 46, 64, 181, 1024, 2048}
	for _, c := range combos {
		for _, v := range vs {
			line := ""
			for _, k := range ksFor(v) {
				pm := openProbe(t, c.in, c.out, k)
				if !onANE(pm) {
					line += fmt.Sprintf(" K=%d:VOID", k)
					continue
				}
				a, b := filled(probeM*k, float32(v)), filled(k*probeN, float32(v))
				got := pm.run(t, a, b)
				o := judge(got, truth(a, b, k), c.out)
				line += fmt.Sprintf(" K=%d(out %d):%s", k, int64(k)*v*v, tag(o))
				if tag(o) != "ok" {
					line += fmt.Sprintf("[got %v]", got[0])
				}
			}
			t.Logf("%v->%v all=%d:%s", c.in, c.out, v, line)
		}
	}
	t.Logf("placement voids: %v", voids)
}

// TestProbeRandom uses seeded integers of mixed sign.
func TestProbeRandom(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, c := range combos {
		for _, r := range []int64{1, 15, 127, 2048} {
			for _, k := range []int{1, 7, 64, 513, 4096} {
				pm := openProbe(t, c.in, c.out, k)
				if !onANE(pm) {
					continue
				}
				a, b := make([]float32, probeM*k), make([]float32, k*probeN)
				for i := range a {
					a[i] = float32(rng.Int64N(2*r+1) - r)
				}
				for i := range b {
					b[i] = float32(rng.Int64N(2*r+1) - r)
				}
				o := judge(pm.run(t, a, b), truth(a, b, k), c.out)
				t.Logf("%v->%v random |v|<=%d K=%d: %+v", c.in, c.out, r, k, o)
			}
		}
	}
}

// TestProbeCancellation feeds a row whose first half is +v and second half -v
// against a column of v: the answer is 0, but a running sum peaks at K/2*v^2.
// An accumulator that overflows or rounds along the way shows it even though
// the final value is trivially representable.
func TestProbeCancellation(t *testing.T) {
	for _, c := range combos[:2] {
		for _, v := range []int64{1, 2, 4, 8, 16} {
			line := ""
			for _, k := range []int{64, 256, 1024, 4096, 8192} {
				pm := openProbe(t, c.in, c.out, k)
				if !onANE(pm) {
					line += fmt.Sprintf(" K=%d:VOID", k)
					continue
				}
				a := make([]float32, probeM*k)
				for i := range a {
					if i%k < k/2 {
						a[i] = float32(v)
					} else {
						a[i] = -float32(v)
					}
				}
				b := filled(k*probeN, float32(v))
				got := pm.run(t, a, b)
				o := judge(got, truth(a, b, k), c.out)
				line += fmt.Sprintf(" K=%d(peak %d):%s[got %v]", k, int64(k/2)*v*v, tag(o), got[0])
			}
			t.Logf("%v->%v +v/-v halves, v=%d:%s", c.in, c.out, v, line)
		}
	}
}

// TestProbeExactRegion ASSERTS the region the probe has proven on this
// hardware: with half-float inputs, every partial sum of magnitude at most
// 2^11 is an integer a half holds, and the result is exact. For |a|,|b| <= R
// that means K*R^2 <= 2048 whatever the signs. Beyond it the Neural Engine
// rounds to half (see the logged sweeps), so nothing is asserted there.
//
// Where the matmul is not planned for the Neural Engine the case is void and
// is skipped, never counted as a pass.
func TestProbeExactRegion(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 11))
	ran := 0
	for _, c := range combos[:2] { // float16 in; float16 and float32 out
		for _, r := range []int64{1, 2, 3, 8, 15, 45} {
			k := int(2048 / (r * r)) // the largest K with K*R^2 <= 2048
			for _, kk := range []int{1, k / 2, k} {
				if kk < 1 {
					continue
				}
				pm := openProbe(t, c.in, c.out, kk)
				if !onANE(pm) {
					continue
				}
				// adversarial: every entry at the extreme, positive
				a, b := filled(probeM*kk, float32(r)), filled(kk*probeN, float32(r))
				got := pm.run(t, a, b)
				tr := truth(a, b, kk)
				if o := judge(got, tr, c.out); o != (outcome{}) {
					t.Errorf("%v->%v all-max R=%d K=%d: %+v, got %v want %d", c.in, c.out, r, kk, o, got[0], tr[0])
				}
				// the comparison can fail: one entry off by one is caught
				bad := slices.Clone(got)
				bad[3]++
				if o := judge(bad, tr, c.out); o.inexactRepresentable != 1 {
					t.Errorf("control: a perturbed result was not caught: %+v", o)
				}
				// mixed signs, seeded
				for i := range a {
					a[i] = float32(rng.Int64N(2*r+1) - r)
				}
				for i := range b {
					b[i] = float32(rng.Int64N(2*r+1) - r)
				}
				got = pm.run(t, a, b)
				tr = truth(a, b, kk)
				if o := judge(got, tr, c.out); o != (outcome{}) {
					t.Errorf("%v->%v mixed R=%d K=%d: %+v", c.in, c.out, r, kk, o)
				}
				ran++
			}
		}
	}
	if ran == 0 {
		t.Skipf("VOID: no case ran on the Neural Engine here (%v); nothing asserted", voids)
	}
	t.Logf("asserted exact on the Neural Engine for %d (type pair, R, K) cases with K*R^2 <= 2048", ran)
}
