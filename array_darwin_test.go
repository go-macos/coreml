package coreml

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/go-macos/coreml/internal/mlspec"
	"github.com/go-macos/objc"
)

func TestArrayAndPlacementsRefuseWhatTheyCannotRead(t *testing.T) {
	pm := openProbe(t, Float16, Float32, 4)
	ones := filled(probeM*4, 1)
	onesB := filled(4*probeN, 1)

	// the model's own features say what they are
	for _, f := range pm.m.Inputs() {
		if f.DType != Float16 || len(f.Shape) != 3 {
			t.Errorf("input %s: %v %v", f.Name, f.DType, f.Shape)
		}
	}
	if out := pm.m.Outputs(); len(out) != 1 || out[0].DType != Float32 {
		t.Errorf("outputs %+v", out)
	}

	res, err := pm.m.Predict(map[string]Value{
		"a": Float16Array([]int{1, probeM, 4}, ones),
		"b": Float16Array([]int{1, 4, probeN}, onesB),
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := res.Array("nothing"); err == nil || !strings.Contains(err.Error(), "returned nothing called") {
		t.Errorf("a missing output: %v", err)
	}
	got, err := res.Array("c")
	if err != nil || len(got.Values) != probeM*probeN || got.Values[0] != 4 {
		t.Fatalf("%v %v", got, err)
	}
	res.Close()
	if _, err := res.Array("c"); err == nil {
		t.Error("read from a closed result")
	}
	var nilRes *Result
	if _, err := nilRes.Array("c"); err == nil {
		t.Error("read from a nil result")
	}

	// inputs that do not fit the model are refused, not passed to Core ML
	badPic := Image(make([]byte, 8), 4, 4)
	picErr := func() string { _, e := pixelBuffer(badPic); return e.Error() }()
	for name, c := range map[string]struct {
		in   map[string]Value
		want string
	}{
		"wrong shape": {map[string]Value{"a": Float16Array([]int{1, probeM, 5}, filled(probeM*5, 1)), "b": Float16Array([]int{1, 4, probeN}, onesB)}, ""},
		"bad values":  {map[string]Value{"a": Float16Array([]int{1, probeM, 4}, ones[:3]), "b": Float16Array([]int{1, 4, probeN}, onesB)}, "values for a shape"},
		"bad picture": {map[string]Value{"a": badPic}, picErr},
		"missing":     {map[string]Value{"a": Float16Array([]int{1, probeM, 4}, ones)}, ""},
	} {
		r, err := pm.m.Predict(c.in)
		if err == nil {
			r.Close()
			t.Errorf("%s: accepted", name)
			continue
		}
		if !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want it to say %q", name, err, c.want)
		}
	}

	// What a real Core ML never does is made to happen, to see each error leave.
	boom := errors.New("boom")
	defer func(e func([]byte, DType, []int, []int, []float32) error, d func([]byte, DType, []int, []int) ([]float32, error), a func(int) DType) {
		encodeInto, decodeFrom, arrayDType = e, d, a
	}(encodeInto, decodeFrom, arrayDType)
	good := map[string]Value{
		"a": Float16Array([]int{1, probeM, 4}, ones),
		"b": Float16Array([]int{1, 4, probeN}, onesB),
	}
	// A malformed array is refused before Core ML allocates anything for it.
	encodeInto = func([]byte, DType, []int, []int, []float32) error { return boom }
	if r, err := pm.m.Predict(map[string]Value{"a": Float16Array([]int{1, probeM, 4}, ones[:3]), "b": Float16Array([]int{1, 4, probeN}, onesB[:3])}); err == nil || errors.Is(err, boom) {
		if r != nil {
			r.Close()
		}
		t.Errorf("a malformed array reached the allocator: %v", err)
	}
	if r, err := pm.m.Predict(good); !errors.Is(err, boom) {
		if r != nil {
			r.Close()
		}
		t.Errorf("an encode failure: %v", err)
	}
	encodeInto = encodeArray

	res2, err := pm.m.Predict(good)
	if err != nil {
		t.Fatal(err)
	}
	defer res2.Close()
	decodeFrom = func([]byte, DType, []int, []int) ([]float32, error) { return nil, boom }
	if _, err := res2.Array("c"); !errors.Is(err, boom) {
		t.Errorf("a decode failure: %v", err)
	}
	decodeFrom = decodeArray
	arrayDType = func(int) DType { return DTypeOther }
	if _, err := res2.Array("c"); err == nil || !strings.Contains(err.Error(), "not a float16 or float32") {
		t.Errorf("an output of another type: %v", err)
	}
	arrayDType = dtypeOf

	loadFrameworks = func() error { return boom }
	if _, err := Placements("x", CPUAndNeuralEngine); !errors.Is(err, boom) {
		t.Errorf("frameworks that did not load: %v", err)
	}
	loadFrameworks = load
	planClass = func() objc.ID { return 0 }
	if _, err := Placements("x", CPUAndNeuralEngine); err == nil || !strings.Contains(err.Error(), "14.4") {
		t.Errorf("a macOS without MLComputePlan: %v", err)
	}
	planClass = func() objc.ID { return objc.ClassID("MLComputePlan") }

	if _, err := Placements("/nonexistent/none.mlmodelc", CPUAndNeuralEngine); err == nil || len(err.Error()) < 20 || strings.Contains(err.Error(), "ML Program") {
		// (a plan that never loaded must report why, not be read as a model with no structure)
		t.Errorf("placements of a missing model: %v", err)
	}
	if p := placement("n", "op", 0); p.Preferred != "unknown" || p.Supported != nil {
		t.Errorf("no usage: %+v", p)
	}

	// Core ML refusing to allocate an array: its own reason reaches the caller
	// (a real refusal, from asking for a shape with a zero dimension), and
	// nil is never handed to featureValueWithMultiArray:.
	allocArray = func(_ []int, dt DType, e *objc.ID) objc.ID { return newMultiArray([]int{0}, dt, e) }
	if r, err := pm.m.Predict(good); err == nil || strings.Contains(err.Error(), "could not be made") {
		if r != nil {
			r.Close()
		}
		t.Errorf("a refused allocation: %v", err)
	}
	allocArray = newMultiArray
	allocArray = func(_ []int, _ DType, _ *objc.ID) objc.ID { return 0 }
	if _, err := arrayFeature(good["a"].arr); err == nil || !strings.Contains(err.Error(), "refused to allocate") {
		t.Errorf("a refusal without an NSError: %v", err)
	}
	allocArray = newMultiArray
}

func TestPlacementsRefuseAPipelineRatherThanAnswerEmpty(t *testing.T) {
	spec, err := mlspec.PipelinedBatchedMatMul(mlspec.Float16, mlspec.Float32, 1, probeM, 4, probeN)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "p.mlmodel")
	if err := os.WriteFile(src, spec, 0o600); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dir, "p.mlmodelc")
	if err := Compile(src, dst); err != nil {
		t.Skipf("this Core ML does not compile a pipeline model: %v", err)
	}
	pl, err := Placements(dst, CPUAndNeuralEngine)
	if err == nil || !strings.Contains(err.Error(), "pipeline") {
		t.Errorf("a pipeline model: %v %v", pl, err)
	}
}

func TestAPlacementsTimeoutReleasesWhatArrivesLate(t *testing.T) {
	spec, err := mlspec.BatchedMatMul(mlspec.Float16, mlspec.Float32, 1, probeM, 4, probeN)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "m.mlmodel")
	if err := os.WriteFile(src, spec, 0o600); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dir, "m.mlmodelc")
	if err := Compile(src, dst); err != nil {
		t.Fatal(err)
	}
	defer func(d time.Duration) { planTimeout = d }(planTimeout)
	planTimeout = time.Nanosecond
	// The plan usually loses the race against a nanosecond; it is allowed to
	// win a few times. Each timeout leaves a goroutine that must finish by
	// releasing the block and the plan.
	timedOut := 0
	for range 50 {
		if _, err := Placements(dst, CPUAndNeuralEngine); err != nil && strings.Contains(err.Error(), "no compute plan after") {
			timedOut++
		}
	}
	if timedOut == 0 {
		t.Fatal("no attempt timed out")
	}
	time.Sleep(2 * time.Second) // let the late answers arrive and be released
}
