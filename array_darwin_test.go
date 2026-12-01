package coreml

import (
	"strings"
	"testing"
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
	if _, err := res.Array("nothing"); err == nil || !strings.Contains(err.Error(), "nothing") {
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
	for name, in := range map[string]map[string]Value{
		"wrong shape":  {"a": Float16Array([]int{1, probeM, 5}, filled(probeM*5, 1)), "b": Float16Array([]int{1, 4, probeN}, onesB)},
		"bad values":   {"a": Float16Array([]int{1, probeM, 4}, ones[:3]), "b": Float16Array([]int{1, 4, probeN}, onesB)},
		"missing":      {"a": Float16Array([]int{1, probeM, 4}, ones)},
		"not an array": {"a": {}, "b": {}},
	} {
		if r, err := pm.m.Predict(in); err == nil {
			r.Close()
			t.Errorf("%s: accepted", name)
		}
	}

	if _, err := Placements("/nonexistent/none.mlmodelc", CPUAndNeuralEngine); err == nil {
		t.Error("placements of a missing model")
	}
}
