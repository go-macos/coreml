package coreml

import (
	"strings"
	"testing"
)

type fakeBlock []fakeOp

func (b fakeBlock) operations() []progOp {
	out := make([]progOp, len(b))
	for i := range b {
		out[i] = b[i]
	}
	return out
}

type fakeOp struct {
	name   string
	nested []fakeBlock
}

func (o fakeOp) placement() Placement { return Placement{Name: o.name} }
func (o fakeOp) blocks() []progBlock {
	out := make([]progBlock, len(o.nested))
	for i := range o.nested {
		out[i] = o.nested[i]
	}
	return out
}

func TestOnlyAWalkedStructureAnswersPlacements(t *testing.T) {
	for name, c := range map[string]struct {
		pipeline, nn, prog bool
		want               string // "" = accepted
	}{
		"neural network": {false, true, false, ""},
		"ml program":     {false, false, true, ""},
		"pipeline":       {true, false, false, "pipeline"},
		"pipeline+nn":    {true, true, false, "pipeline"},
		"neither":        {false, false, false, "no neural network"},
	} {
		err := checkStructure(c.pipeline, c.nn, c.prog)
		if (c.want == "") != (err == nil) || (err != nil && !strings.Contains(err.Error(), c.want)) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func names(p []Placement) string {
	var s []string
	for _, x := range p {
		s = append(s, x.Name)
	}
	return strings.Join(s, ",")
}

func TestCollectWalksOperationsAndTheBlocksNestedInThem(t *testing.T) {
	// a cond with two branches, one of which holds a while_loop with a body
	prog := fakeBlock{
		{name: "a"},
		{name: "cond", nested: []fakeBlock{
			{{name: "then1"}, {name: "loop", nested: []fakeBlock{{{name: "body"}}}}},
			{{name: "else1"}},
		}},
		{name: "z"},
	}
	got, err := collect(prog, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	if g := names(got); g != "a,cond,then1,loop,body,else1,z" {
		t.Errorf("program order: %s", g)
	}
	if got, err := collect(fakeBlock{}, nil, 0); err != nil || len(got) != 0 {
		t.Errorf("an empty block: %v %v", got, err)
	}
}

func TestCollectRefusesBlocksNestedTooDeep(t *testing.T) {
	deep := func(levels int) fakeBlock {
		b := fakeBlock{{name: "leaf"}}
		for i := 0; i < levels; i++ {
			b = fakeBlock{{name: "wrap", nested: []fakeBlock{b}}}
		}
		return b
	}
	// maxBlockDepth levels of nesting are read; one more is an error, and the
	// operations met on the way are not presented as the whole answer.
	if got, err := collect(deep(maxBlockDepth), nil, 0); err != nil || len(got) != maxBlockDepth+1 {
		t.Errorf("at the bound: %d operations, %v", len(got), err)
	}
	if _, err := collect(deep(maxBlockDepth+1), nil, 0); err == nil || !strings.Contains(err.Error(), "nested more than") {
		t.Errorf("past the bound: %v", err)
	}
}
