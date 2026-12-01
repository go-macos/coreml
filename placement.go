package coreml

import "fmt"

// Placement says where Core ML intends to run one operation of a model.
//
// It is the answer to "did it really use the Neural Engine?", which Open
// cannot give: a model opened with CPUAndNeuralEngine runs a layer the Neural
// Engine cannot do on the CPU, silently. A measurement of the Neural Engine
// that never read the placement may have measured the processor.
type Placement struct {
	// Name is the layer's name for a neural network, or the operation's first
	// output for an ML Program.
	Name string
	// Op is the layer type, or the operator name.
	Op string
	// Preferred is where Core ML will run it: "neural-engine", "gpu" or "cpu";
	// "unknown" when Core ML names no preferred device; or, for a device class
	// this package does not know, that class's Objective-C name, verbatim.
	Preferred string
	// Supported is every device that could, named the same way (so a class this
	// package does not know appears under its Objective-C name).
	Supported []string
}

// OnNeuralEngine reports whether the operation is planned for the Neural
// Engine.
func (p Placement) OnNeuralEngine() bool { return p.Preferred == "neural-engine" }

// checkStructure refuses a model whose structure Placements does not walk. An
// empty list must always mean "no operation", never "nothing was looked at": a
// caller that checks every layer is on the Neural Engine would be told yes.
func checkStructure(pipeline, neuralNetwork, program bool) error {
	if pipeline {
		return fmt.Errorf("coreml: placements of a pipeline model are not read (its sub-models are not walked)")
	}
	if !neuralNetwork && !program {
		return fmt.Errorf("coreml: this model has no neural network and no ML Program to read placements from")
	}
	return nil
}

// maxBlockDepth bounds the nesting of blocks (cond, while_loop) that collect
// follows: a structure is read from a model, so it is untrusted.
const maxBlockDepth = 64

// progBlock and progOp are the shape of an ML Program as collect reads it; the
// binding adapts Core ML's objects to them, and a test supplies its own.
type progBlock interface{ operations() []progOp }

type progOp interface {
	placement() Placement
	blocks() []progBlock
}

// collect appends the placement of every operation of a block, and of the
// blocks nested in an operation (the branches of a cond, the body of a
// while_loop), in program order.
func collect(b progBlock, out []Placement, depth int) ([]Placement, error) {
	for _, op := range b.operations() {
		out = append(out, op.placement())
		nested := op.blocks()
		if len(nested) > 0 && depth >= maxBlockDepth {
			return out, fmt.Errorf("coreml: blocks nested more than %d deep are not read", maxBlockDepth)
		}
		for _, n := range nested {
			var err error
			if out, err = collect(n, out, depth+1); err != nil {
				return out, err
			}
		}
	}
	return out, nil
}

// deviceName turns the Objective-C class of a compute device into a name.
func deviceName(class string) string {
	switch class {
	case "MLNeuralEngineComputeDevice":
		return "neural-engine"
	case "MLGPUComputeDevice":
		return "gpu"
	case "MLCPUComputeDevice":
		return "cpu"
	}
	return class
}
