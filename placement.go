package coreml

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
