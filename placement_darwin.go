package coreml

import (
	"fmt"
	"time"

	"github.com/go-macos/objc"
)

// planTimeout bounds the wait for MLComputePlan's completion handler.
//
// It is a variable so that a test can make the wait expire.
var planTimeout = 2 * time.Minute

// Seams, replaced by a test: a real macOS has the frameworks, and one before
// 14.4 has no MLComputePlan.
var (
	loadFrameworks = load
	planClass      = func() objc.ID { return objc.ClassID("MLComputePlan") }
)

// Placements asks Core ML, through MLComputePlan (macOS 14.4 or later), where
// each operation of a compiled model would run if opened with units.
//
// It is a plan, not a trace: it is what Core ML anticipates, which is the
// strongest statement the public API makes about placement.
func Placements(path string, units Units) ([]Placement, error) {
	if err := loadFrameworks(); err != nil {
		return nil, err
	}
	var out []Placement
	var err error
	objc.AutoreleasePool(func() {
		out, err = placements(path, units)
	})
	return out, err
}

func placements(path string, units Units) ([]Placement, error) {
	cls := planClass()
	if cls == 0 {
		return nil, fmt.Errorf("coreml: MLComputePlan needs macOS 14.4 or later")
	}
	cfg := objc.ClassID("MLModelConfiguration").Send(objc.Sel("alloc")).Send(objc.Sel("init"))
	defer cfg.Send(objc.Sel("release"))
	cfg.Send(objc.Sel("setComputeUnits:"), uintptr(units))

	type reply struct {
		plan objc.ID
		err  string
	}
	ch := make(chan reply, 1)
	blk := objc.NewBlock(func(b objc.Block, plan objc.ID, e objc.ID) {
		if plan == 0 {
			ch <- reply{err: nserr(e, "no compute plan")}
			return
		}
		plan.Send(objc.Sel("retain")) // it dies with the handler's pool otherwise
		ch <- reply{plan: plan}
	})
	cls.Send(objc.Sel("loadContentsOfURL:configuration:completionHandler:"), nsurl(path), cfg, blk)
	var r reply
	select {
	case r = <-ch:
	case <-time.After(planTimeout):
		// The handler may still run, so the block must outlive it. Whoever the
		// answer comes to later releases the block and the plan it carries.
		go func() {
			late := <-ch
			if late.plan != 0 {
				late.plan.Send(objc.Sel("release"))
			}
			blk.Release()
		}()
		return nil, fmt.Errorf("coreml: no compute plan after %v", planTimeout)
	}
	blk.Release()
	if r.plan == 0 {
		return nil, fmt.Errorf("coreml: %s", r.err)
	}
	defer r.plan.Send(objc.Sel("release"))

	st := r.plan.Send(objc.Sel("modelStructure"))
	var out []Placement
	// A structure this function does not walk is an error, never an empty list:
	// a caller checking that every layer is on the Neural Engine must not be
	// told "yes" about layers nobody looked at.
	if st.Send(objc.Sel("pipeline")) != 0 {
		return nil, fmt.Errorf("coreml: placements of a pipeline model are not read (its sub-models are not walked)")
	}
	if nn := st.Send(objc.Sel("neuralNetwork")); nn != 0 {
		layers := nn.Send(objc.Sel("layers"))
		for i, n := 0, int(layers.Send(objc.Sel("count"))); i < n; i++ {
			l := layers.Send(objc.Sel("objectAtIndex:"), uintptr(i))
			u := r.plan.Send(objc.Sel("computeDeviceUsageForNeuralNetworkLayer:"), l)
			out = append(out, placement(objc.Stringify(l.Send(objc.Sel("name"))),
				objc.Stringify(l.Send(objc.Sel("type"))), u))
		}
	}
	prog := st.Send(objc.Sel("program"))
	if prog != 0 {
		fns := prog.Send(objc.Sel("functions")).Send(objc.Sel("allValues"))
		for i, n := 0, int(fns.Send(objc.Sel("count"))); i < n; i++ {
			blk := fns.Send(objc.Sel("objectAtIndex:"), uintptr(i)).Send(objc.Sel("block"))
			var err error
			if out, err = programOps(r.plan, blk, out, 0); err != nil {
				return nil, err
			}
		}
	}
	if prog == 0 && st.Send(objc.Sel("neuralNetwork")) == 0 {
		return nil, fmt.Errorf("coreml: this model has no neural network and no ML Program to read placements from")
	}
	return out, nil
}

// maxBlockDepth bounds the nesting of blocks (cond, while_loop) that
// programOps follows: a structure is read from a model, so it is untrusted.
const maxBlockDepth = 64

// programOps appends the placement of every operation of a block, and of the
// blocks nested in an operation (the branches of a cond, the body of a
// while_loop), in program order.
func programOps(plan, blk objc.ID, out []Placement, depth int) ([]Placement, error) {
	ops := blk.Send(objc.Sel("operations"))
	for j, m := 0, int(ops.Send(objc.Sel("count"))); j < m; j++ {
		op := ops.Send(objc.Sel("objectAtIndex:"), uintptr(j))
		u := plan.Send(objc.Sel("computeDeviceUsageForMLProgramOperation:"), op)
		name := ""
		if outs := op.Send(objc.Sel("outputs")); int(outs.Send(objc.Sel("count"))) > 0 {
			name = objc.Stringify(outs.Send(objc.Sel("objectAtIndex:"), uintptr(0)).Send(objc.Sel("name")))
		}
		out = append(out, placement(name, objc.Stringify(op.Send(objc.Sel("operatorName"))), u))
		nested := op.Send(objc.Sel("blocks"))
		if c := int(nested.Send(objc.Sel("count"))); c > 0 && depth >= maxBlockDepth {
			return out, fmt.Errorf("coreml: blocks nested more than %d deep are not read", maxBlockDepth)
		}
		for k, c := 0, int(nested.Send(objc.Sel("count"))); k < c; k++ {
			var err error
			if out, err = programOps(plan, nested.Send(objc.Sel("objectAtIndex:"), uintptr(k)), out, depth+1); err != nil {
				return out, err
			}
		}
	}
	return out, nil
}

func className(dev objc.ID) string {
	return objc.Stringify(dev.Send(objc.Sel("class")).Send(objc.Sel("description")))
}

func placement(name, op string, usage objc.ID) Placement {
	p := Placement{Name: name, Op: op, Preferred: "unknown"}
	// A nil usage answers nil to everything: no preferred device, none supported.
	if d := usage.Send(objc.Sel("preferredComputeDevice")); d != 0 {
		p.Preferred = deviceName(className(d))
	}
	devs := usage.Send(objc.Sel("supportedComputeDevices"))
	for i, n := 0, int(devs.Send(objc.Sel("count"))); i < n; i++ {
		p.Supported = append(p.Supported, deviceName(className(devs.Send(objc.Sel("objectAtIndex:"), uintptr(i)))))
	}
	return p
}
