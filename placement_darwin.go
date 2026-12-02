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
	nn, prog := st.Send(objc.Sel("neuralNetwork")), st.Send(objc.Sel("program"))
	if err := checkStructure(st.Send(objc.Sel("pipeline")) != 0, nn != 0, prog != 0); err != nil {
		return nil, err
	}
	if nn != 0 {
		layers := nn.Send(objc.Sel("layers"))
		for i, n := 0, int(layers.Send(objc.Sel("count"))); i < n; i++ {
			l := layers.Send(objc.Sel("objectAtIndex:"), uintptr(i))
			u := r.plan.Send(objc.Sel("computeDeviceUsageForNeuralNetworkLayer:"), l)
			out = append(out, placement(objc.Stringify(l.Send(objc.Sel("name"))),
				objc.Stringify(l.Send(objc.Sel("type"))), u))
		}
	}
	if prog != 0 {
		fns := prog.Send(objc.Sel("functions")).Send(objc.Sel("allValues"))
		for i, n := 0, int(fns.Send(objc.Sel("count"))); i < n; i++ {
			blk := objBlock{r.plan, fns.Send(objc.Sel("objectAtIndex:"), uintptr(i)).Send(objc.Sel("block"))}
			var err error
			if out, err = collect(blk, out, 0); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

// objBlock and objOp adapt Core ML's MLModelStructureProgramBlock and
// MLModelStructureProgramOperation to what collect reads.
type objBlock struct{ plan, id objc.ID }

func (b objBlock) operations() []progOp {
	ops := b.id.Send(objc.Sel("operations"))
	out := make([]progOp, int(ops.Send(objc.Sel("count"))))
	for j := range out {
		out[j] = objOp{b.plan, ops.Send(objc.Sel("objectAtIndex:"), uintptr(j))}
	}
	return out
}

type objOp struct{ plan, id objc.ID }

func (o objOp) placement() Placement {
	u := o.plan.Send(objc.Sel("computeDeviceUsageForMLProgramOperation:"), o.id)
	name := ""
	if outs := o.id.Send(objc.Sel("outputs")); int(outs.Send(objc.Sel("count"))) > 0 {
		name = objc.Stringify(outs.Send(objc.Sel("objectAtIndex:"), uintptr(0)).Send(objc.Sel("name")))
	}
	return placement(name, objc.Stringify(o.id.Send(objc.Sel("operatorName"))), u)
}

func (o objOp) blocks() []progBlock {
	nested := o.id.Send(objc.Sel("blocks"))
	out := make([]progBlock, int(nested.Send(objc.Sel("count"))))
	for k := range out {
		out[k] = objBlock{o.plan, nested.Send(objc.Sel("objectAtIndex:"), uintptr(k))}
	}
	return out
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
