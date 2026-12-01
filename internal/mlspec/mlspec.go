// Package mlspec writes a Core ML model specification (.mlmodel) in Go, with
// no Python and no coremltools, for tests that need a model of a known shape.
//
// It is internal on purpose: it encodes the three protobuf messages one
// matrix-product model needs, by hand, from the field numbers in
// apple/coremltools mlmodel/format (Model.proto, NeuralNetwork.proto,
// FeatureTypes.proto; BSD-3), and nothing else.
package mlspec

import "fmt"

// Field numbers, each from the .proto named beside it.
const (
	// Model.proto, message Model.
	modelSpecVersion   = 1
	modelDescription   = 2
	modelNeuralNet     = 500 // oneof Type: NeuralNetwork neuralNetwork = 500
	modelPipeline      = 202 // oneof Type: Pipeline pipeline = 202
	pipelineModels     = 1   // Pipeline.proto: repeated Model models = 1
	specVersionFloat16 = 7   // "7 : iOS 16, macOS 13 ... FLOAT16 array data type"

	// Model.proto, message ModelDescription and FeatureDescription.
	descInput  = 1
	descOutput = 10
	featName   = 1
	featType   = 3
	// FeatureTypes.proto, FeatureType.multiArrayType = 5; ArrayFeatureType.
	typeMultiArray = 5
	arrShape       = 1
	arrDataType    = 2

	// NeuralNetwork.proto, message NeuralNetwork.
	nnLayers       = 1
	nnArrayMapping = 5
	exactMapping   = 1 // EXACT_ARRAY_MAPPING: the shape is passed through as given

	// NeuralNetworkLayer.
	layerName   = 1
	layerInput  = 2
	layerOutput = 3
	layerMatmul = 1045 // BatchedMatMulLayerParams batchedMatmul = 1045

	// BatchedMatMulLayerParams.
	matmulTransA = 1
	matmulTransB = 2
)

// ArrayDataType values from FeatureTypes.proto.
const (
	Float32 = 65568 // 0x10000 | 32
	Float16 = 65552 // 0x10000 | 16
)

// BatchedMatMul is the serialised .mlmodel of exactly one layer: out = a x b,
// with a of shape [batch, m, k], b of shape [batch, k, n] and out of shape
// [batch, m, n]. inType and outType are Float16 or Float32 (ArrayDataType).
func BatchedMatMul(inType, outType, batch, m, k, n int) ([]byte, error) {
	desc, nn, err := matmulParts(inType, outType, batch, m, k, n)
	if err != nil {
		return nil, err
	}
	return model(desc, modelNeuralNet, nn), nil
}

// model is a Model message: the spec version, the description and one member
// of the oneof Type.
func model(desc []byte, typ int, body []byte) []byte {
	var m []byte
	m = appendTag(m, modelSpecVersion, 0)
	m = appendVarint(m, specVersionFloat16)
	m = appendBytes(m, modelDescription, desc)
	return appendBytes(m, typ, body)
}

// PipelinedBatchedMatMul is the same product wrapped as a one-stage pipeline
// (Model.proto: Pipeline pipeline = 202; Pipeline.models = 1), a model whose
// layers are not at the top of its structure.
func PipelinedBatchedMatMul(inType, outType, batch, m, k, n int) ([]byte, error) {
	desc, nn, err := matmulParts(inType, outType, batch, m, k, n)
	if err != nil {
		return nil, err
	}
	pipe := appendBytes(nil, pipelineModels, model(desc, modelNeuralNet, nn))
	return model(desc, modelPipeline, pipe), nil
}

// matmulParts is the ModelDescription and the NeuralNetwork of the product.
func matmulParts(inType, outType, batch, m, k, n int) (desc, nn []byte, err error) {
	for _, t := range []int{inType, outType} {
		if t != Float16 && t != Float32 {
			return nil, nil, fmt.Errorf("mlspec: array data type %d", t)
		}
	}
	for _, d := range []int{batch, m, k, n} {
		if d < 1 {
			return nil, nil, fmt.Errorf("mlspec: dimension %d", d)
		}
	}
	arr := func(t int, shape ...int) []byte {
		var s []byte
		for _, d := range shape {
			s = appendVarint(s, uint64(d))
		}
		var a []byte
		a = appendBytes(a, arrShape, s) // repeated int64: packed
		a = appendTag(a, arrDataType, 0)
		a = appendVarint(a, uint64(t))
		return msg(typeMultiArray, a)
	}
	feat := func(name string, ft []byte) []byte {
		var f []byte
		f = appendBytes(f, featName, []byte(name))
		f = appendBytes(f, featType, ft)
		return f
	}
	desc = appendBytes(desc, descInput, feat("a", arr(inType, batch, m, k)))
	desc = appendBytes(desc, descInput, feat("b", arr(inType, batch, k, n)))
	desc = appendBytes(desc, descOutput, feat("c", arr(outType, batch, m, n)))

	var layer []byte
	layer = appendBytes(layer, layerName, []byte("matmul"))
	layer = appendBytes(layer, layerInput, []byte("a"))
	layer = appendBytes(layer, layerInput, []byte("b"))
	layer = appendBytes(layer, layerOutput, []byte("c"))
	// BatchedMatMulLayerParams with both transposes false: an empty message.
	layer = appendBytes(layer, layerMatmul, nil)

	nn = appendBytes(nn, nnLayers, layer)
	nn = appendTag(nn, nnArrayMapping, 0)
	nn = appendVarint(nn, exactMapping)
	return desc, nn, nil
}

// msg wraps a message body as field num.
func msg(num int, body []byte) []byte { return appendBytes(nil, num, body) }

func appendVarint(b []byte, v uint64) []byte {
	for v >= 0x80 {
		b = append(b, byte(v)|0x80)
		v >>= 7
	}
	return append(b, byte(v))
}

// appendTag writes a field key: number<<3 | wire type (0 varint, 2 length-delimited).
func appendTag(b []byte, num, wire int) []byte {
	return appendVarint(b, uint64(num)<<3|uint64(wire))
}

func appendBytes(b []byte, num int, body []byte) []byte {
	b = appendTag(b, num, 2)
	b = appendVarint(b, uint64(len(body)))
	return append(b, body...)
}
