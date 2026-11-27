#: ModelProto.
pub const MODEL_GRAPH = 7
pub const MODEL_OPSET = 8

#: OperatorSetIdProto.
pub const OPSET_DOMAIN = 1
pub const OPSET_VERSION = 2

#: GraphProto.
pub const GRAPH_NODE = 1
pub const GRAPH_INITIALIZER = 5
pub const GRAPH_INPUT = 11
pub const GRAPH_OUTPUT = 12
pub const GRAPH_SPARSE_INITIALIZER = 15

#: NodeProto.
pub const NODE_INPUT = 1
pub const NODE_OUTPUT = 2
pub const NODE_NAME = 3
pub const NODE_OP_TYPE = 4
pub const NODE_ATTRIBUTE = 5
pub const NODE_DOMAIN = 7

#: AttributeProto.
pub const ATTR_NAME = 1
pub const ATTR_FLOAT = 2
pub const ATTR_INT = 3
pub const ATTR_STRING = 4
pub const ATTR_TENSOR = 5
pub const ATTR_GRAPH = 6
pub const ATTR_FLOATS = 7
pub const ATTR_INTS = 8
pub const ATTR_STRINGS = 9
pub const ATTR_TENSORS = 10
pub const ATTR_GRAPHS = 11
pub const ATTR_KIND = 20
pub const ATTR_REF = 21
pub const ATTR_SPARSE = 22
pub const ATTR_SPARSES = 23

#: AttributeProto.AttributeType, for the shapes an attribute can take. The
#: seven the executor's `Attr` has a field for are named; the rest are refused
#: by number.
pub const KIND_UNDEFINED = 0
pub const KIND_FLOAT = 1
pub const KIND_INT = 2
pub const KIND_STRING = 3
pub const KIND_TENSOR = 4
pub const KIND_GRAPH = 5
pub const KIND_FLOATS = 6
pub const KIND_INTS = 7
pub const KIND_STRINGS = 8

#: TensorProto.
pub const TENSOR_DIMS = 1
pub const TENSOR_DATA_TYPE = 2
pub const TENSOR_SEGMENT = 3
pub const TENSOR_FLOAT_DATA = 4
pub const TENSOR_INT32_DATA = 5
pub const TENSOR_INT64_DATA = 7
pub const TENSOR_NAME = 8
pub const TENSOR_RAW_DATA = 9
pub const TENSOR_DOUBLE_DATA = 10
pub const TENSOR_UINT64_DATA = 11
pub const TENSOR_EXTERNAL = 13
pub const TENSOR_LOCATION = 14

#: StringStringEntryProto, which is how one entry of `external_data` is spelt.
pub const ENTRY_KEY = 1
pub const ENTRY_VALUE = 2

#: ValueInfoProto and the TypeProto chain hanging under it, which is where a
#: declared input shape lives.
pub const VALUE_NAME = 1
pub const VALUE_TYPE = 2
pub const TYPE_TENSOR = 1
pub const ELEM_SHAPE = 2
pub const SHAPE_DIM = 1
pub const DIM_VALUE = 1

#: TensorProto.DataType.
pub const DT_FLOAT = 1
pub const DT_UINT8 = 2
pub const DT_INT8 = 3
pub const DT_UINT16 = 4
pub const DT_INT16 = 5
pub const DT_INT32 = 6
pub const DT_INT64 = 7
pub const DT_STRING = 8
pub const DT_BOOL = 9
pub const DT_FLOAT16 = 10
pub const DT_DOUBLE = 11
pub const DT_UINT32 = 12
pub const DT_UINT64 = 13
pub const DT_BFLOAT16 = 16

#: TensorProto.DataLocation.
pub const LOCATION_EXTERNAL = 1

#: The opset at which `Softmax` and `LogSoftmax` stopped coercing to two
#: dimensions and started normalising along one axis.
pub const AXIS_SOFTMAX_OPSET = 13

#: `2**64`, which turns the signed reading of a `uint64` back into its
#: magnitude. Protobuf has no unsigned integer wider than `int` holds, so a
#: `uint64` above `2**63 - 1` reaches this module as the negative sharing its
#: bit pattern.
pub const TWO_TO_64 = 18446744073709551616.0
