"""Read shader subprograms and edit Unity 2019.4 shader blobs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union, cast

from ..classes import MatrixParameter, SerializedSubProgram, Shader, StructParameter, VectorParameter
from ..streams import EndianBinaryReader, EndianBinaryWriter
from .CompressionHelper import compress_lz4, decompress_lz4


@dataclass(frozen=True)
class ProgramBinding:
    name: str
    kind: int
    index: int
    sampler: int
    dimension: Optional[int] = None


@dataclass
class ShaderProgram:
    program_type: int
    keywords: List[str]
    local_keywords: Optional[List[str]]
    code: bytes
    parameters: bytes = b""
    statistics: Tuple[int, ...] = (0, 0, 0, 0)
    version: int = 201806140

    @classmethod
    def read(cls, data: bytes) -> ShaderProgram:
        reader = EndianBinaryReader(data, endian="<")
        program = cls.from_reader(reader)
        program.parameters = data[reader.Position :]
        return program

    @classmethod
    def from_reader(cls, reader: EndianBinaryReader) -> ShaderProgram:
        """Read the header and bytecode, leaving parameter data unconsumed."""
        version = reader.read_int()
        kind = reader.read_int()
        statistics = reader.read_int_array(4 if version >= 201608170 else 3)
        keywords = reader.read_string_array()
        local = reader.read_string_array() if 201806140 <= version < 202012090 else None
        code = reader.read_byte_array()
        reader.align_stream()
        return cls(kind, keywords, local, code, statistics=statistics, version=version)

    def save(self) -> bytes:
        assert len(self.statistics) == (4 if self.version >= 201608170 else 3)
        writer = EndianBinaryWriter(endian="<")
        writer.write_int(self.version)
        writer.write_int(self.program_type)
        writer.write_int_array(self.statistics)
        writer.write_string_array(self.keywords)
        if 201806140 <= self.version < 202012090:
            assert self.local_keywords is not None
            writer.write_string_array(self.local_keywords)
        writer.write_byte_array(self.code)
        writer.align_stream()
        writer.write_bytes(self.parameters)
        return writer.bytes

    def bindings(self) -> Tuple[List[Tuple[int, int]], List[ProgramBinding]]:
        if self.version != 201806140:
            raise NotImplementedError("Unsupported shader binding version: %s" % self.version)
        reader = EndianBinaryReader(self.parameters, endian="<")
        reader.read_int()
        channels = [(reader.read_int(), reader.read_int()) for _ in range(reader.read_int())]

        def fields() -> None:
            for _ in range(reader.read_int()):
                reader.read_aligned_string()
                reader.Position += 24

        for _ in range(reader.read_int()):
            reader.read_aligned_string()
            reader.read_int()
            fields()
            for _ in range(reader.read_int()):
                reader.read_aligned_string()
                reader.Position += 12
                fields()
        result = []
        for _ in range(reader.read_int()):
            name = reader.read_aligned_string()
            kind, index, sampler = reader.read_int(), reader.read_int(), reader.read_int()
            if kind not in (0, 1, 2, 4):
                raise NotImplementedError("Unsupported shader binding kind: %s" % kind)
            result.append(ProgramBinding(name, kind, index, sampler, reader.read_int() if kind == 0 else None))
        if reader.Position != len(self.parameters):
            raise ValueError("Trailing shader binding data")
        return channels, result


def _segments(values: Union[List[int], List[List[int]]], index: int) -> List[int]:
    value = values[index]
    return value if isinstance(value, list) else [value]


def _check_version(shader: Shader) -> None:
    assert shader.object_reader is not None
    if shader.object_reader.version[:2] != (2019, 4):
        raise NotImplementedError("Shader program blob I/O currently supports Unity 2019.4")


def read_programs(shader: Shader, platform: int) -> List[ShaderProgram]:
    _check_version(shader)
    assert shader.platforms is not None and shader.compressedBlob is not None
    assert shader.offsets is not None and shader.compressedLengths is not None
    assert shader.decompressedLengths is not None
    index = shader.platforms.index(platform)
    segments = [
        decompress_lz4(bytes(shader.compressedBlob[offset : offset + size]), unpacked)
        for offset, size, unpacked in zip(
            _segments(shader.offsets, index),
            _segments(shader.compressedLengths, index),
            _segments(shader.decompressedLengths, index),
        )
    ]
    reader = EndianBinaryReader(segments[0], endian="<")
    count = reader.read_int()
    result = []
    for _ in range(count):
        offset, size, segment = reader.read_u_int_array(3)
        data = segments[segment][offset : offset + size]
        if len(data) != size:
            raise ValueError("Shader program extends beyond its blob segment")
        result.append(ShaderProgram.read(data))
    return result


def append_platform(shader: Shader, platform: int, programs: Sequence[ShaderProgram]) -> None:
    _check_version(shader)
    assert shader.platforms is not None and shader.compressedBlob is not None
    assert shader.offsets is not None and shader.compressedLengths is not None
    assert shader.decompressedLengths is not None
    if platform in shader.platforms:
        raise ValueError("Shader already contains platform %s" % platform)
    records = [program.save() for program in programs]
    writer = EndianBinaryWriter(endian="<")
    writer.write_int(len(records))
    offset = 4 + len(records) * 12
    for record in records:
        writer.write_u_int_array((offset, len(record), 0))
        offset += len(record)
    blob = writer.bytes + b"".join(records)
    compressed = compress_lz4(blob)
    cast(List[List[int]], shader.offsets).append([len(shader.compressedBlob)])
    cast(List[List[int]], shader.compressedLengths).append([len(compressed)])
    cast(List[List[int]], shader.decompressedLengths).append([len(blob)])
    shader.compressedBlob.extend(compressed)
    shader.platforms.append(platform)


def serialize_parameters(metadata: SerializedSubProgram, names: Dict[int, str]) -> bytes:
    """Encode the binding records following a subprogram's bytecode."""
    writer = EndianBinaryWriter(endian="<")

    def integers(*values: Optional[int]) -> None:
        for value in values:
            assert value is not None
            writer.write_u_int(value & 0xFFFFFFFF)

    def fields(vectors: Sequence[VectorParameter], matrices: Sequence[MatrixParameter]) -> None:
        integers(len(vectors) + len(matrices))
        for parameter in [*vectors, *matrices]:
            matrix = isinstance(parameter, MatrixParameter)
            writer.write_aligned_string(names[parameter.m_NameIndex])
            integers(
                parameter.m_Type,
                parameter.m_RowCount if matrix else 1,
                4 if matrix else parameter.m_Dim,
                int(matrix),
                parameter.m_ArraySize,
                parameter.m_Index,
            )

    def group(
        vectors: Sequence[VectorParameter], matrices: Sequence[MatrixParameter], structures: Sequence[StructParameter]
    ) -> None:
        fields(vectors, matrices)
        integers(len(structures))
        for structure in structures:
            writer.write_aligned_string(names[structure.m_NameIndex])
            integers(structure.m_Index, structure.m_ArraySize, structure.m_StructSize)
            fields(structure.m_VectorMembers, structure.m_MatrixMembers)

    integers(metadata.m_Channels.m_SourceMap, len(metadata.m_Channels.m_Channels))
    for channel in metadata.m_Channels.m_Channels:
        integers(channel.source, channel.target)
    buffers = metadata.m_ConstantBuffers or []
    integers(len(buffers) + 1)
    writer.write_aligned_string("")
    integers(0)
    group(metadata.m_VectorParams or [], metadata.m_MatrixParams or [], [])
    for buffer in buffers:
        writer.write_aligned_string(names[buffer.m_NameIndex])
        integers(buffer.m_Size)
        group(buffer.m_VectorParams, buffer.m_MatrixParams, buffer.m_StructParams or [])
    bindings = metadata.m_ConstantBufferBindings or []
    textures = metadata.m_TextureParams or []
    storage = metadata.m_BufferParams or []
    samplers = metadata.m_Samplers or []
    integers(len(bindings) + len(textures) + len(storage) + len(samplers))
    for resource in bindings:
        writer.write_aligned_string(names[resource.m_NameIndex])
        integers(1, resource.m_Index, 0)
    for texture in textures:
        writer.write_aligned_string(names[texture.m_NameIndex])
        integers(0, texture.m_Index, texture.m_SamplerIndex, texture.m_Dim * 2 + int(bool(texture.m_MultiSampled)))
    for resource in storage:
        writer.write_aligned_string(names[resource.m_NameIndex])
        integers(2, resource.m_Index, 0)
    for sampler in samplers:
        writer.write_aligned_string("")
        integers(4, sampler.bindPoint, sampler.sampler)
    return writer.bytes
