"""Exercise shader record I/O against an unmodified asset supplied by the caller."""

import os
import struct
import unittest
from typing import cast

import UnityPy
from UnityPy.classes import Shader
from UnityPy.export.ShaderConverter import ShaderSubProgram
from UnityPy.files import SerializedFile
from UnityPy.helpers.ShaderProgram import ShaderProgram, append_platform, read_programs
from UnityPy.streams import EndianBinaryReader


class ShaderProgramLayoutTests(unittest.TestCase):
    def test_header_versions_and_exporter(self) -> None:
        for version, statistics, local in (
            (201509030, (11, 22, 33), None),
            (201510240, (11, 22, 33), None),
            (201608170, (11, 22, 33, 44), None),
            (201609010, (11, 22, 33, 44), None),
            (201708220, (11, 22, 33, 44), None),
            (201802150, (11, 22, 33, 44), None),
            (201806140, (11, 22, 33, 44), ["L"]),
            (202012090, (11, 22, 33, 44), None),
        ):
            with self.subTest(version=version):
                data = struct.pack("<%di" % (2 + len(statistics)), version, 1, *statistics)
                data += bytes.fromhex("01000000 01000000 4b000000")
                if local is not None:
                    data += bytes.fromhex("01000000 01000000 4c000000")
                data += bytes.fromhex("03000000 61626300")
                parameters = b"opaque parameters"
                program = ShaderProgram.read(data + parameters)
                self.assertEqual(program.version, version)
                self.assertEqual(program.program_type, 1)
                self.assertEqual(program.statistics, statistics)
                self.assertEqual(program.keywords, ["K"])
                self.assertEqual(program.local_keywords, local)
                self.assertEqual(program.code, b"abc")
                self.assertEqual(program.parameters, parameters)
                self.assertEqual(program.save(), data + parameters)
                reader = EndianBinaryReader(data + parameters, endian="<")
                exported = ShaderSubProgram(reader)
                self.assertEqual(reader.Position, len(data))
                expected = 'Keywords { "K" }\n'
                if local is not None:
                    expected += 'Local Keywords { "L" }\n'
                self.assertEqual(exported.Export(), expected + '"abc"')


@unittest.skipUnless(os.environ.get("UNITY_SHADER_ASSET"), "Set UNITY_SHADER_ASSET to a Unity 2019.4 asset")
class ShaderProgramTests(unittest.TestCase):
    def test_record_roundtrip(self) -> None:
        checked = 0
        for obj in UnityPy.load(os.environ["UNITY_SHADER_ASSET"]).objects:
            if obj.type.name != "Shader":
                continue
            shader = cast(Shader, obj.read())
            if not shader.platforms or 4 not in shader.platforms:
                continue
            for program in read_programs(shader, 4):
                self.assertEqual(ShaderProgram.read(program.save()), program)
                program.bindings()
                checked += 1
        self.assertGreater(checked, 0)

    def test_append_preserves_existing_records_and_other_objects(self) -> None:
        environment = UnityPy.load(os.environ["UNITY_SHADER_ASSET"])
        original = {obj.path_id: obj.get_raw_data() for obj in environment.objects}
        for obj in environment.objects:
            if obj.type.name != "Shader":
                continue
            shader = cast(Shader, obj.read())
            if not shader.platforms or 4 not in shader.platforms or 18 in shader.platforms:
                continue
            programs = read_programs(shader, 4)
            if not programs:
                continue
            append_platform(shader, 18, programs)
            self.assertEqual(read_programs(shader, 4), programs)
            self.assertEqual(read_programs(shader, 18), programs)
            shader.save()
            assert isinstance(environment.file, SerializedFile)
            reloaded = {item.path_id: item for item in UnityPy.load(environment.file.save()).objects}
            self.assertEqual(reloaded.keys(), original.keys())
            self.assertEqual(
                {ident for ident, data in original.items() if reloaded[ident].get_raw_data() != data}, {obj.path_id}
            )
            self.assertEqual(read_programs(cast(Shader, reloaded[obj.path_id].read()), 18), programs)
            return
        self.fail("Asset has no eligible shader")
