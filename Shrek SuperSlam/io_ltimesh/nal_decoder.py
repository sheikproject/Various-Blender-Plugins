"""Native Shrek SuperSlam song.bin animation decoder.

This module executes the game's own 32-bit NAL loader and sampler routines in a
small Unicorn x86 sandbox.  It does not start the game and does not modify the
executable or song.bin.
"""
from __future__ import annotations

import os
import sys
import struct
from dataclasses import dataclass
from typing import List, Sequence, Tuple

# The Blender add-on bundles the 64-bit Windows Unicorn host runtime under
# vendor/.  Unicorn then emulates the game's 32-bit x86 code.  Keep the DLL
# directory handle alive for Python 3.8+ and prefer this private copy over any
# unrelated Unicorn package another Blender add-on may have imported.
_DLL_DIR_HANDLE = None
if os.name == 'nt':
    _vendor = os.path.abspath(os.path.join(os.path.dirname(__file__), 'vendor'))
    _dll_dir = os.path.join(_vendor, 'unicorn', 'lib')
    _dll_path = os.path.join(_dll_dir, 'unicorn.dll')
    if not os.path.isfile(_dll_path):
        raise ImportError(f"Packaged Unicorn DLL is missing: {_dll_path}")
    if hasattr(os, 'add_dll_directory'):
        try:
            _DLL_DIR_HANDLE = os.add_dll_directory(_dll_dir)
        except OSError:
            _DLL_DIR_HANDLE = None
    if _vendor not in sys.path:
        sys.path.insert(0, _vendor)

    existing = sys.modules.get('unicorn')
    existing_file = os.path.abspath(getattr(existing, '__file__', '') or '') if existing else ''
    vendor_prefix = os.path.normcase(_vendor + os.sep)
    if existing and not os.path.normcase(existing_file).startswith(vendor_prefix):
        for module_name in tuple(sys.modules):
            if module_name == 'unicorn' or module_name.startswith('unicorn.'):
                sys.modules.pop(module_name, None)

try:
    from unicorn import Uc, UcError, UC_ARCH_X86, UC_MODE_32, UC_HOOK_CODE, UC_HOOK_MEM_INVALID
    from unicorn.x86_const import (
        UC_X86_REG_EAX, UC_X86_REG_EBP, UC_X86_REG_ECX,
        UC_X86_REG_EIP, UC_X86_REG_ESP,
    )
except Exception as exc:  # pragma: no cover - Blender displays this to user
    raise ImportError("The bundled Unicorn x86 runtime could not be loaded") from exc


class NativeAnimationError(RuntimeError):
    pass


@dataclass(frozen=True)
class NativeAnimation:
    name: str
    machine_index: int
    fps: float
    duration: float
    frame_count: int
    bone_count: int
    # frames[frame][bone] is a row-major game 4x4 matrix, with translation in row 3.
    frames: Tuple[Tuple[Tuple[float, ...], ...], ...]


_U32 = struct.Struct('<I')
_F32 = struct.Struct('<f')
_M16 = struct.Struct('<16f')


def _u32(data: bytes, offset: int) -> int:
    return _U32.unpack_from(data, offset)[0]


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _engine_hash(text: str) -> int:
    value = 0
    for char in text.encode('ascii', 'ignore'):
        if 65 <= char <= 90:
            char += 32
        value = ((value << 5) | (value >> 27)) & 0xFFFFFFFF
        value ^= char
    return value


def _read_c_string(read_func, address: int, limit: int = 255) -> str:
    raw = bytearray()
    for index in range(limit):
        value = read_func(address + index, 1)[0]
        if value == 0:
            break
        raw.append(value)
    return raw.decode('ascii', 'ignore')


class _Sandbox:
    IMAGE_BASE = 0x00400000
    STACK_BASE = 0x0F000000
    STACK_SIZE = 0x00200000
    HEAP_BASE = 0x10000000
    HEAP_SIZE = 0x10000000
    SENTINEL = STACK_BASE + STACK_SIZE - 0x1000

    # Functions from the supplied retail Shrek SuperSlam PC executable.
    FN_ALLOC = 0x00530720
    FN_FREE = 0x00530750
    FN_NOOP = 0x005307C0
    FN_THREAD_CHECK = 0x0062DDC9
    FN_KEY_CTOR = 0x00410B30
    FN_SNPRINTF = 0x0062DD10
    FN_NAL_INIT = 0x00530B10
    FN_BIN_FILE_LOAD = 0x0040A6B0
    FN_BIN_LOAD = 0x00410DF0
    FN_SONG_INIT = 0x00429DE0
    FN_SAMPLER_NEW = 0x00428790
    FN_CONTEXT_NEW = 0x0053A780
    FN_SAMPLE_CONTEXT = 0x0053ACF0
    FN_BUILD_MATRICES = 0x0053B340

    def __init__(self, executable_path: str, song_path: str):
        self.executable_path = os.fspath(executable_path)
        self.song_path = os.fspath(song_path)
        self.exe_data = open(self.executable_path, 'rb').read()
        self.song_data = open(self.song_path, 'rb').read()
        self._validate_executable()

        self.uc = Uc(UC_ARCH_X86, UC_MODE_32)
        self.uc.mem_map(0, 0x1000)  # fs:[0] exception-chain prologues
        self.uc.mem_write(0, b'\0' * 0x1000)
        self._map_pe_image()
        self.uc.mem_map(self.STACK_BASE, self.STACK_SIZE)
        self.uc.mem_map(self.HEAP_BASE, self.HEAP_SIZE)
        self.uc.mem_write(self.SENTINEL, b'\x90')
        self.heap_cursor = self.HEAP_BASE + 0x1000
        self._hooks = {}
        self._last_error = None
        self._install_hooks()
        # Hook only the small set of imported runtime functions. A global code
        # hook makes every emulated x86 instruction cross into Python and turns
        # a 34-frame clip into a geological event.
        for hook_address in tuple(self._hooks):
            self.uc.hook_add(UC_HOOK_CODE, self._code_hook, begin=hook_address, end=hook_address)
        self.uc.hook_add(UC_HOOK_CODE, self._code_hook, begin=self.SENTINEL, end=self.SENTINEL)
        self.uc.hook_add(UC_HOOK_MEM_INVALID, self._invalid_hook)
        self._install_nal_registry()

    def _validate_executable(self) -> None:
        data = self.exe_data
        if len(data) < 0x1000 or data[:2] != b'MZ':
            raise NativeAnimationError('The selected file is not a valid Windows executable')
        pe_off = _u32(data, 0x3C)
        if pe_off + 0x100 > len(data) or data[pe_off:pe_off + 4] != b'PE\0\0':
            raise NativeAnimationError('The selected file has no valid PE header')
        opt = pe_off + 24
        if struct.unpack_from('<H', data, opt)[0] != 0x10B:
            raise NativeAnimationError('The selected executable is not the required 32-bit build')
        image_base = _u32(data, opt + 28)
        if image_base != self.IMAGE_BASE:
            raise NativeAnimationError(f'Unsupported executable image base 0x{image_base:X}')

        # Verify several stable opcodes at the exact functions used below.
        signatures = {
            0x00410DF0: b'\xa1\x68\xbc\x6f\x00',
            0x00530B10: b'\x53',
            0x0053A780: b'\x8b\x54\x24\x04',
            0x0053ACF0: b'\x83\xec\x60',
            0x0053B340: b'\x55\x8b\xec\x83\xe4\xf0',
        }
        for address, expected in signatures.items():
            file_offset = self._va_to_file_offset(address)
            if file_offset is None or data[file_offset:file_offset + len(expected)] != expected:
                raise NativeAnimationError(
                    'This Shrek.exe build does not match the supported LTIM/NAL functions'
                )

    def _pe_layout(self):
        data = self.exe_data
        pe_off = _u32(data, 0x3C)
        file_header = pe_off + 4
        section_count = struct.unpack_from('<H', data, file_header + 2)[0]
        optional_size = struct.unpack_from('<H', data, file_header + 16)[0]
        optional = file_header + 20
        size_image = _u32(data, optional + 56)
        size_headers = _u32(data, optional + 60)
        section_table = optional + optional_size
        sections = []
        for index in range(section_count):
            off = section_table + index * 40
            virtual_size = _u32(data, off + 8)
            virtual_address = _u32(data, off + 12)
            raw_size = _u32(data, off + 16)
            raw_offset = _u32(data, off + 20)
            sections.append((virtual_address, virtual_size, raw_offset, raw_size))
        return size_image, size_headers, sections

    def _va_to_file_offset(self, address: int):
        rva = address - self.IMAGE_BASE
        _, size_headers, sections = self._pe_layout()
        if 0 <= rva < size_headers:
            return rva
        for va, virtual_size, raw_offset, raw_size in sections:
            if va <= rva < va + max(virtual_size, raw_size):
                delta = rva - va
                if delta < raw_size:
                    return raw_offset + delta
                return None
        return None

    def _map_pe_image(self) -> None:
        size_image, size_headers, sections = self._pe_layout()
        self.uc.mem_map(self.IMAGE_BASE, _align(size_image, 0x1000))
        self.uc.mem_write(self.IMAGE_BASE, self.exe_data[:min(size_headers, len(self.exe_data))])
        for va, _virtual_size, raw_offset, raw_size in sections:
            if raw_size <= 0 or raw_offset >= len(self.exe_data):
                continue
            payload = self.exe_data[raw_offset:min(raw_offset + raw_size, len(self.exe_data))]
            if payload:
                self.uc.mem_write(self.IMAGE_BASE + va, payload)

    def read(self, address: int, size: int) -> bytes:
        return bytes(self.uc.mem_read(address, size))

    def read_u32(self, address: int) -> int:
        return _u32(self.read(address, 4), 0)

    def write_u32(self, address: int, value: int) -> None:
        self.uc.mem_write(address, _U32.pack(value & 0xFFFFFFFF))

    def alloc(self, size: int, alignment: int = 16, zero: bool = True) -> int:
        if size < 0 or size > self.HEAP_SIZE:
            raise NativeAnimationError(f'Game allocator requested invalid size 0x{size & 0xFFFFFFFF:X}')
        alignment = max(1, min(int(alignment or 1), 0x10000))
        self.heap_cursor = _align(self.heap_cursor, alignment)
        address = self.heap_cursor
        self.heap_cursor += max(int(size), 1)
        if self.heap_cursor >= self.HEAP_BASE + self.HEAP_SIZE:
            raise NativeAnimationError('The NAL decode sandbox ran out of memory')
        if zero and size:
            self.uc.mem_write(address, b'\0' * size)
        return address

    def _return_from_hook(self, clean: int = 0, eax: int | None = None) -> None:
        esp = self.uc.reg_read(UC_X86_REG_ESP)
        return_address = self.read_u32(esp)
        self.uc.reg_write(UC_X86_REG_ESP, esp + 4 + clean)
        if eax is not None:
            self.uc.reg_write(UC_X86_REG_EAX, eax & 0xFFFFFFFF)
        self.uc.reg_write(UC_X86_REG_EIP, return_address)

    def _hook_alloc(self):
        esp = self.uc.reg_read(UC_X86_REG_ESP)
        size = self.read_u32(esp + 4)
        alignment = self.read_u32(esp + 8)
        address = self.alloc(size, alignment, True)
        self._return_from_hook(0, address)

    def _hook_free(self):
        self._return_from_hook(0, 0)

    def _hook_noop(self):
        self._return_from_hook(0, 0)

    def _hook_thread_check(self):
        self._return_from_hook(0, 1)

    def _hook_key_ctor(self):
        this = self.uc.reg_read(UC_X86_REG_ECX)
        esp = self.uc.reg_read(UC_X86_REG_ESP)
        source = self.read_u32(esp + 4)
        name = _read_c_string(self.read, source)
        lower = name.lower().encode('ascii', 'ignore')[:27]
        self.uc.mem_write(this, b'\0' * 0x20)
        self.write_u32(this, _engine_hash(name))
        self.uc.mem_write(this + 4, lower + b'\0')
        self._return_from_hook(4, this)

    def _hook_snprintf(self):
        esp = self.uc.reg_read(UC_X86_REG_ESP)
        destination = self.read_u32(esp + 4)
        size = self.read_u32(esp + 8)
        text = b'anim.xbsanim\0'
        if size:
            self.uc.mem_write(destination, text[:max(1, size)])
        self._return_from_hook(0, len(text) - 1)

    def _hook_bin_file_load(self):
        address = self.alloc(len(self.song_data), 16, False)
        self.uc.mem_write(address, self.song_data)
        self._return_from_hook(0, address)

    def _install_hooks(self) -> None:
        self._hooks.update({
            self.FN_ALLOC: self._hook_alloc,
            self.FN_FREE: self._hook_free,
            self.FN_NOOP: self._hook_noop,
            self.FN_THREAD_CHECK: self._hook_thread_check,
            self.FN_KEY_CTOR: self._hook_key_ctor,
            self.FN_SNPRINTF: self._hook_snprintf,
            self.FN_BIN_FILE_LOAD: self._hook_bin_file_load,
        })

    def _install_nal_registry(self) -> None:
        # The game normally links these nodes through static C++ initializers.
        previous = 0
        generic = 0x00739128
        self.uc.mem_write(generic, b'\0' * 0x34)
        self.write_u32(generic, 0x00678DC8)
        self.write_u32(generic + 4, previous)
        self.write_u32(generic + 8, _engine_hash('generic'))
        self.uc.mem_write(generic + 12, b'generic\0')
        self.write_u32(generic + 0x28, 0x00678E98)
        self.write_u32(generic + 0x2C, 0x00678E60)
        previous = generic
        # 23 codec registration nodes, including NAL_EntropyScaleFloat3.
        for node in range(0x006CDB34, 0x006CDCEC + 1, 0x14):
            self.write_u32(node + 4, previous)
            previous = node
        self.write_u32(0x0075B9B4, previous)

    def _code_hook(self, _uc, address, _size, _user_data):
        if address == self.SENTINEL:
            self.uc.emu_stop()
            return
        handler = self._hooks.get(address)
        if handler is None:
            return
        try:
            handler()
        except Exception as exc:
            self._last_error = exc
            self.uc.emu_stop()

    def _invalid_hook(self, _uc, access, address, size, value, _user_data):
        self._last_error = NativeAnimationError(
            f'Game sampler accessed unmapped memory at 0x{address:08X} '
            f'(EIP 0x{self.uc.reg_read(UC_X86_REG_EIP):08X})'
        )
        return False

    def call(self, address: int, args: Sequence[int] = (), ecx: int = 0,
             max_instructions: int = 500_000_000) -> int:
        esp = self.STACK_BASE + self.STACK_SIZE - 0x2000
        for argument in reversed(tuple(args)):
            esp -= 4
            self.write_u32(esp, int(argument))
        esp -= 4
        self.write_u32(esp, self.SENTINEL)
        self.uc.reg_write(UC_X86_REG_ESP, esp)
        self.uc.reg_write(UC_X86_REG_EBP, 0)
        self.uc.reg_write(UC_X86_REG_ECX, int(ecx))
        self.uc.reg_write(UC_X86_REG_EIP, address)
        self._last_error = None
        try:
            self.uc.emu_start(address, self.SENTINEL + 1, count=max_instructions)
        except UcError as exc:
            if self._last_error:
                raise NativeAnimationError(str(self._last_error)) from self._last_error
            raise NativeAnimationError(
                f'Game animation function failed at 0x{self.uc.reg_read(UC_X86_REG_EIP):08X}: {exc}'
            ) from exc
        if self._last_error:
            raise NativeAnimationError(str(self._last_error)) from self._last_error
        return self.uc.reg_read(UC_X86_REG_EAX)

    def initialize_song(self):
        self.call(self.FN_NAL_INIT, (0,), max_instructions=20_000_000)
        path = self.alloc(32, 4, True)
        self.uc.mem_write(path, b'song.bin\0')
        root = self.call(self.FN_BIN_LOAD, (path, 0), max_instructions=100_000_000)
        if not root:
            raise NativeAnimationError('The game BIN loader rejected song.bin')
        self.call(self.FN_SONG_INIT, (), ecx=root, max_instructions=500_000_000)
        skeleton = self.read_u32(root + 0x30)
        machine_table = self.read_u32(root + 0x20)
        machine_count = self.read_u32(root + 0x24)
        if not skeleton or not machine_table or machine_count <= 0:
            raise NativeAnimationError('song.bin did not create its native NAL resources')
        return root, skeleton, machine_table, machine_count

    def decode(self, machine_index: int, fps: float, duration: float,
               frame_count: int, expected_name: str = '') -> NativeAnimation:
        _root, skeleton, table, count = self.initialize_song()
        if machine_index < 0 or machine_index >= count:
            raise NativeAnimationError(
                f'Animation index {machine_index} is outside the game machine table ({count})'
            )
        runtime = self.read_u32(table + machine_index * 12 + 8)
        if not runtime:
            raise NativeAnimationError('The selected native animation failed to initialize')
        runtime_name = _read_c_string(self.read, runtime + 12, 28)
        if expected_name and runtime_name.casefold() != expected_name.casefold():
            raise NativeAnimationError(
                f'Native animation mismatch: expected {expected_name}, got {runtime_name or "unnamed"}'
            )

        bone_count = self.read_u32(skeleton + 0x60)
        if bone_count <= 0 or bone_count > 4096:
            raise NativeAnimationError(f'Implausible native skeleton size: {bone_count}')
        runtime_duration = struct.unpack('<f', self.read(runtime + 0x38, 4))[0]
        runtime_fps = struct.unpack('<f', self.read(runtime + 0x40, 4))[0]
        runtime_frames = self.read_u32(runtime + 0x44)
        if runtime_fps > 0.001:
            fps = runtime_fps
        if runtime_duration > 0.0:
            duration = runtime_duration
        if runtime_frames > 0:
            frame_count = runtime_frames
        fps = float(fps if fps > 0.001 else 30.0)
        frame_count = int(frame_count if frame_count > 0 else max(1, round(duration * fps) + 1))

        sampler = self.call(self.FN_SAMPLER_NEW, (skeleton,), ecx=runtime,
                            max_instructions=100_000_000)
        if not sampler:
            raise NativeAnimationError('The game could not create an animation sampler')
        context = self.alloc(0x20, 16, True)
        self.call(self.FN_CONTEXT_NEW, (skeleton,), ecx=context,
                  max_instructions=100_000_000)
        output = self.alloc(bone_count * 0x40, 16, True)

        decoded_frames: List[Tuple[Tuple[float, ...], ...]] = []
        # Shrek.exe does not pass seconds to 0x0053ACF0.  Its only retail
        # caller (0x00424E00) multiplies engine ticks by the sampler's
        # reciprocal duration, producing a normalized clip position in [0, 1].
        # Feeding raw seconds made every clip longer than one second reach or
        # wrap its endpoint far too early.
        safe_duration = float(duration) if duration > 1.0e-8 else 0.0
        denominator = max(1, frame_count - 1)
        for frame in range(frame_count):
            if safe_duration > 0.0:
                time_seconds = min(safe_duration, frame / fps)
                normalized_time = min(1.0, max(0.0, time_seconds / safe_duration))
            else:
                normalized_time = frame / denominator
            time_bits = _u32(struct.pack('<f', normalized_time), 0)
            # Sampling one absolute position at a time is intentional.  The two
            # float arguments are the previous/current range used for events;
            # equal values request the exact pose without replaying event spans.
            self.call(self.FN_SAMPLE_CONTEXT,
                      (time_bits, time_bits, context, context), ecx=sampler,
                      max_instructions=500_000_000)
            self.call(self.FN_BUILD_MATRICES, (context, output), ecx=skeleton,
                      max_instructions=500_000_000)
            raw = self.read(output, bone_count * 0x40)
            bones = tuple(_M16.unpack_from(raw, bone * 0x40) for bone in range(bone_count))
            decoded_frames.append(bones)

        return NativeAnimation(
            name=runtime_name or expected_name or f'animation_{machine_index:03d}',
            machine_index=int(machine_index), fps=fps, duration=float(duration),
            frame_count=frame_count, bone_count=bone_count,
            frames=tuple(decoded_frames),
        )


def decode_native_animation(executable_path: str, song_path: str,
                            machine_index: int, fps: float = 30.0,
                            duration: float = 0.0, frame_count: int = 0,
                            expected_name: str = '') -> NativeAnimation:
    sandbox = _Sandbox(executable_path, song_path)
    return sandbox.decode(machine_index, fps, duration, frame_count, expected_name)
