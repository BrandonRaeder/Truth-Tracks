"""MISB KLV for TruthTracks track products (STANAG 4609 motion-imagery metadata).

Implements, from publicly available material (see docs/TRACK_OUTPUTS_V1.md, "Sources"):
  * SMPTE 336 KLV with BER short/long lengths and BER-OID tags,
  * MISB ST 1201 IMAPB floating-point mapping (incl. the "above maximum" special value),
  * MISB ST 0601 UAS Datalink Local Set (fixed-point tags + checksum, version 17 tag set),
  * MISB ST 0102 Security Metadata Local Set (nested in ST 0601 tag 48),
  * MISB ST 0903 VMTI Local Set (version 5 tags; VTarget packs with VTracker sets, nested in ST 0601 tag 74
    and/or standalone with the VMTI universal key),
  * an MPEG-2 transport stream remuxer that adds a synchronous-style KLV elementary stream (stream_type 0x06,
    registration descriptor 'KLVA', private_stream_1 PES with PTS) beside the H.264 stream ffmpeg writes,
  * a decoder for all of the above and a TS demuxer, used by the round-trip validator.

Every encoder has a decoder here; validate_klv_file() / validate_ts() re-decode the bytes and compare against the
values that were written (quantisation tolerances from the field definitions).
"""
from __future__ import annotations

import math
import struct
import uuid as uuidlib

UL_0601 = bytes.fromhex('060E2B34020B01010E01030101000000')
UL_0903 = bytes.fromhex('060E2B34020B01010E01030306000000')
ST0601_VERSION = 17
ST0903_VERSION = 5
ST0102_VERSION = 12


# ----------------------------------------------------------------------------------------------- primitives
def ber_length(n: int) -> bytes:
    if n < 128:
        return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, 'big')
    return bytes([0x80 | len(b)]) + b


def read_ber_length(buf: bytes, i: int):
    first = buf[i]
    if first < 128:
        return first, i + 1
    k = first & 0x7F
    return int.from_bytes(buf[i + 1:i + 1 + k], 'big'), i + 1 + k


def ber_oid(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def read_ber_oid(buf: bytes, i: int):
    v = 0
    while True:
        b = buf[i]
        i += 1
        v = (v << 7) | (b & 0x7F)
        if not b & 0x80:
            return v, i


def uint_bytes(v: int, n: int | None = None) -> bytes:
    """Unsigned big-endian; n=None gives the minimal variable length (>= 1 byte)."""
    if n is None:
        n = max(1, (int(v).bit_length() + 7) // 8)
    return int(v).to_bytes(n, 'big')


class Imapb:
    """MISB ST 1201 IMAPB(a, b, L) forward/reverse mapping."""

    def __init__(self, a: float, b: float, length: int):
        self.a, self.b, self.L = float(a), float(b), int(length)
        b_pow = math.ceil(math.log2(self.b - self.a))
        d_pow = 8 * self.L - 1
        self.sF = 2.0 ** (d_pow - b_pow)
        self.sR = 2.0 ** (b_pow - d_pow)
        self.z = self.sF * self.a - math.floor(self.sF * self.a) if (self.a < 0 < self.b) else 0.0
        self.precision = self.sR

    def encode(self, x: float) -> bytes:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return bytes([0xD0]) + bytes(self.L - 1)  # positive quiet NaN
        if x > self.b:
            return bytes([0xE1]) + bytes(self.L - 1)  # MISB defined: above maximum
        if x < self.a:
            return bytes([0xE0]) + bytes(self.L - 1)  # MISB defined: below minimum
        y = math.floor(self.sF * (x - self.a) + self.z)
        return int(y).to_bytes(self.L, 'big')

    def decode(self, data: bytes):
        y = int.from_bytes(data, 'big')
        if data[0] & 0x80 and y != 1 << (8 * len(data) - 1):  # ST 1201 special values: reported, not mapped
            return {0xE0: 'below_min', 0xE1: 'above_max'}.get(data[0], 'special')
        return self.sR * (y - self.z) + self.a


def checksum16(packet: bytes) -> int:
    """ST 0601 / ST 0903 running 16-bit sum over the packet up to and including the checksum tag+length."""
    s = 0
    for i, byte in enumerate(packet):
        s += byte << (8 * ((i + 1) % 2))
    return s & 0xFFFF


def local_set(items) -> bytes:
    out = bytearray()
    for tag, value in items:
        out += ber_oid(tag) + ber_length(len(value)) + value
    return bytes(out)


def parse_local_set(buf: bytes):
    items, i = [], 0
    while i < len(buf):
        tag, i = read_ber_oid(buf, i)
        n, i = read_ber_length(buf, i)
        items.append((tag, buf[i:i + n]))
        i += n
    if i != len(buf):
        raise ValueError('local set overrun')
    return items


def frame_packet(ul: bytes, items) -> bytes:
    """Universal key + BER length + local set, with the checksum (tag 1) as the last item."""
    body = local_set(items) + b'\x01\x02'
    total = len(body) + 2
    head = ul + ber_length(total)
    cs = checksum16(head + body)
    return head + body + cs.to_bytes(2, 'big')


def split_packets(data: bytes):
    """Split a byte stream of concatenated KLV packets (16-byte keys)."""
    i, out = 0, []
    while i < len(data):
        if i + 17 > len(data):
            raise ValueError('truncated KLV at %d' % i)
        key = data[i:i + 16]
        n, j = read_ber_length(data, i + 16)
        out.append((key, data[i:j + n], data[j:j + n]))
        i = j + n
    return out


# ------------------------------------------------------------------------------------------- fixed-point codecs
def _s(v, rng, nbytes):  # signed symmetric mapping, error indicator = most negative value
    full = 2 ** (8 * nbytes - 1) - 1
    if v is None:
        return (-(full + 1)).to_bytes(nbytes, 'big', signed=True)
    v = max(-rng, min(rng, v))
    return int(round(v / rng * full)).to_bytes(nbytes, 'big', signed=True)


def _sd(b, rng):
    full = 2 ** (8 * len(b) - 1) - 1
    i = int.from_bytes(b, 'big', signed=True)
    return None if i == -(full + 1) else i / full * rng


def _u(v, lo, hi, nbytes):
    full = 2 ** (8 * nbytes) - 1
    v = max(lo, min(hi, v))
    return int(round((v - lo) / (hi - lo) * full)).to_bytes(nbytes, 'big')


def _ud(b, lo, hi):
    return lo + int.from_bytes(b, 'big') / (2 ** (8 * len(b)) - 1) * (hi - lo)


def _str(s):
    return s.encode('utf-8')


# ST 0601 tag -> (name, encoder(value)->bytes, decoder(bytes)->value, tolerance)
def _ang360_32(v):
    return _u(v % 360.0, 0, 360, 4)


F0601 = {
    2: ('precision_time_stamp_us', lambda v: uint_bytes(v, 8), lambda b: int.from_bytes(b, 'big'), 0),
    3: ('mission_id', _str, lambda b: b.decode(), None),
    4: ('platform_tail_number', _str, lambda b: b.decode(), None),
    5: ('platform_heading_deg', lambda v: _u(v % 360.0, 0, 360, 2), lambda b: _ud(b, 0, 360), 360 / 65535),
    6: ('platform_pitch_deg', lambda v: _s(v, 20, 2), lambda b: _sd(b, 20), 40 / 65534),
    7: ('platform_roll_deg', lambda v: _s(v, 50, 2), lambda b: _sd(b, 50), 100 / 65534),
    10: ('platform_designation', _str, lambda b: b.decode(), None),
    11: ('image_source_sensor', _str, lambda b: b.decode(), None),
    12: ('image_coordinate_system', _str, lambda b: b.decode(), None),
    13: ('sensor_latitude_deg', lambda v: _s(v, 90, 4), lambda b: _sd(b, 90), 1e-7),
    14: ('sensor_longitude_deg', lambda v: _s(v, 180, 4), lambda b: _sd(b, 180), 1e-7),
    15: ('sensor_true_altitude_m', lambda v: _u(v, -900, 19000, 2), lambda b: _ud(b, -900, 19000), 0.31),
    16: ('sensor_hfov_deg', lambda v: _u(v, 0, 180, 2), lambda b: _ud(b, 0, 180), 0.003),
    17: ('sensor_vfov_deg', lambda v: _u(v, 0, 180, 2), lambda b: _ud(b, 0, 180), 0.003),
    18: ('sensor_rel_azimuth_deg', _ang360_32, lambda b: _ud(b, 0, 360), 1e-7),
    19: ('sensor_rel_elevation_deg', lambda v: _s(v, 180, 4), lambda b: _sd(b, 180), 1e-7),
    20: ('sensor_rel_roll_deg', _ang360_32, lambda b: _ud(b, 0, 360), 1e-7),
    21: ('slant_range_m', lambda v: _u(v, 0, 5e6, 4), lambda b: _ud(b, 0, 5e6), 0.0013),
    22: ('target_width_m', lambda v: _u(v, 0, 10000, 2), lambda b: _ud(b, 0, 10000), 0.16),
    23: ('frame_center_latitude_deg', lambda v: _s(v, 90, 4), lambda b: _sd(b, 90), 1e-7),
    24: ('frame_center_longitude_deg', lambda v: _s(v, 180, 4), lambda b: _sd(b, 180), 1e-7),
    25: ('frame_center_elevation_m', lambda v: _u(v, -900, 19000, 2), lambda b: _ud(b, -900, 19000), 0.31),
    56: ('platform_ground_speed_mps', lambda v: uint_bytes(int(round(max(0, min(255, v)))), 1), lambda b: b[0], 0.51),
    57: ('ground_range_m', lambda v: _u(v, 0, 5e6, 4), lambda b: _ud(b, 0, 5e6), 0.0013),
    59: ('platform_call_sign', _str, lambda b: b.decode(), None),
    63: ('sensor_fov_name', lambda v: uint_bytes(v, 1), lambda b: b[0], 0),
    65: ('uas_ls_version', lambda v: uint_bytes(v, 1), lambda b: b[0], 0),
    75: ('sensor_ellipsoid_height_m', lambda v: _u(v, -900, 19000, 2), lambda b: _ud(b, -900, 19000), 0.31),
    77: ('operational_mode', lambda v: uint_bytes(v, 1), lambda b: b[0], 0),
    78: ('frame_center_hae_m', lambda v: _u(v, -900, 19000, 2), lambda b: _ud(b, -900, 19000), 0.31),
    79: ('sensor_north_velocity_mps', lambda v: _s(v, 327, 2), lambda b: _sd(b, 327), 0.011),
    80: ('sensor_east_velocity_mps', lambda v: _s(v, 327, 2), lambda b: _sd(b, 327), 0.011),
    90: ('platform_pitch_full_deg', lambda v: _s(v, 90, 4), lambda b: _sd(b, 90), 1e-7),
    91: ('platform_roll_full_deg', lambda v: _s(v, 180, 4), lambda b: _sd(b, 180), 1e-7),
    104: ('sensor_ellipsoid_height_ext_m', lambda v: Imapb(-900, 40000, 3).encode(v),
          lambda b: Imapb(-900, 40000, len(b)).decode(b), 0.01),
}
for _k in range(82, 90):  # corner latitude/longitude points 1..4 (full)
    if _k % 2 == 0:
        F0601[_k] = ('corner_lat_pt%d_deg' % ((_k - 80) // 2), lambda v: _s(v, 90, 4), lambda b: _sd(b, 90), 1e-7)
    else:
        F0601[_k] = ('corner_lon_pt%d_deg' % ((_k - 81) // 2), lambda v: _s(v, 180, 4), lambda b: _sd(b, 180), 1e-7)
NAME0601 = {v[0]: k for k, v in F0601.items()}

# ST 0601 tag 121 / 128: wavelengths. ST 0601 default table ids 1..6 (VIS, IR, NIR, MIR, LIR, FIR); ids >= 21 are
# user-defined in the Wavelengths List (tag 128): id, min nm, max nm (IMAPB(0, 1e9, 4)), name.
WL_IMAP = Imapb(0.0, 1e9, 4)


def encode_wavelengths_list(bands):
    out = bytearray()
    for b in bands:
        pack = ber_oid(b['id']) + WL_IMAP.encode(b['min_nm']) + WL_IMAP.encode(b['max_nm']) + b['name'].encode()
        out += ber_length(len(pack)) + pack
    return bytes(out)


def decode_wavelengths_list(data):
    i, out = 0, []
    while i < len(data):
        n, i = read_ber_length(data, i)
        pack = data[i:i + n]
        i += n
        wid, j = read_ber_oid(pack, 0)
        out.append({'id': wid, 'min_nm': WL_IMAP.decode(pack[j:j + 4]), 'max_nm': WL_IMAP.decode(pack[j + 4:j + 8]),
                    'name': pack[j + 8:].decode()})
    return out


def encode_active_wavelengths(ids):
    return b''.join(ber_oid(i) for i in ids)


def decode_active_wavelengths(data):
    i, out = 0, []
    while i < len(data):
        v, i = read_ber_oid(data, i)
        out.append(v)
    return out


# ------------------------------------------------------------------------------------------------- ST 0102
def encode_security(sec):
    """ST 0102 local set as nested in ST 0601 tag 48 (no key, no checksum)."""
    items = [(1, uint_bytes(sec.get('classification_code', 1), 1)),
             (2, uint_bytes(sec.get('country_coding_method', 1), 1)),
             (3, sec.get('classifying_country', '//XX').encode()),
             (12, uint_bytes(sec.get('object_country_coding_method', 1), 1)),
             (13, sec.get('object_country_codes', 'XX').encode('utf-16-be')),
             (22, uint_bytes(ST0102_VERSION, 2))]
    if sec.get('comments'):
        items.insert(5, (14, sec['comments'].encode()))
    return local_set(items)


def decode_security(data):
    d = {}
    for tag, v in parse_local_set(data):
        if tag in (1, 2, 12):
            d[{1: 'classification_code', 2: 'country_coding_method', 12: 'object_country_coding_method'}[tag]] = v[0]
        elif tag == 3:
            d['classifying_country'] = v.decode()
        elif tag == 13:
            d['object_country_codes'] = v.decode('utf-16-be')
        elif tag == 14:
            d['comments'] = v.decode()
        elif tag == 22:
            d['version'] = int.from_bytes(v, 'big')
    return d


# ------------------------------------------------------------------------------------------------- ST 0903
LAT4, LON4, HAE2 = Imapb(-90, 90, 4), Imapb(-180, 180, 4), Imapb(-900, 19000, 2)
SIG2, RHO2 = Imapb(0, 650, 2), Imapb(-1, 1, 2)
VEL2, FOV2 = Imapb(-900, 900, 2), Imapb(0, 180, 2)


def _location_pack(loc):
    b = LAT4.encode(loc['lat']) + LON4.encode(loc['lon']) + HAE2.encode(loc['hae'])
    if loc.get('sig') is not None:
        b += b''.join(SIG2.encode(s) for s in loc['sig'])
        if loc.get('rho') is not None:
            b += b''.join(RHO2.encode(r) for r in loc['rho'])
    return b


def _location_unpack(b):
    d = {'lat': LAT4.decode(b[0:4]), 'lon': LON4.decode(b[4:8]), 'hae': HAE2.decode(b[8:10])}
    if len(b) >= 16:
        d['sig'] = [SIG2.decode(b[10 + 2 * k:12 + 2 * k]) for k in range(3)]
    if len(b) >= 22:
        d['rho'] = [RHO2.decode(b[16 + 2 * k:18 + 2 * k]) for k in range(3)]
    return d


def _velocity_pack(v):
    b = b''.join(VEL2.encode(x) for x in v['enu'])
    if v.get('sig') is not None:
        b += b''.join(SIG2.encode(s) for s in v['sig'])
    return b


def _velocity_unpack(b):
    d = {'enu': [VEL2.decode(b[2 * k:2 * k + 2]) for k in range(3)]}
    if len(b) >= 12:
        d['sig'] = [SIG2.decode(b[6 + 2 * k:8 + 2 * k]) for k in range(3)]
    return d


def pixel_number(row, col, width):
    """ST 0903: pixel number = (row - 1) * width + column, 1-based row/column."""
    return int(row) * int(width) + int(col) + 1


def encode_vtracker(t):
    items = [(1, uuidlib.UUID(t['uuid']).bytes), (2, uint_bytes(t['status'], 1))]
    if t.get('start_us') is not None:
        items.append((3, uint_bytes(t['start_us'], 8)))
    if t.get('end_us') is not None:
        items.append((4, uint_bytes(t['end_us'], 8)))
    if t.get('confidence') is not None:
        items.append((7, uint_bytes(int(t['confidence']), 1)))
    if t.get('num_points') is not None:
        items.append((8, uint_bytes(t['num_points'])))
    if t.get('velocity') is not None:
        items.append((10, _velocity_pack(t['velocity'])))
    return local_set(items)


def decode_vtracker(data):
    d = {}
    for tag, v in parse_local_set(data):
        if tag == 1:
            d['uuid'] = str(uuidlib.UUID(bytes=v))
        elif tag == 2:
            d['status'] = v[0]
        elif tag == 3:
            d['start_us'] = int.from_bytes(v, 'big')
        elif tag == 4:
            d['end_us'] = int.from_bytes(v, 'big')
        elif tag == 7:
            d['confidence'] = v[0]
        elif tag == 8:
            d['num_points'] = int.from_bytes(v, 'big')
        elif tag == 10:
            d['velocity'] = _velocity_unpack(v)
    return d


def encode_vtarget(t, width):
    """One VTarget pack: BER-OID target id + local set (tags 1-5, 17, 19, 20, 104)."""
    x0, y0, x1, y1 = t['box']  # inclusive pixel coordinates (0-based)
    cx, cy = t['centroid']
    items = [(1, uint_bytes(pixel_number(cy, cx, width))),
             (2, uint_bytes(pixel_number(y0, x0, width))),
             (3, uint_bytes(pixel_number(y1, x1, width))),
             (4, uint_bytes(int(t.get('priority', 1)), 1)),
             (5, uint_bytes(int(t.get('confidence', 100)), 1))]
    if t.get('history') is not None:
        items.append((6, uint_bytes(min(65535, int(t['history'])))))
    if t.get('percent_pixels') is not None:
        items.append((7, uint_bytes(max(1, min(100, int(round(t['percent_pixels'])))), 1)))
    if t.get('location') is not None:
        items.append((17, _location_pack(t['location'])))
    items.append((19, uint_bytes(int(cy) + 1)))
    items.append((20, uint_bytes(int(cx) + 1)))
    if t.get('tracker') is not None:
        items.append((104, encode_vtracker(t['tracker'])))
    body = local_set(items)
    return ber_oid(int(t['target_id'])) + body


def decode_vtarget(data, width):
    tid, i = read_ber_oid(data, 0)
    d = {'target_id': tid}
    for tag, v in parse_local_set(data[i:]):
        n = int.from_bytes(v, 'big')
        if tag in (1, 2, 3):
            r, c = divmod(n - 1, width)
            d[{1: 'centroid_rc', 2: 'top_left_rc', 3: 'bottom_right_rc'}[tag]] = (r, c)
        elif tag == 4:
            d['priority'] = n
        elif tag == 5:
            d['confidence'] = n
        elif tag == 6:
            d['history'] = n
        elif tag == 7:
            d['percent_pixels'] = n
        elif tag == 17:
            d['location'] = _location_unpack(v)
        elif tag == 19:
            d['centroid_row'] = n
        elif tag == 20:
            d['centroid_col'] = n
        elif tag == 104:
            d['tracker'] = decode_vtracker(v)
    return d


def vmti_items(frame):
    """frame: time_us, system_name, frame_number, width, height, sensor, hfov, vfov, total, targets[]"""
    items = [(2, uint_bytes(frame['time_us'], 8)),
             (3, frame.get('system_name', 'TruthTracks').encode()),
             (4, uint_bytes(ST0903_VERSION, 1)),
             (5, uint_bytes(frame.get('total', len(frame['targets'])))),
             (6, uint_bytes(len(frame['targets']))),
             (7, uint_bytes(frame['frame_number'])),
             (8, uint_bytes(frame['width'])),
             (9, uint_bytes(frame['height'])),
             (10, frame.get('sensor', '').encode()),
             (11, FOV2.encode(frame['hfov'])),
             (12, FOV2.encode(frame['vfov']))]
    if frame['targets']:
        series = bytearray()
        for t in frame['targets']:
            pack = encode_vtarget(t, frame['width'])
            series += ber_length(len(pack)) + pack
        items.append((101, bytes(series)))
    return items


def encode_vmti_nested(frame):
    return local_set(vmti_items(frame))


def encode_vmti_packet(frame):
    return frame_packet(UL_0903, vmti_items(frame))


def decode_vmti(items):
    d = {'targets': []}
    names = {2: 'time_us', 4: 'version', 5: 'total', 6: 'reported', 7: 'frame_number', 8: 'width', 9: 'height'}
    for tag, v in items:
        if tag in names:
            d[names[tag]] = int.from_bytes(v, 'big')
        elif tag == 3:
            d['system_name'] = v.decode()
        elif tag == 10:
            d['sensor'] = v.decode()
        elif tag in (11, 12):
            d['hfov' if tag == 11 else 'vfov'] = FOV2.decode(v)
    for tag, v in items:
        if tag == 101:
            i = 0
            while i < len(v):
                n, i = read_ber_length(v, i)
                d['targets'].append(decode_vtarget(v[i:i + n], d['width']))
                i += n
    return d


# ------------------------------------------------------------------------------------------------- ST 0601
def encode_0601(meta):
    """meta: dict of F0601 names (+ 'security', 'vmti', 'wavelengths', 'active_wavelengths'). Time stamp first."""
    items = [(2, F0601[2][1](meta['precision_time_stamp_us']))]
    for name, value in meta.items():
        if name in ('precision_time_stamp_us', 'security', 'vmti', 'wavelengths', 'active_wavelengths') or value is None:
            continue
        tag = NAME0601[name]
        items.append((tag, F0601[tag][1](value)))
    if meta.get('active_wavelengths'):
        items.append((121, encode_active_wavelengths(meta['active_wavelengths'])))
    if meta.get('wavelengths'):
        items.append((128, encode_wavelengths_list(meta['wavelengths'])))
    if meta.get('security') is not None:
        items.append((48, encode_security(meta['security'])))
    if meta.get('vmti') is not None:
        items.append((74, encode_vmti_nested(meta['vmti'])))
    items.sort(key=lambda kv: (kv[0] != 2, kv[0] == 65, kv[0]))  # time stamp first; version late (any order is legal)
    return frame_packet(UL_0601, items)


def decode_packet(packet):
    """Decode one ST 0601 or ST 0903 packet; verifies key, length and checksum."""
    key = packet[:16]
    n, j = read_ber_length(packet, 16)
    if j + n != len(packet):
        raise ValueError('length mismatch')
    body = packet[j:j + n]
    if body[-4:-2] != b'\x01\x02':
        raise ValueError('checksum is not the last item')
    want = int.from_bytes(body[-2:], 'big')
    got = checksum16(packet[:-2])
    if want != got:
        raise ValueError('checksum mismatch %04x != %04x' % (want, got))
    items = parse_local_set(body[:-4])
    if key == UL_0903:
        return 'st0903', decode_vmti(items)
    if key != UL_0601:
        raise ValueError('unknown key ' + key.hex())
    d = {}
    if items[0][0] != 2:
        raise ValueError('ST 0601: precision time stamp must be the first item')
    for tag, v in items:
        if tag in F0601:
            d[F0601[tag][0]] = F0601[tag][2](v)
        elif tag == 48:
            d['security'] = decode_security(v)
        elif tag == 74:
            d['vmti'] = decode_vmti(parse_local_set(v))
        elif tag == 121:
            d['active_wavelengths'] = decode_active_wavelengths(v)
        elif tag == 128:
            d['wavelengths'] = decode_wavelengths_list(v)
        else:
            d.setdefault('unknown_tags', []).append(tag)
    return 'st0601', d


def compare_0601(written, decoded):
    """Return a list of mismatches between written values and decoded ones (beyond quantisation)."""
    bad = []
    for name, value in written.items():
        if name in ('security', 'vmti', 'wavelengths', 'active_wavelengths') or value is None:
            continue
        tag = NAME0601[name]
        tol = F0601[tag][3]
        got = decoded.get(name)
        if tol is None or isinstance(value, str):
            if got != value:
                bad.append((name, value, got))
            continue
        if name == 'sensor_ellipsoid_height_ext_m' and value > 40000:  # orbit: ST 1201 'above maximum'
            if got != 'above_max':
                bad.append((name, value, got))
            continue
        if isinstance(got, str):  # special value
            bad.append((name, value, got))
            continue
        ref = value
        if name in ('platform_heading_deg', 'sensor_rel_azimuth_deg', 'sensor_rel_roll_deg'):
            ref = value % 360.0
            diff = abs((got - ref + 180) % 360 - 180)
        elif name in ('sensor_true_altitude_m', 'sensor_ellipsoid_height_m', 'frame_center_elevation_m', 'frame_center_hae_m'):
            ref = max(-900, min(19000, value))
            diff = abs(got - ref)
        elif name == 'sensor_ellipsoid_height_ext_m':
            if value > 40000:
                if got != 'above_max':
                    bad.append((name, value, got))
                continue
            diff = abs(got - value)
            tol = Imapb(-900, 40000, 3).precision
        elif name == 'platform_ground_speed_mps':
            diff = abs(got - min(255, value))
        elif name in ('sensor_north_velocity_mps', 'sensor_east_velocity_mps'):
            diff = abs(got - max(-327, min(327, value)))
        elif name in ('platform_pitch_deg',):
            diff = abs(got - max(-20, min(20, value)))
        elif name in ('platform_roll_deg',):
            diff = abs(got - max(-50, min(50, value)))
        else:
            diff = abs(got - ref)
        if diff > tol * 1.01 + 1e-12:
            bad.append((name, value, got))
    return bad


# --------------------------------------------------------------------------------------------- MPEG-TS remux
TS = 188
KLV_PID = 0x1F0


def crc32_mpeg(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
    return crc


def _ts_packets(data):
    if len(data) % TS:
        raise ValueError('TS size is not a multiple of 188')
    for i in range(0, len(data), TS):
        p = data[i:i + TS]
        if p[0] != 0x47:
            raise ValueError('lost TS sync at %d' % i)
        yield p


def _pid(p):
    return ((p[1] & 0x1F) << 8) | p[2]


def _payload(p):
    afc = (p[3] >> 4) & 3
    if afc in (2, 0):
        return b''
    off = 4 + (1 + p[4] if afc == 3 else 0)
    return p[off:]


def _pts_bytes(pts, marker=0x21):
    pts &= (1 << 33) - 1
    return bytes([marker | ((pts >> 29) & 0x0E), (pts >> 22) & 0xFF, 0x01 | ((pts >> 14) & 0xFE),
                  (pts >> 7) & 0xFF, 0x01 | ((pts << 1) & 0xFE)])


def _read_pts(b):
    return (((b[0] >> 1) & 7) << 30) | (b[1] << 22) | ((b[2] >> 1) << 15) | (b[3] << 7) | (b[4] >> 1)


def _packetize(pid, payload, cc_start):
    """Split a PES into TS packets (payload_unit_start on the first, stuffing via adaptation field)."""
    out, cc, first, i = [], cc_start, True, 0
    while i < len(payload):
        chunk = payload[i:i + 184]
        i += len(chunk)
        head = bytes([0x47, (0x40 if first else 0) | ((pid >> 8) & 0x1F), pid & 0xFF])
        if len(chunk) < 184:
            stuff = 184 - len(chunk)
            if stuff == 1:
                af = b'\x00'
            else:
                af = bytes([stuff - 1, 0x00]) + b'\xFF' * (stuff - 2)
            out.append(head + bytes([0x30 | cc]) + af + chunk)
        else:
            out.append(head + bytes([0x10 | cc]) + chunk)
        cc = (cc + 1) & 0x0F
        first = False
    return out, cc


def _rewrite_pmt(section: bytes, klv_pid: int) -> bytes:
    """Add a KLV elementary stream (stream_type 0x06 + registration descriptor 'KLVA') to a PMT section."""
    section_length = ((section[1] & 0x0F) << 8) | section[2]
    body = section[:3 + section_length - 4]  # without CRC
    es = bytes([0x06, 0xE0 | (klv_pid >> 8), klv_pid & 0xFF, 0xF0, 6, 0x05, 4]) + b'KLVA'
    new = bytearray(body + es)
    new_len = len(new) - 3 + 4
    new[1] = (new[1] & 0xF0) | ((new_len >> 8) & 0x0F)
    new[2] = new_len & 0xFF
    return bytes(new) + crc32_mpeg(bytes(new)).to_bytes(4, 'big')


def mux_klv_into_ts(video_ts: bytes, klv_packets_with_pts, klv_pid=KLV_PID) -> bytes:
    """Insert KLV PES (private_stream_1, PTS at 90 kHz) into an ffmpeg-written single-program H.264 TS.

    klv_packets_with_pts: list of (pts_90khz, klv_bytes) in presentation order. Each KLV PES is placed before the
    first video packet whose PES PTS >= the KLV PTS, so metadata precedes the frame it describes.
    """
    pkts = list(_ts_packets(video_ts))
    pmt_pid = None
    for p in pkts:
        if _pid(p) == 0 and p[1] & 0x40:
            pl = _payload(p)
            sec = pl[1 + pl[0]:]
            pmt_pid = ((sec[10] & 0x1F) << 8) | sec[11]
            break
    if pmt_pid is None:
        raise ValueError('no PAT')
    video_pid, out, cc, queue = None, [], 0, list(klv_packets_with_pts)
    for p in pkts:
        pid = _pid(p)
        if pid == pmt_pid and p[1] & 0x40:
            pl = _payload(p)
            sec = pl[1 + pl[0]:]
            slen = ((sec[1] & 0x0F) << 8) | sec[2]
            if video_pid is None:
                info_len = ((sec[10] & 0x0F) << 8) | sec[11]
                j = 12 + info_len
                while j < 3 + slen - 4:
                    stype, epid = sec[j], ((sec[j + 1] & 0x1F) << 8) | sec[j + 2]
                    if stype == 0x1B:
                        video_pid = epid
                    j += 5 + (((sec[j + 3] & 0x0F) << 8) | sec[j + 4])
            new_sec = _rewrite_pmt(sec[:3 + slen], klv_pid)
            payload = b'\x00' + new_sec
            payload += b'\xFF' * (184 - len(payload))
            out.append(p[:4] + payload if (p[3] >> 4) & 3 == 1 else bytes(p[:3]) + bytes([0x10 | (p[3] & 0x0F)]) + payload)
            continue
        if pid == video_pid and p[1] & 0x40 and queue:
            pl = _payload(p)
            if pl[:3] == b'\x00\x00\x01' and pl[7] & 0x80:
                vpts = _read_pts(pl[9:14])
                while queue and queue[0][0] <= vpts:
                    kpts, klv = queue.pop(0)
                    pes_body = b'\x80\x80\x05' + _pts_bytes(kpts) + klv
                    pes = b'\x00\x00\x01\xBD' + len(pes_body).to_bytes(2, 'big') + pes_body
                    tsps, cc = _packetize(klv_pid, pes, cc)
                    out.extend(tsps)
        out.append(p)
    for kpts, klv in queue:  # trailing metadata
        pes_body = b'\x80\x80\x05' + _pts_bytes(kpts) + klv
        pes = b'\x00\x00\x01\xBD' + len(pes_body).to_bytes(2, 'big') + pes_body
        tsps, cc = _packetize(klv_pid, pes, cc)
        out.extend(tsps)
    if video_pid is None:
        raise ValueError('no H.264 stream in PMT')
    return b''.join(out)


def demux_klv(ts: bytes, klv_pid=None):
    """Return (pts, klv bytes) for every KLV PES; the KLV PID comes from the PMT ('KLVA' registration)."""
    pkts = list(_ts_packets(ts))
    pmt_pid = None
    for p in pkts:
        if _pid(p) == 0 and p[1] & 0x40:
            pl = _payload(p)
            sec = pl[1 + pl[0]:]
            pmt_pid = ((sec[10] & 0x1F) << 8) | sec[11]
            break
    if klv_pid is None:
        for p in pkts:
            if _pid(p) == pmt_pid and p[1] & 0x40:
                pl = _payload(p)
                sec = pl[1 + pl[0]:]
                slen = ((sec[1] & 0x0F) << 8) | sec[2]
                if crc32_mpeg(sec[:3 + slen]) != 0:
                    raise ValueError('PMT CRC mismatch')
                info_len = ((sec[10] & 0x0F) << 8) | sec[11]
                j = 12 + info_len
                while j < 3 + slen - 4:
                    stype, epid = sec[j], ((sec[j + 1] & 0x1F) << 8) | sec[j + 2]
                    elen = ((sec[j + 3] & 0x0F) << 8) | sec[j + 4]
                    if stype == 0x06 and b'KLVA' in sec[j + 5:j + 5 + elen]:
                        klv_pid = epid
                    j += 5 + elen
                break
    if klv_pid is None:
        raise ValueError('no KLVA stream in PMT')
    pes_list, cur = [], None
    for p in pkts:
        if _pid(p) != klv_pid:
            continue
        pl = _payload(p)
        if p[1] & 0x40:
            if cur is not None:
                pes_list.append(bytes(cur))
            cur = bytearray(pl)
        elif cur is not None:
            cur += pl
    if cur is not None:
        pes_list.append(bytes(cur))
    out = []
    for pes in pes_list:
        if pes[:4] != b'\x00\x00\x01\xBD':
            raise ValueError('unexpected PES start code')
        n = int.from_bytes(pes[4:6], 'big')
        hl = pes[8]
        pts = _read_pts(pes[9:14]) if pes[7] & 0x80 else None
        out.append((pts, pes[9 + hl:6 + n]))
    return out


def video_pts(ts: bytes):
    """Presentation time stamps of the H.264 PES packets (in stream order) of an ffmpeg-written TS."""
    pkts = list(_ts_packets(ts))
    pmt_pid = video_pid = None
    out = []
    for p in pkts:
        pid = _pid(p)
        if pid == 0 and p[1] & 0x40 and pmt_pid is None:
            pl = _payload(p)
            sec = pl[1 + pl[0]:]
            pmt_pid = ((sec[10] & 0x1F) << 8) | sec[11]
        elif pid == pmt_pid and p[1] & 0x40 and video_pid is None:
            pl = _payload(p)
            sec = pl[1 + pl[0]:]
            slen = ((sec[1] & 0x0F) << 8) | sec[2]
            j = 12 + (((sec[10] & 0x0F) << 8) | sec[11])
            while j < 3 + slen - 4:
                if sec[j] == 0x1B:
                    video_pid = ((sec[j + 1] & 0x1F) << 8) | sec[j + 2]
                j += 5 + (((sec[j + 3] & 0x0F) << 8) | sec[j + 4])
        elif pid == video_pid and p[1] & 0x40:
            pl = _payload(p)
            if pl[:3] == b'\x00\x00\x01' and pl[7] & 0x80:
                out.append(_read_pts(pl[9:14]))
    return out


# --------------------------------------------------------------------------------------------- test vectors
# Published example values: ST 0601 example packet field encodings, the ST 0601 checksum example
# (060E 2B34 0200 81BB -> B4FD) and ST 0903 location-pack bytes (as used by the open-source jmisb tests).
TEST_VECTORS_0601 = [(5, 159.9744, '71c2'), (6, -0.4315251, 'fd3d'), (7, 3.405814, '08b8'), (13, 60.17682296, '5595b66d'),
                     (14, 128.42675904, '5b5360c4'), (15, 14190.72, 'c221'), (16, 144.5713, 'cd9c'), (17, 152.6436, 'd917'),
                     (18, 160.719211474396, '724a0a20'), (19, -168.792324833941, '87f84b86'),
                     (20, 176.865437690572, '7dc55ece'), (22, 722.8199, '1281'), (23, -10.54238863, 'f101a229'),
                     (24, 29.15789012, '14bc082b'), (25, 3216.037, '34f3')]


def selftest():
    res = []
    for tag, v, want in TEST_VECTORS_0601:
        got = F0601[tag][1](v).hex()
        res.append(('st0601 tag %d' % tag, got == want, got, want))
    cs = checksum16(bytes.fromhex('060E2B34020081BB0102')[:-2] + b'\x00\x00'[:0])
    res.append(('st0601 checksum example', '%04x' % cs == 'b4fd', '%04x' % cs, 'b4fd'))
    loc = _location_pack({'lat': -10.5423886331461, 'lon': 29.157890122923, 'hae': 3216.0, 'sig': [0.1, 3.0, 649.9]}).hex()
    res.append(('st0903 location pack', loc == '27ba9302344a1adf1014' + '00030060513c', loc, '27ba9302344a1adf101400030060513c'))
    pkt = encode_0601({'precision_time_stamp_us': 1231798102000000, 'sensor_latitude_deg': 60.17682296, 'uas_ls_version': 17})
    res.append(('st0601 frame/decode', decode_packet(pkt)[1]['sensor_latitude_deg'] - 60.17682296 < 1e-7, pkt.hex(), ''))
    return all(r[1] for r in res), res


if __name__ == '__main__':
    ok, rows = selftest()
    for r in rows:
        print('%-26s %s %s %s' % (r[0], 'ok ' if r[1] else 'BAD', r[2], r[3]))
    raise SystemExit(0 if ok else 1)
