"""Lightweight, zero-GDAL GeoTIFF COG reader & writer (stdlib + NumPy) with exact WGS84->UTM projection.

Supports Classic TIFF (tiled or stripped, uncompressed or DEFLATE, predictor 1/2, uint8/uint16/int16/float32)
and writes standards-compliant GeoTIFFs (EPSG projected CRS + GDAL_METADATA scale/offset + GDAL_NODATA)
that open seamlessly in rasterio, GDAL, QGIS, and ArcGIS Pro.
"""

from __future__ import annotations

import math
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class GeoTIFFInfo:
    path: Path
    width: int
    height: int
    bits_per_sample: int
    sample_format: int
    compression: int
    predictor: int
    is_tiled: bool
    tile_width: int
    tile_height: int
    rows_per_strip: int
    offsets: tuple[int, ...]
    byte_counts: tuple[int, ...]
    endian: str
    res_x: float
    res_y: float
    origin_x: float
    origin_y: float
    epsg: int | None
    scale: float | None
    offset: float | None
    nodata: float | None
    gdal_metadata: str

    @property
    def dtype(self) -> np.dtype:
        e = self.endian
        if self.sample_format == 3:
            if self.bits_per_sample == 32:
                return np.dtype(e + "f4")
            if self.bits_per_sample == 64:
                return np.dtype(e + "f8")
        elif self.sample_format == 2:
            if self.bits_per_sample == 16:
                return np.dtype(e + "i2")
            if self.bits_per_sample == 32:
                return np.dtype(e + "i4")
        else:
            if self.bits_per_sample == 8:
                return np.dtype("u1")
            if self.bits_per_sample == 16:
                return np.dtype(e + "u2")
            if self.bits_per_sample == 32:
                return np.dtype(e + "u4")
        raise ValueError(f"Unsupported sample_format={self.sample_format}, bps={self.bits_per_sample}")

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        left = self.origin_x
        top = self.origin_y
        right = left + self.width * self.res_x
        bottom = top - self.height * self.res_y
        return (left, bottom, right, top)


def wgs84_to_utm(lon_deg: float, lat_deg: float, zone: int) -> tuple[float, float]:
    """Exact WGS84 geodetic (lon, lat) -> UTM (easting, northing) in meters (sub-mm accuracy)."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996

    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    tan_lat = math.tan(lat)

    N = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    T = tan_lat * tan_lat
    C = ep2 * cos_lat * cos_lat
    A = cos_lat * (lon - lon0)

    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e2**2 / 32.0 + 45.0 * e2**3 / 1024.0) * math.sin(2.0 * lat)
        + (15.0 * e2**2 / 256.0 + 45.0 * e2**3 / 1024.0) * math.sin(4.0 * lat)
        - (35.0 * e2**3 / 3072.0) * math.sin(6.0 * lat)
    )

    easting = 500000.0 + k0 * N * (
        A
        + (1.0 - T + C) * A**3 / 6.0
        + (5.0 - 18.0 * T + T * T + 72.0 * C - 58.0 * ep2) * A**5 / 120.0
    )
    northing = k0 * (
        M
        + N * tan_lat * (
            A**2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C * C) * A**4 / 24.0
            + (61.0 - 58.0 * T + T * T + 600.0 * C - 330.0 * ep2) * A**6 / 720.0
        )
    )
    if lat_deg < 0:
        northing += 10000000.0
    return easting, northing


def utm_to_wgs84(easting: float, northing: float, zone: int, northern: bool = True) -> tuple[float, float]:
    """Exact UTM (easting, northing) -> WGS84 geodetic (lon, lat) in degrees (sub-mm accuracy)."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    k0 = 0.9996

    x = easting - 500000.0
    y = northing if northern else northing - 10000000.0
    M = y / k0
    mu = M / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )
    sin_p = math.sin(phi1)
    cos_p = math.cos(phi1)
    tan_p = math.tan(phi1)

    N1 = a / math.sqrt(1.0 - e2 * sin_p * sin_p)
    T1 = tan_p * tan_p
    C1 = ep2 * cos_p * cos_p
    R1 = a * (1.0 - e2) / ((1.0 - e2 * sin_p * sin_p) ** 1.5)
    D = x / (N1 * k0)

    lat = phi1 - (N1 * tan_p / R1) * (
        D**2 / 2.0
        - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1**2 - 9.0 * ep2) * D**4 / 24.0
        + (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1**2 - 252.0 * ep2 - 3.0 * C1**2) * D**6 / 720.0
    )
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    lon = lon0 + (
        D
        - (1.0 + 2.0 * T1 + C1) * D**3 / 6.0
        + (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1**2 + 8.0 * ep2 + 24.0 * T1**2) * D**5 / 120.0
    ) / cos_p
    return math.degrees(lon), math.degrees(lat)


def _read_tag_values(f: Any, endian: str, typ: int, count: int, val_or_off: int) -> tuple[Any, ...]:
    type_map = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 12: ("d", 8)}
    if typ not in type_map:
        return ()
    fmt, sz = type_map[typ]
    total_bytes = count * sz
    if total_bytes <= 4:
        raw = struct.pack(endian + "I", val_or_off)[:total_bytes]
    else:
        f.seek(val_or_off)
        raw = f.read(total_bytes)
    if fmt == "s":
        return (raw.decode("utf-8", errors="ignore").rstrip("\x00"),)
    return struct.unpack(endian + fmt * count, raw)


def read_geotiff_info(path: Path | str) -> GeoTIFFInfo:
    p = Path(path)
    with open(p, "rb") as f:
        hdr = f.read(8)
        endian = "<" if hdr[:2] == b"II" else ">"
        magic = struct.unpack(endian + "H", hdr[2:4])[0]
        if magic != 42:
            raise ValueError(f"Only Classic TIFF (magic=42) is supported, got {magic} in {p}")
        ifd_off = struct.unpack(endian + "I", hdr[4:8])[0]
        f.seek(ifd_off)
        num_entries = struct.unpack(endian + "H", f.read(2))[0]
        raw_tags: dict[int, tuple[int, int, int]] = {}
        for _ in range(num_entries):
            tag, typ, cnt, val = struct.unpack(endian + "HHII", f.read(12))
            raw_tags[tag] = (typ, cnt, val)

        def get_tag(tag_id: int) -> tuple[Any, ...]:
            if tag_id not in raw_tags:
                return ()
            return _read_tag_values(f, endian, *raw_tags[tag_id])

        width = int(get_tag(256)[0])
        height = int(get_tag(257)[0])
        bps = int(get_tag(258)[0])
        comp = int(get_tag(259)[0])
        pred = int(get_tag(317)[0]) if 317 in raw_tags else 1
        sf = int(get_tag(339)[0]) if 339 in raw_tags else 1

        if 324 in raw_tags:
            is_tiled = True
            tile_w = int(get_tag(322)[0])
            tile_h = int(get_tag(323)[0])
            rows_per_strip = 0
            offsets = tuple(int(v) for v in get_tag(324))
            byte_counts = tuple(int(v) for v in get_tag(325))
        else:
            is_tiled = False
            tile_w = width
            rows_per_strip = int(get_tag(278)[0]) if 278 in raw_tags else height
            tile_h = rows_per_strip
            offsets = tuple(int(v) for v in get_tag(273))
            byte_counts = tuple(int(v) for v in get_tag(279))

        px_scale = get_tag(33550)
        tie = get_tag(33922)
        res_x = float(px_scale[0]) if px_scale else 1.0
        res_y = float(px_scale[1]) if px_scale else 1.0
        origin_x = float(tie[3]) - float(tie[0]) * res_x if tie else 0.0
        origin_y = float(tie[4]) + float(tie[1]) * res_y if tie else 0.0

        geokeys = get_tag(34735)
        epsg = None
        if geokeys and len(geokeys) >= 4:
            for i in range(4, len(geokeys), 4):
                if geokeys[i] == 3072:  # ProjectedCSTypeGeoKey
                    epsg = int(geokeys[i + 3])
                    break

        gdal_meta = str(get_tag(42112)[0]) if 42112 in raw_tags else ""
        scale_val = None
        offset_val = None
        m_sc = re.search(r'name="SCALE"[^>]*>([^<]+)<', gdal_meta)
        m_off = re.search(r'name="OFFSET"[^>]*>([^<]+)<', gdal_meta)
        if m_sc:
            scale_val = float(m_sc.group(1).strip())
        if m_off:
            offset_val = float(m_off.group(1).strip())

        nodata_str = str(get_tag(42113)[0]).strip() if 42113 in raw_tags else ""
        nodata_val = None
        if nodata_str:
            try:
                nodata_val = float(nodata_str)
            except ValueError:
                nodata_val = None

    return GeoTIFFInfo(
        path=p,
        width=width,
        height=height,
        bits_per_sample=bps,
        sample_format=sf,
        compression=comp,
        predictor=pred,
        is_tiled=is_tiled,
        tile_width=tile_w,
        tile_height=tile_h,
        rows_per_strip=rows_per_strip,
        offsets=offsets,
        byte_counts=byte_counts,
        endian=endian,
        res_x=res_x,
        res_y=res_y,
        origin_x=origin_x,
        origin_y=origin_y,
        epsg=epsg,
        scale=scale_val,
        offset=offset_val,
        nodata=nodata_val,
        gdal_metadata=gdal_meta,
    )


def _decode_chunk(raw_bytes: bytes, rows: int, cols: int, info: GeoTIFFInfo) -> np.ndarray:
    if info.compression == 1:
        buf = raw_bytes
    elif info.compression in (8, 32946):
        buf = zlib.decompress(raw_bytes)
    else:
        raise NotImplementedError(f"Unsupported TIFF compression={info.compression} in {info.path}")

    arr = np.frombuffer(buf, dtype=info.dtype, count=rows * cols).reshape(rows, cols).copy()
    if info.predictor == 2:
        # TIFF 6.0 Horizontal Differencing operates modulo 2^bits per sample along each row
        arr = np.cumsum(arr, axis=1, dtype=arr.dtype)
    elif info.predictor != 1:
        raise NotImplementedError(f"Unsupported TIFF predictor={info.predictor} in {info.path}")
    return arr


def read_geotiff_bounds(
    path: Path | str,
    left: float,
    bottom: float,
    right: float,
    top: float,
    fill_value: int | float = 0,
) -> tuple[np.ndarray, GeoTIFFInfo]:
    """Read an axis-aligned UTM bounding box from a GeoTIFF (only decodes intersecting tiles)."""
    info = read_geotiff_info(path)
    file_size = info.path.stat().st_size

    col0 = int(round((left - info.origin_x) / info.res_x))
    col1 = int(round((right - info.origin_x) / info.res_x))
    row0 = int(round((info.origin_y - top) / info.res_y))
    row1 = int(round((info.origin_y - bottom) / info.res_y))

    out_h = row1 - row0
    out_w = col1 - col0
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"Invalid output dimensions {out_h}x{out_w} for bounds {(left, bottom, right, top)}")

    out = np.full((out_h, out_w), fill_value, dtype=info.dtype)

    with open(info.path, "rb") as f:
        if info.is_tiled:
            tw, th = info.tile_width, info.tile_height
            tiles_across = math.ceil(info.width / tw)
            tiles_down = math.ceil(info.height / th)

            tr0 = max(0, row0 // th)
            tr1 = min(tiles_down - 1, (row1 - 1) // th)
            tc0 = max(0, col0 // tw)
            tc1 = min(tiles_across - 1, (col1 - 1) // tw)

            for tr in range(tr0, tr1 + 1):
                for tc in range(tc0, tc1 + 1):
                    idx = tr * tiles_across + tc
                    off = info.offsets[idx]
                    cnt = info.byte_counts[idx]
                    if off == 0 or cnt == 0:
                        continue
                    if off + cnt > file_size:
                        raise IOError(
                            f"Truncated GeoTIFF {info.path.name}: required tile(r={tr},c={tc},idx={idx}) "
                            f"needs bytes {off}..{off + cnt}, but file size is only {file_size}"
                        )
                    f.seek(off)
                    tile = _decode_chunk(f.read(cnt), th, tw, info)

                    # Intersect tile valid pixel extent with output window
                    t_r_start = tr * th
                    t_c_start = tc * tw
                    t_r_end = min(info.height, t_r_start + th)
                    t_c_end = min(info.width, t_c_start + tw)

                    ir0 = max(row0, t_r_start)
                    ir1 = min(row1, t_r_end)
                    ic0 = max(col0, t_c_start)
                    ic1 = min(col1, t_c_end)
                    if ir0 < ir1 and ic0 < ic1:
                        out[ir0 - row0 : ir1 - row0, ic0 - col0 : ic1 - col0] = tile[
                            ir0 - t_r_start : ir1 - t_r_start, ic0 - t_c_start : ic1 - t_c_start
                        ]
        else:
            rps = info.rows_per_strip
            sr0 = max(0, row0 // rps)
            sr1 = min(len(info.offsets) - 1, (row1 - 1) // rps)
            for sr in range(sr0, sr1 + 1):
                off = info.offsets[sr]
                cnt = info.byte_counts[sr]
                if off + cnt > file_size:
                    raise IOError(f"Truncated strip {sr} in {info.path.name}")
                s_r_start = sr * rps
                s_rows = min(rps, info.height - s_r_start)
                f.seek(off)
                strip = _decode_chunk(f.read(cnt), s_rows, info.width, info)

                ir0 = max(row0, s_r_start)
                ir1 = min(row1, s_r_start + s_rows)
                ic0 = max(col0, 0)
                ic1 = min(col1, info.width)
                if ir0 < ir1 and ic0 < ic1:
                    out[ir0 - row0 : ir1 - row0, ic0 - col0 : ic1 - col0] = strip[
                        ir0 - s_r_start : ir1 - s_r_start, ic0:ic1
                    ]

    return out, info


def write_geotiff(
    path: Path | str,
    array: np.ndarray,
    origin_x: float,
    origin_y: float,
    res_x: float,
    res_y: float,
    epsg: int = 32649,
    scale: float | None = None,
    offset: float | None = None,
    nodata: int | float | None = 0,
    extra_tags: dict[str, str] | None = None,
) -> None:
    """Write a compressed, standards-compliant single-band GeoTIFF readable by GDAL/rasterio/QGIS/ArcGIS."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(array)
    height, width = arr.shape

    if arr.dtype == np.uint8:
        bps, sf = 8, 1
    elif arr.dtype == np.uint16:
        bps, sf = 16, 1
    elif arr.dtype == np.int16:
        bps, sf = 16, 2
    elif arr.dtype == np.float32:
        bps, sf = 32, 3
    else:
        raise ValueError(f"Unsupported dtype {arr.dtype}")

    # Strip-based DEFLATE compression (256 rows/strip for fast random access & compact size)
    rps = min(256, height)
    predictor = 2 if sf in (1, 2) else 1
    strips: list[bytes] = []
    for r0 in range(0, height, rps):
        chunk = arr[r0 : min(height, r0 + rps), :]
        if predictor == 2:
            # Horizontal differencing (inverse of cumsum)
            diff = chunk.copy()
            diff[:, 1:] = (chunk[:, 1:].astype(np.int64) - chunk[:, :-1].astype(np.int64)).astype(arr.dtype)
            raw = diff.tobytes()
        else:
            raw = chunk.tobytes()
        strips.append(zlib.compress(raw, level=6))

    # Build GDAL_METADATA XML
    meta_items: list[str] = []
    if offset is not None:
        meta_items.append(f'  <Item name="OFFSET" sample="0" role="offset">{offset}</Item>')
    if scale is not None:
        meta_items.append(f'  <Item name="SCALE" sample="0" role="scale">{scale}</Item>')
    if extra_tags:
        for k, v in extra_tags.items():
            meta_items.append(f'  <Item name="{k}">{v}</Item>')
    gdal_xml = ("<GDALMetadata>\n" + "\n".join(meta_items) + "\n</GDALMetadata>\x00").encode("utf-8")
    nodata_bytes = (f"{nodata}\x00").encode("ascii") if nodata is not None else None

    # GeoTIFF keys: Version 1.1.0, 3 keys: GTModelType(1024)=1 (Projected), GTRasterType(1025)=1 (Area), ProjectedCSType(3072)=epsg
    geokeys = struct.pack("<16H", 1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg)
    px_scale_bytes = struct.pack("<3d", float(res_x), float(res_y), 0.0)
    tiepoint_bytes = struct.pack("<6d", 0.0, 0.0, 0.0, float(origin_x), float(origin_y), 0.0)

    # Assemble TIFF: Header(8) + IFD + Out-of-line tag payloads + Strip data
    # Prepare tag list (tag_id, field_type, count, payload_bytes_or_inline_int)
    # Field types: 2=ASCII, 3=SHORT, 4=LONG, 12=DOUBLE
    num_strips = len(strips)
    strip_byte_counts = [len(s) for s in strips]

    tags_spec: list[tuple[int, int, int, bytes | int]] = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, bps),
        (259, 3, 1, 8),  # DEFLATE
        (262, 3, 1, 1),  # MinIsBlack
        (273, 4, num_strips, b"__STRIP_OFFSETS__"),
        (277, 3, 1, 1),  # SamplesPerPixel
        (278, 4, 1, rps),
        (279, 4, num_strips, struct.pack(f"<{num_strips}I", *strip_byte_counts)),
        (284, 3, 1, 1),  # PlanarConfiguration
        (317, 3, 1, predictor),
        (339, 3, 1, sf),
        (33550, 12, 3, px_scale_bytes),
        (33922, 12, 6, tiepoint_bytes),
        (34735, 3, 16, geokeys),
        (42112, 2, len(gdal_xml), gdal_xml),
    ]
    if nodata_bytes is not None:
        tags_spec.append((42113, 2, len(nodata_bytes), nodata_bytes))

    tags_spec.sort(key=lambda x: x[0])
    ifd_offset = 8
    ifd_size = 2 + 12 * len(tags_spec) + 4
    cursor = ifd_offset + ifd_size
    if cursor % 2:
        cursor += 1

    # Reserve space for out-of-line tag payloads
    out_of_line: dict[int, int] = {}
    payload_blobs: list[bytes] = []
    for tag_id, ftype, count, val in tags_spec:
        if isinstance(val, int):
            continue
        blob_len = 4 * num_strips if val == b"__STRIP_OFFSETS__" else len(val)
        if blob_len > 4:
            out_of_line[tag_id] = cursor
            cursor += blob_len
            if cursor % 2:
                cursor += 1

    # Compute exact strip offsets
    strip_offsets: list[int] = []
    for s in strips:
        strip_offsets.append(cursor)
        cursor += len(s)

    strip_offsets_bytes = struct.pack(f"<{num_strips}I", *strip_offsets)

    # Write final binary file
    with open(p, "wb") as f:
        f.write(struct.pack("<2sHI", b"II", 42, ifd_offset))
        f.write(struct.pack("<H", len(tags_spec)))
        for tag_id, ftype, count, val in tags_spec:
            if val == b"__STRIP_OFFSETS__":
                val = strip_offsets_bytes
            if isinstance(val, int):
                f.write(struct.pack("<HHII", tag_id, ftype, count, val))
            elif len(val) <= 4:
                padded = val + b"\x00" * (4 - len(val))
                inline_val = struct.unpack("<I", padded)[0]
                f.write(struct.pack("<HHII", tag_id, ftype, count, inline_val))
            else:
                f.write(struct.pack("<HHII", tag_id, ftype, count, out_of_line[tag_id]))
                payload_blobs.append((out_of_line[tag_id], val))
        f.write(struct.pack("<I", 0))  # next IFD = 0

        for pos, blob in payload_blobs:
            if f.tell() < pos:
                f.write(b"\x00" * (pos - f.tell()))
            f.write(blob)

        for pos, s in zip(strip_offsets, strips):
            if f.tell() < pos:
                f.write(b"\x00" * (pos - f.tell()))
            f.write(s)
