"""Original MIT fog-layer reference and independent native HDR probe verifier.

This reference computes collimated extinction, not visibility from rendered scene
contrast. UE's clear-air atmosphere and any illumination/scattering are separate.
Component conversion is source-derived until actual native HDR evidence passes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

MOR_OPTICAL_DEPTH = -math.log(.05)
LOG_TWO = math.log(2.)


def extinction_at_height(optical_range_m: float, reference_asl_m: float,
                         scale_height_m: float, altitude_asl_m: float) -> float:
    """Natural extinction coefficient (m^-1) of a homogeneous exponential layer."""
    if not all(map(math.isfinite, (optical_range_m, reference_asl_m, scale_height_m, altitude_asl_m))):
        raise ValueError("Fog quantities must be finite")
    if optical_range_m <= 0 or scale_height_m <= 0:
        raise ValueError("Optical range and scale height must be positive")
    return MOR_OPTICAL_DEPTH / optical_range_m * math.exp(-(altitude_asl_m-reference_asl_m)/scale_height_m)


def optical_depth(optical_range_m: float, reference_asl_m: float, scale_height_m: float,
                  start_asl_m: float, end_asl_m: float, distance_m: float) -> float:
    """Exact integral along a straight ray, including a level-ray stable limit."""
    quantities = (optical_range_m, reference_asl_m, scale_height_m, start_asl_m, end_asl_m, distance_m)
    if not all(map(math.isfinite, quantities)) or optical_range_m <= 0 or scale_height_m <= 0 or distance_m < 0:
        raise ValueError("Invalid finite fog/ray parameters")
    if distance_m == 0:
        return 0.
    x = (end_asl_m-start_asl_m)/scale_height_m
    if abs(x) < 1.e-8:
        log_mean = -.5*x + x*x/24.
    elif x < -700:
        log_mean = -x-math.log(-x)
    elif x > 700:
        log_mean = -math.log(x)
    else:
        log_mean = math.log(-math.expm1(-x)/x)
    log_tau = (math.log(MOR_OPTICAL_DEPTH/optical_range_m)+math.log(distance_m)
               -(start_asl_m-reference_asl_m)/scale_height_m+log_mean)
    return math.exp(log_tau) if log_tau < 709.782712893384 else math.inf


def transmittance(*args: float) -> float:
    return math.exp(-optical_depth(*args))


def ue_component_mapping(optical_range_m: float, scale_height_m: float) -> dict:
    if not math.isfinite(optical_range_m) or not math.isfinite(scale_height_m) or optical_range_m <= 0 or scale_height_m <= 0:
        raise ValueError("Optical range and scale height must be finite and positive")
    return dict(component_density=MOR_OPTICAL_DEPTH/optical_range_m/(.1*LOG_TWO**2),
                component_height_falloff=10./(LOG_TWO*scale_height_m),
                matched_volumetric_extinction_scale=2*LOG_TWO**2,
                status="Source-derived UE5.8.3 mapping; actual HDR attenuation validation required")


def read_native_hdr(path: Path, record: dict) -> np.ndarray:
    """Read the native TTHDR001 envelope, verifying size, digest and finite RGB."""
    data = path.read_bytes()
    if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"HDR integrity mismatch: {path.name}")
    if len(data) < 16 or data[:8] != b"TTHDR001":
        raise ValueError("Not a native TTHDR001 float32 envelope")
    width, height = struct.unpack_from("<II", data, 8)
    if (width, height) != (128, 128) or len(data) != 16+width*height*4*4:
        raise ValueError("Unexpected HDR dimensions or payload length")
    pixels = np.frombuffer(data, dtype="<f4", offset=16).reshape(height, width, 4)
    if not np.isfinite(pixels[..., :3]).all():
        raise ValueError("Nonfinite native HDR RGB pixels")
    return pixels


def _safe_hdr_path(directory: Path, record: dict) -> Path:
    filename = record["file"]
    if not isinstance(filename, str) or Path(filename).is_absolute():
        raise ValueError("HDR path must be relative to the native probe directory")
    path = (directory/filename).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("HDR path escapes native probe directory")
    return path


def validate_probe(report_path: Path, hdr_directory: Path | None = None) -> dict:
    """Recompute attenuation from preserved RGB values; never trust a native pass flag."""
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    hdr_directory = Path(hdr_directory) if hdr_directory else report_path.with_suffix("")
    failures, rows = [], []
    if report.get("version") != 1:
        failures.append("unsupported native probe version")
    if not report.get("fog_component_properties_restored") or not report.get("console_variables_restored"):
        failures.append("native temporary-state restoration not proven")
    for cvar in report.get("console_variables", []):
        if (not cvar.get("matches_original") or cvar.get("original") != cvar.get("restored")
                or cvar.get("original_flags") != cvar.get("restored_flags")):
            failures.append("native console variable state mismatch")
    required_cvars = {"r.VolumetricFog", "r.VolumetricFog.TemporalReprojection", "r.VolumetricFog.Jitter",
                      "r.VolumetricFog.GridPixelSize", "r.VolumetricFog.GridSizeZ"}
    if {r.get("name") for r in report.get("console_variables", [])} != required_cvars:
        failures.append("native console variable coverage incomplete")
    expected_cases = Counter((h, d) for h in (0., 500.) for d in (100., 500., 900., 1500., 3000.))
    observed_cases = Counter()
    for case in report.get("cases", []):
        try:
            distance, offset = float(case["distance_m"]), float(case["height_above_reference_m"])
            observed_cases[(offset, distance)] += 1
            off = read_native_hdr(_safe_hdr_path(hdr_directory, case["off_hdr"]), case["off_hdr"])
            on = read_native_hdr(_safe_hdr_path(hdr_directory, case["on_hdr"]), case["on_hdr"])
            # Independent binary decoding and per-channel ratios catch a false native summary.
            off_rgb = off[62:66, 62:66, :3].astype(np.float64).mean(axis=(0, 1))
            on_rgb = on[62:66, 62:66, :3].astype(np.float64).mean(axis=(0, 1))
            reference = float(report["reference_altitude_asl_m"])
            expected = transmittance(float(report["optical_range_5_percent_m"]), reference,
                                     float(report["e_folding_height_m"]), reference+offset, reference+offset, distance)
            ratio = float(on_rgb.mean()/off_rgb.mean())
            channel_ratios = on_rgb/off_rgb
            error = float(np.max(np.abs(channel_ratios-expected)/expected))
            native_summary_matches = all(math.isclose(float(case[name]), value, rel_tol=1.e-6, abs_tol=1.e-8)
                                         for name, value in (("off_linear_rgb_mean", float(off_rgb.mean())),
                                                             ("on_linear_rgb_mean", float(on_rgb.mean())),
                                                             ("measured_transmittance", ratio), ("expected_transmittance", expected)))
            passed = (np.isfinite(channel_ratios).all() and np.all((off_rgb > .1) & (off_rgb < 10))
                      and np.all((channel_ratios >= 0) & (channel_ratios <= 1.01)) and error <= .03
                      and native_summary_matches)
            rows.append(dict(distance_m=distance, height_above_reference_m=offset,
                             measured_rgb_transmittance=channel_ratios.tolist(), expected_transmittance=expected,
                             max_channel_relative_error=error, native_summary_matches=native_summary_matches,
                             passed=bool(passed)))
            if not passed:
                failures.append(f"attenuation or summary mismatch at height {offset:g} m, distance {distance:g} m")
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, OverflowError) as exc:
            failures.append(f"invalid native HDR case: {exc}")
    if observed_cases != expected_cases:
        failures.append("expected ten unique near/far cases at two reference offsets")
    if report.get("error"):
        failures.append("native probe reported an execution error")
    return dict(version=1, passed=not failures, native_report=str(report_path.resolve()),
                native_claimed_passed=bool(report.get("passed")), cases=rows, failures=failures,
                scope="Independent decoding of actual preserved native float32 RGB. Tests layer extinction at two heights and near/far paths; no claim of total scene visibility, in-scattering, spectral calibration or general weather accuracy.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--hdr-directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate_probe(args.report, args.hdr_directory)
    encoded = json.dumps(result, indent=2, allow_nan=False)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if result["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
