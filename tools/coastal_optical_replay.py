"""Validate actual coastal normal-control readbacks against each shutter sample."""
from collections import Counter
import re
import struct


def validate_samples(text, proof, samples):
    assert proof["version"] == 1 and proof["sample_readback_audit"]
    scale = proof["macro_slope_scale"]
    assert scale in [0, 1]
    ids = [row["id"] for row in proof["materials"]]
    assert len(ids) == len(set(ids))
    assert set(ids) <= {"core_runtime", "context_runtime", "core_native"}
    assert proof["diagnostic_normal_control"] == bool(ids and scale == 0)
    assert all(row["macro_slope_scale_readback"] == scale for row in proof["materials"])
    times = {(int(row["frame"]), int(row["temporal_sample"])): float(row["time_s"]) for row in samples}
    assert len(times) == len(samples)
    expected = Counter((frame, sample, material) for frame, sample in times for material in ids)
    pattern = r"TRUTHTRACKS_COASTAL_OPTICAL_SAMPLE frame=(\d+) sample=(\d+) time=([\d.]+) material=(\w+) macro_scale=([\d.]+) clock=([\d.]+)"
    records = re.findall(pattern, text)
    keys = []
    for frame, sample, time, material, actual_scale, clock in records:
        key = (int(frame), int(sample))
        assert key in times and material in ids
        assert abs(float(time) - times[key]) < 1e-10
        float_clock = struct.unpack("f", struct.pack("f", times[key]))[0]
        assert float(actual_scale) == scale and abs(float(clock) - float_clock) < 1e-10
        keys.append((*key, material))
    assert Counter(keys) == expected
    return dict(passed=True, sample_readbacks=len(records), materials=ids, macro_slope_scale=scale,
                diagnostic_only=proof["diagnostic_normal_control"], scope="Actual UE material parameters at every exported shutter sample")
