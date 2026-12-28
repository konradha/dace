# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Render one Markdown report and PNG per measured low-precision benchmark suite."""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

Row = dict[str, str]
_TITLES = {"gemm": "GEMM with FP32 output", "stencil": "Read-only storage", "block": "Block-scaled GEMM"}
_ICON = "compute_contravariant_correction"
_KERNELS = {"seven_point": "7-point", _ICON: "ICON"}
_RANGE_KEYS = ("below_normal", "above_max", "subnormal", "rounded_to_zero", "overflow")


def _setup(metadata: dict[str, Any], rows: list[Row]) -> tuple[str, str]:
    """Describe the recorded target, never the computer rendering the report.

    :param metadata: Run metadata from common.py.
    :param rows: Measurements for this suite.
    :return: Machine label and setup text.
    """
    device = metadata["device"]
    if any(row.get("device") and row["device"] != device for row in rows):
        raise ValueError("Device in summary differs from metadata.json; do not combine separate runs")
    counts = sorted({int(row["repetitions"]) for row in rows if row.get("repetitions")})
    details = []
    if device == "cpu":
        target = "CPU smoke only (not GPU results)"
        host = metadata.get("host", {})
        details.append(host.get("processor") or host.get("machine"))
    else:
        gpu = metadata["gpu"]
        target = f"{gpu['name']} ({device.upper()})"
        sizes = {_size_key(row["size"]) for row in rows}
        if (counts and counts[0] < 30) or any(min(size) < 4096 for size in sizes):
            target += " — GPU smoke / reduced workload"
        elif len(sizes) < 3 or not all(row.get("repetitions") for row in rows):
            target += " — partial GPU data"
        else:
            target += " — full-size GPU measurements"
        details.append(gpu.get("arch"))
        driver = metadata.get("driver", {}).get("version")
        sdk = metadata.get("sdk", {}).get("compiler_version")
        if driver:
            details.append(f"driver {driver}")
        if sdk:
            details.append(f"{device.upper()} SDK {sdk}")
        clocks = metadata.get("clocks", {})
        details.extend(
            f"{kind} {khz / 1000:g} MHz at capture"
            for kind in ("core", "memory")
            if (khz := clocks.get(f"current_{kind}_khz"))
        )
        details.extend(f"{name} {version}" for name, version in metadata.get("libraries", {}).items() if version)
    versions = metadata.get("versions", {})
    if versions.get("dace"):
        details.append(f"DaCe {versions['dace']}")
    if versions.get("checkout_head"):
        details.append(f"revision `{versions['checkout_head'][:12]}`")
    if warmups := metadata.get("timing", {}).get("warmups"):
        details.append(f"{warmups} warmups")
    if counts:
        details.append(f"{', '.join(map(str, counts))} timed repetitions per case")
    details.append("[run configuration](../metadata.json)")
    return target, "; ".join(part for part in details if part) + "."


def _case(row: Row) -> str:
    """Label each series by requested configuration, actual route and measured phase.

    :param row: A summary CSV record.
    :return: Size-independent series label.
    """
    kernel = row["kernel"]
    fields = [
        _KERNELS.get(kernel, kernel),
        row.get("preset"),
        row.get("variant"),
        row.get("route"),
        row.get("phase"),
    ]
    return " / ".join(dict.fromkeys(field for field in fields if field))


def _size_key(size: str) -> tuple[int, ...]:
    """Order scalar sizes and multidimensional shapes numerically.

    :param size: Size as recorded by the suite.
    :return: Dimensions in recorded order.
    """
    return tuple(map(int, re.findall(r"\d+", size)))


def _representatives(rows: list[Row]) -> list[Row]:
    """Retain even phases measured only at a smaller size.

    :param rows: All measured cases.
    :return: Largest measured size for each series, in suite order.
    """
    selected: dict[str, Row] = {}
    for row in rows:
        case = _case(row)
        if case not in selected or _size_key(row["size"]) > _size_key(selected[case]["size"]):
            selected[case] = row
    return list(selected.values())


def _cell(row: Row, key: str) -> str:
    """Format an available metric without turning missing observations into zeros.

    :param row: A measured case.
    :param key: CSV metric name.
    :return: Markdown table cell.
    """
    if not row.get(key):
        return "—"
    if key.endswith("median_ms"):
        prefix = key.removesuffix("median_ms")
        q1, median, q3 = (float(row[prefix + name]) for name in ("q1_ms", "median_ms", "q3_ms"))
        return f"{median:.4g} [{q1:.4g}–{q3:.4g}]"
    if key == "triad_fraction":
        return f"{float(row[key]):.1%}"
    if key == "speedup":
        return f"{float(row[key]):.3g}×"
    if key == "ranges":
        counts = json.loads(row[key])
        return "/".join(str(sum(field[name] for field in counts.values())) for name in _RANGE_KEYS)
    if key.endswith("_bytes"):
        return f"{int(row[key]):,}"
    return f"{float(row[key]):.3g}"


def _table(rows: list[Row]) -> str:
    """Build one table using only metrics present in the selected records.

    :param rows: Representative measurements.
    :return: Markdown summary table.
    """
    metrics = {
        "median_ms": "Host ms",
        "event_median_ms": "Event ms",
        "tflops": "TFLOP/s",
        "bytes_per_point": "B/point",
        "gb_s": "GB/s",
        "triad_fraction": "Triad share",
        "speedup": "Speedup",
        "ranges": "Range counts",
        "element_bytes": "Element B",
        "scale_bytes": "Scale B",
        "physical_bytes": "Physical B",
        "relative_l2": "Rel. L2",
        "max_error": "Max error",
    }
    columns = [key for key in metrics if any(row.get(key) for row in rows)]
    headings = ["Case / route / phase", "Size", *(metrics[key] for key in columns)]
    lines = [" | ".join(headings), " | ".join([":---", *("---:" for _ in headings[1:])])]
    for row in rows:
        values = [_case(row), row["size"], *(_cell(row, key) for key in columns)]
        lines.append(" | ".join(value.replace("|", r"\|") for value in values))
    return "\n".join(lines)


def _plot(path: Path, suite: str, target: str, rows: list[Row]) -> str:
    """Plot measured rates at all available sizes, or host time for timing-only data.

    :param path: Destination PNG.
    :param suite: Benchmark identifier.
    :param target: Machine label, including any smoke-test qualification.
    :param rows: All measured cases.
    :return: Axis label for the image description.
    """
    from matplotlib.figure import Figure

    metric, unit = ("gb_s", "Effective GB/s") if suite == "stencil" else ("tflops", "TFLOP/s")
    points = [row for row in rows if row.get(metric)]
    if not points:
        metric, unit, points = "median_ms", "Median host time (ms)", rows
    sizes = sorted({row["size"] for row in points}, key=_size_key)
    positions = {case: i for i, case in enumerate(dict.fromkeys(map(_case, points)))}
    figure = Figure(figsize=(10, max(2.6, len(positions) * 0.32 + 1.5)), constrained_layout=True)
    axis = figure.subplots()
    for i, size in enumerate(sizes):
        sample = [row for row in points if row["size"] == size]
        offset = (i - (len(sizes) - 1) / 2) * 0.65 / len(sizes)
        axis.scatter(
            [float(row[metric]) for row in sample],
            [positions[_case(row)] + offset for row in sample],
            label=size,
            marker=("o", "s", "^")[i % 3],
            s=24,
        )
    axis.set_yticks(list(positions.values()), labels=list(positions), fontsize=8)
    axis.set_ylim(len(positions) - 0.5, -0.5)
    axis.set_xlim(left=0)
    axis.set_xlabel(unit)
    axis.set_title(target, fontsize=11)
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.25)
    axis.legend(title="Size", loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)
    figure.savefig(path, dpi=140)
    return unit


def _gemm_deltas(rows: list[Row]) -> str:
    """Compare only matched host measurements from the two GEMM launch paths.

    :param rows: Representative GEMM cases.
    :return: Signed median differences, if available.
    """
    pairs: dict[tuple[str, str, str], dict[str, float]] = {}
    for row in rows:
        key = row["variant"], row["size"], row["route"]
        pairs.setdefault(key, {})[row["phase"]] = float(row["median_ms"])
    deltas = [
        f"{variant} at N={size}: {times['kernel'] - times['direct']:+.3g} ms"
        for (variant, size, _), times in pairs.items()
        if "kernel" in times and "direct" in times
    ]
    if not deltas:
        return ""
    return "**DaCe minus direct BLAS** (host medians, including wrapper costs): " + "; ".join(deltas) + "."


def _notes(suite: str, rows: list[Row]) -> str:
    """State the scope of the accuracy reference and performance comparison.

    :param suite: Benchmark identifier.
    :param rows: Measured records for the suite.
    :return: Markdown notes appropriate to the measured workload.
    """
    notes = []
    if any(row.get("relative_l2") or row.get("max_error") for row in rows):
        reference = "FP64"
        if any(row["kernel"] == "triad" for row in rows):
            reference += " (FP32 NumPy for triad)"
        notes.append(f"**Accuracy.** Relative L2 and maximum absolute error are against {reference}.")
    if suite == "stencil":
        if any(row.get("ranges") for row in rows):
            notes.append(
                "Range counts total the narrowed fields per conversion: nonzero magnitudes below normal / "
                "above maximum / stored subnormals / rounded to zero / overflow. See CSV for each field."
            )
        limits = (
            "**Limits.** Bandwidth uses modeled bytes per point, not measured memory traffic. "
            "Triad share compares effective bandwidth with the measured triad at the same size."
        )
        if any(row.get("speedup") for row in rows):
            limits += " Narrowed variants are compared with the same computation using unnarrowed inputs."
        notes.append(limits)
        if any(row["kernel"] == _ICON for row in rows):
            sources = dict.fromkeys(
                row["data_source"] for row in rows if row["kernel"] == _ICON and row.get("data_source")
            )
            source = f" Data: {'; '.join(sources)}." if sources else ""
            notes.append(
                "ICON `compute_contravariant_correction` is one favorable stencil with two static metric fields; "
                f"this is not an ICON speedup.{source}"
            )
    else:
        notes.append(
            "**Limits.** GPU BLAS performance comes from vendor kernels, not DaCe. "
            "DaCe lets one program call them on either vendor."
        )
        if suite == "block":
            notes.append(
                "The preset describes inputs, not necessarily native arithmetic. Use the actual route; "
                "isolated phase medians do not sum to an end-to-end measurement."
            )
        elif deltas := _gemm_deltas(rows):
            notes.append(deltas)
    return "\n\n".join(notes)


def _report(output: Path, suite: str, metadata: dict[str, Any], rows: list[Row]) -> None:
    """Render a report without rerunning the benchmark.

    :param output: Run directory containing the summary CSV.
    :param suite: Benchmark identifier.
    :param metadata: Machine and timing settings.
    :param rows: Measured summary records.
    """
    folder = output / suite
    folder.mkdir(exist_ok=True)
    target, setup = _setup(metadata, rows)
    unit = _plot(folder / "measurements.png", suite, target, rows)
    timing = "Times are medians [Q1–Q3, the IQR] in ms (synchronized host; compilation and transfers excluded)."
    if any(row.get("event_median_ms") for row in rows):
        timing += " Device events use a separate pass."
    if any(row.get("phase") == "conversion" for row in rows):
        timing += " Conversion is timed separately from execution."
    selected = _representatives(rows)
    size = "number of 128 × 128 planes" if suite == "stencil" else "M = N = K"
    sections = [
        f"# {_TITLES[suite]} — {target}",
        f"**Setup.** {setup} {timing}",
        f"Largest measured size per case ({size}). [Recorded rows](../{suite}_summary.csv) may be partial; "
        "check the run log for completion and test status.",
        _table(selected),
        f"![{unit} by measured case and size](measurements.png)",
        _notes(suite, selected),
    ]
    (folder / "report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main() -> None:
    """Read one run directory and render only suites with timing data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory with metadata.json and suite summaries")
    output = parser.parse_args().output
    metadata_path = output / "metadata.json"
    if not metadata_path.is_file():
        parser.error(f"missing {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    rendered = False
    for suite in _TITLES:
        summary = output / f"{suite}_summary.csv"
        if not summary.is_file():
            continue
        with summary.open(newline="", encoding="utf-8") as file:
            rows = [row for row in csv.DictReader(file) if row.get("median_ms")]
        if rows:
            _report(output, suite, metadata, rows)
            rendered = True
    if not rendered:
        parser.error(f"no measured gemm, stencil or block summary rows in {output}")


if __name__ == "__main__":
    main()
