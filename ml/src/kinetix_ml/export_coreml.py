"""Converts a checkpoint to the Core ML package the watch loads, then checks it against PyTorch.

uv run python -m kinetix_ml.export_coreml

Weights are stored as 16-bit floats and the arithmetic is 32-bit. With 16-bit arithmetic, rounding builds up
over some twenty layers until class logits are about 0.03 away from PyTorch's. This way they stay within
0.01, the package is just as small, and a network of this size runs in well under a millisecond on the CPU.
The cost is that the Neural Engine, which only does 16-bit arithmetic, cannot run it.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.passes.graph_pass import AbstractGraphPass
from coremltools.converters.mil.mil.passes.pass_registry import register_pass

from .datasets import WINDOW, build_windows
from .labels import NUM_CLASSES, WATCH_RESOURCES, write_labels
from .model import EMBEDDING_DIM, INPUT_CHANNELS, ExerciseEncoder
from .synthetic_bootstrap import simulate_recordings
from .train import DEFAULT_CHECKPOINT, load_checkpoint

MODEL_NAME = "ExerciseEncoder.mlpackage"
LABELS_NAME = "class_labels.json"
INPUT = ("imu_window", (1, INPUT_CHANNELS, WINDOW))
OUTPUTS = {"class_logits": (1, NUM_CLASSES), "embedding": (1, EMBEDDING_DIM), "active_prob": (1, 1)}
TOLERANCE = 1e-2

# Smaller tensors stay 32-bit. They hold 1% of the weights, and rounding them causes most of the error.
HALF_PRECISION_MIN_SIZE = 1024


@register_pass(namespace="kinetix")
class store_weights_as_fp16(AbstractGraphPass):  # noqa: N801, the pass is looked up by this name
    """Replaces large Float32 constants with Float16 ones that are widened when the model loads."""

    def apply(self, prog) -> None:
        for function in prog.functions.values():
            for op in list(function.operations):
                value = op.outputs[0].val if op.op_type == "const" else None
                if not isinstance(value, np.ndarray) or value.dtype != np.float32 or value.size < HALF_PRECISION_MIN_SIZE:
                    continue
                with function:
                    widened = mb.constexpr_cast(
                        source_val=value.astype(np.float16), output_dtype="fp32", before_op=op, name=f"{op.name}_fp16"
                    )
                function.replace_uses_of_var_after_op(
                    anchor_op=op, old_var=op.outputs[0], new_var=widened, force_replace=True
                )
                function.remove_ops([op])


def convert(model: ExerciseEncoder, trained_on: str = "unknown") -> ct.models.MLModel:
    name, shape = INPUT
    model = model.cpu().eval()
    traced = torch.jit.trace(model, torch.zeros(shape))
    passes = ct.PassPipeline.DEFAULT
    passes.append_pass("kinetix::store_weights_as_fp16")
    converted = ct.convert(
        traced,
        inputs=[ct.TensorType(name=name, shape=shape, dtype=np.float32)],
        outputs=[ct.TensorType(name=output, dtype=np.float32) for output in OUTPUTS],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        pass_pipeline=passes,
        minimum_deployment_target=ct.target.watchOS10,
    )
    converted.short_description = "Recognises gym exercises from 2.56 s of 50 Hz wrist motion."
    converted.author = "Kinetix"
    converted.user_defined_metadata["trained_on"] = trained_on
    converted.input_description[name] = (
        "ax, ay, az (g), gx, gy, gz (rad/s), grav_x, grav_y, grav_z (g) in the canonical wrist frame, oldest first"
    )
    converted.output_description["class_logits"] = "Raw scores in class_labels.json order. Index 0 is null."
    converted.output_description["embedding"] = "Unit-length movement embedding"
    converted.output_description["active_prob"] = "Probability of lifting, 0 to 1"
    return converted


def verify_interface(converted: ct.models.MLModel) -> None:
    """Raises unless names, shapes and types match docs/CONTRACT_V2_MOTION_SYNC.md."""
    float32 = ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
    description = converted.get_spec().description
    found = {f.name: f.type.multiArrayType for f in (*description.input, *description.output)}
    expected = {INPUT[0]: INPUT[1], **OUTPUTS}
    if set(found) != set(expected):
        raise ValueError(f"Expected features {sorted(expected)}, got {sorted(found)}")
    for name, shape in expected.items():
        if tuple(found[name].shape) != shape or found[name].dataType != float32:
            raise ValueError(f"{name}: expected Float32 {shape}, got {found[name]}")


def parity(model: ExerciseEncoder, converted: ct.models.MLModel, windows: np.ndarray) -> dict[str, float]:
    """Largest absolute difference from PyTorch for each output, over `[N, 9, 128]` windows."""
    worst = dict.fromkeys(OUTPUTS, 0.0)
    for window in windows.astype(np.float32):
        with torch.no_grad():
            reference = model(torch.from_numpy(window[None].copy()))._asdict()
        prediction = converted.predict({INPUT[0]: window[None]})
        for name in OUTPUTS:
            worst[name] = max(worst[name], float(np.abs(prediction[name] - reference[name].numpy()).max()))
    return worst


def package_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def describe_data(data: dict) -> str:
    titles = {
        "recofit": "RecoFit",
        "vgym": "MuJoCo Virtual Gym",
        "extra_real": "WISDM+RealDISP",
        "mmfit": "MM-Fit",
        "watch": "Apple Watch CSVs",
        "bigthree100": "BigThree100 (NON-COMMERCIAL, private use only)",
    }
    used = [title for key, title in titles.items() if data.get(key)]
    lifters = data.get("lifters", 0)
    parts = [f"{lifters} simulated lifters"] if lifters else []
    return ", ".join([*parts, *used]) or "custom"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=WATCH_RESOURCES, help="folder for the package and labels")
    args = parser.parse_args()

    model, checkpoint = load_checkpoint(args.checkpoint)
    converted = convert(model, describe_data(checkpoint["data"]))
    verify_interface(converted)

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        staged = Path(scratch) / MODEL_NAME
        converted.save(str(staged))
        # Check the saved file, not the one in memory, and replace the old package only if it passes.
        windows = build_windows(simulate_recordings(4, seed=987), max_per_recording=2).model_input
        saved = ct.models.MLModel(str(staged))
        differences = parity(model, saved, windows)
        print(f"Largest difference from PyTorch over {len(windows)} windows: {differences}")
        if max(differences.values()) >= TOLERANCE:
            raise SystemExit(f"Core ML and PyTorch disagree by more than {TOLERANCE}. Nothing was replaced.")
        destination = args.out / MODEL_NAME
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(staged, destination)
    write_labels(args.out / LABELS_NAME)
    print(f"Wrote {destination} ({package_size(destination) / 1e6:.2f} MB) and {LABELS_NAME} ({NUM_CLASSES} classes)")


if __name__ == "__main__":
    main()
