"""Export the pinned LFM2.5-230M layer-0 w3 CPU projection fixture."""

import argparse
from hashlib import sha256
from pathlib import Path

from .preservation import DENSE, DENSE_REPO, admit_dense_files, identity, require, write

TENSOR = "model.layers.0.feed_forward.w3.weight"
ROWS, WIDTH = 2560, 1024
PACKED_BYTES = 573_440


def export(dense, output):
    import numpy as np
    import torch
    from safetensors import safe_open
    from tools.lfm3.ffn_sensitivity import GROUP, decode_blocks, encode_blocks, fit, rotate, signs
    from tools.lfm3.ternary import real_oracle

    parent = admit_dense_files(dense)
    torch.set_num_threads(1)
    with safe_open(dense / "model.safetensors", framework="pt", device="cpu") as source:
        weight = source.get_tensor(TENSOR)
    require(weight.shape == (ROWS, WIDTH) and weight.dtype == torch.bfloat16,
            "expected the pinned BF16 LFM2 layer-0 w3 in [output, input] order")
    source_digest = sha256(weight.view(torch.int16).numpy().astype("<i2").tobytes()).hexdigest()
    weight = weight.float()
    require(torch.isfinite(weight).all().item(), "nonfinite parent projection")

    # A multirow and a single-row fixture, independent of any prompt or case split.
    index = np.arange(3 * WIDTH).reshape(3, WIDTH)
    activations = ((index * 17 + index // 13) % 97 - 48).astype(np.float32) / np.float32(64)
    sign = signs(torch, WIDTH, weight.device)
    rotated = rotate(torch, torch.from_numpy(activations), sign).numpy()
    independent = real_oracle.rotate_signed_hadamard(activations)
    np.testing.assert_array_equal(rotated, independent)
    rotated_weight = rotate(torch, weight, sign)
    np.testing.assert_array_equal(rotated_weight[:3].numpy(),
                                  real_oracle.rotate_signed_hadamard(weight[:3].numpy()))
    dense_values = activations @ weight.numpy().T
    np.testing.assert_allclose(rotated @ rotated_weight.numpy().T, dense_values, rtol=0, atol=2e-5)

    # Uniform weighting is the unrecovered control. No calibration cases enter this export.
    codes, scales = fit(torch, rotated_weight.reshape(-1, GROUP), torch.ones(GROUP))
    encoded = encode_blocks(np, codes, scales)
    unpacked, stored_scales = decode_blocks(np, encoded)
    np.testing.assert_array_equal(unpacked, codes.numpy())
    np.testing.assert_array_equal(stored_scales.view("<u2"), scales.numpy().view("<u2"))
    payload = encoded.tobytes()
    require(len(payload) == PACKED_BYTES, "PTQ1_0 byte count differs")
    options = {"out_features": ROWS, "in_features": WIDTH}
    oracle = real_oracle.project_w3(activations, payload, **options)
    dequantized = real_oracle.project_dense_oracle(activations, payload, **options)
    np.testing.assert_allclose(oracle, dequantized, rtol=0, atol=2e-5)

    output.mkdir(exist_ok=False)
    artifacts = {}
    for name, data in {"w3.ptq1": payload, "rotated-input.f32": rotated.astype("<f4").tobytes(),
                       "expected-output.f32": oracle.astype("<f4").tobytes()}.items():
        path = output / name
        with path.open("xb") as stream:
            stream.write(data)
        artifacts[name] = identity(path)
    write(output / "export.json", {
        "schema": "candle.lfm25-230m-w3-export.v1", "repo": DENSE_REPO, "revision": DENSE,
        "tensor": TENSOR, "shape": [ROWS, WIDTH], "parent_files": parent,
        "source_tensor_sha256": source_digest,
        "packing": "PTQ1_0 row-major, uniform-weight fit, 512-wide signed Hadamard",
        "arithmetic": "F32 rotation, Q8_0 activation, F16 block scales",
        "dense_to_unrecovered_projection_rmse": float(np.sqrt(np.mean((dense_values - oracle)**2))),
        "packed_to_dequantized_max_abs": float(np.max(np.abs(oracle - dequantized))),
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__}, "artifacts": artifacts,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.dense, args.output)
