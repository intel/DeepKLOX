# Conv3d

BF16 conv3d forward for video-VAE decoders on Intel GPU D-Series (formerly Crescent Island) (Xe3P): a 3x3 spatial kernel with a temporal size of 3 or 1,
stride 1, dilation 1, groups 1, FP32 accumulation and one rounding to BF16.

## API

```python
import deepklox

# channels-last activations ([N, C, T, H, W] in channels_last_3d)
w_cl = deepklox.conv3d_cl_prepare_weight(conv.weight)            # once per layer
y = deepklox.conv3d_cl(x, w_cl, conv.bias, kd=3, padding=1, cout=conv.out_channels)

# channels-first activations (contiguous NCDHW, or an NCHW batch with kd=1)
w_cf = deepklox.conv3d_cf_prepare_weight(conv.weight)
y = deepklox.conv3d_cf(x, w_cf, conv.bias, kd=3, padding=1)
```

- `padding` (0 or 1) is the spatial zero padding, applied by the loads: no padded copy of the input.
- The temporal input is `[zero_frames zeros | x_prev | x]`: a causal conv passes its cached frames as `x_prev`
  instead of concatenating them (`zero_frames` replaces zero front padding).
- `conv3d_cl` can add a `residual` (output shape and layout) before the rounding; bias may be BF16 or FP32.
- `conv3d_cl_supported` / `conv3d_cf_supported` tell whether a call is inside the contract; calls outside it raise.

## Numerics

- `conv3d_cl` sums over 32-channel chunks, then the 27 taps; on the Wan2.2 VAE decoder shapes it is bit-identical to
  oneDNN with channels-last tensors.
- `conv3d_cf` sums in oneDNN's channels-first order (16-channel block, then kd, kh, kw, 16 channels per DPAS step) and
  is bit-identical to `F.conv3d` / `F.conv2d` on channels-first tensors on the decoder shapes (tested in full scope).
  oneDNN may use another algorithm on very small shapes, where results can differ in the last bit.

## Limits

Cin a multiple of 32 (`conv3d_cl`) or 16 (`conv3d_cf`); any Cout. Channel planes (`conv3d_cf`) a multiple of 16 bytes
below 16 MiB; with padding 1, channels-first rows must start 64-byte aligned (W * 2 bytes a multiple of 64), with
padding 0 W must be even. Block-2D surfaces bound the sizes: packed weight rows (`conv3d_cl`: Cout, `conv3d_cf`:
kd*9*Cin elements), Cin (`conv3d_cl`) and W (`conv3d_cf`) below 2^23 elements. `out` must not overlap the inputs
(`conv3d_cl` allows `residual` to be `out` itself).

## Benchmark

```bash
python benchmarks/benchmark_conv3d.py --layout both --impl both
```
