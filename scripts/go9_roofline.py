"""Useful dense FLOPs per rtvl2seo board and ideal seconds on the measured RTX 5090."""

# Each rate is FLOPs/s (multiply-add = 2), measured with register-resident MMA.
BF16 = 253.4e12
INT8 = 1010.3e12
FP8 = 508.1e12  # regular E4M3 MMA, FP32 accumulation
MXFP8 = 1005.9e12
NVFP4 = 2018.6e12

CELLS, CHANNELS, HIDDEN, LAYERS = 81, 192, 512, 4
PROJECTIONS = LAYERS * 2 * CELLS * 4 * CHANNELS**2  # Q, K, V and O
FFN = LAYERS * 6 * CELLS * CHANNELS * HIDDEN  # gate, up and down
ATTENTION = LAYERS * 4 * CELLS**2 * CHANNELS  # QK and PV
STEM = 2 * CELLS * 9 * 18 * CHANNELS
HEADS = 2 * (CELLS * CHANNELS * 144 + 96 * 48 + CELLS * 48 * 10 + 96 * 10 + 96 * 128 + 128 * 9)
TRUNK_LINEAR = PROJECTIONS + FFN
FORWARD = STEM + TRUNK_LINEAR + ATTENTION + HEADS
UPDATE = 3 * FORWARD - STEM  # binary observations have no input gradient


def training_roofline(mode):
    """Return useful FLOPs and ideal seconds, including both backward products."""
    if mode in ("xla", "fused_bf16", "persistent_bf16"):
        return UPDATE, UPDATE / BF16
    if mode in ("int8", "int8_fused", "int8_fused_core"):
        return UPDATE, 3 * TRUNK_LINEAR / INT8 + (2 * STEM + 3 * (HEADS + ATTENTION)) / BF16
    if mode == "int8_switchback":
        return UPDATE, 2 * TRUNK_LINEAR / INT8 + (UPDATE - 2 * TRUNK_LINEAR) / BF16
    forward_fp4 = {"nvfp4": TRUNK_LINEAR, "mxfp8": 0, "nvfp4_ffn_l3": 3 * FFN // 4}[mode]
    seconds = (2 * STEM + 3 * (HEADS + ATTENTION)) / BF16
    seconds += forward_fp4 / NVFP4 + (3 * TRUNK_LINEAR - forward_fp4) / MXFP8
    return UPDATE, seconds


def inference_roofline(mode):
    """Return useful FLOPs and ideal seconds with a peak for each instruction type."""
    if mode == "xla":
        return FORWARD, FORWARD / BF16
    seconds = (STEM + HEADS) / BF16  # small FP32 head products charged at BF16
    if mode == "int8":
        # Its sparse SIMT stem is normalized to the same dense BF16 work for comparison.
        return FORWARD, seconds + TRUNK_LINEAR / INT8 + ATTENTION / FP8
    fp4_work = {
        "nvfp4": TRUNK_LINEAR,
        "nvfp4_rtn": TRUNK_LINEAR,
        "nvfp4_l3": 3 * TRUNK_LINEAR // 4,
        "nvfp4_ffn": FFN,
        "nvfp4_ffn_l3": 3 * FFN // 4,
        "mxfp8": 0,
    }[mode]
    return FORWARD, seconds + fp4_work / NVFP4 + (TRUNK_LINEAR - fp4_work + ATTENTION) / MXFP8
