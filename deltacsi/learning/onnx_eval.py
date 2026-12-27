"""Offline check for the original pair of detector/localizer ONNX exports."""

import argparse

import numpy as np
import onnxruntime as ort

# ======================== 配置（与 notebook 保持一致） ========================
S1_STEP = 12  # Stage 1 (detection) 子载波步长
S2_STEP = S1_STEP  # Stage 2 (localization) 子载波步长
SUBCARRIER_START = 0

SEQ_LENGTH = 64

# 归一化范围（定位坐标）
X_MIN, X_MAX = 1.0, 3.0
Y_MIN, Y_MAX = 1.0, 4.0

# Phase filter（可选）
PHASE_VAR_FILTER = False
PHASE_VAR_THRESH = 3.0


def preprocess_stage_data(raw_data: np.ndarray, raw_labels: np.ndarray, step: int):
    """Extract amplitude / phase features and return (X_amp, X_phase, y_raw)."""
    data_proc = raw_data.view(np.int8).astype(np.float32)
    img = data_proc[..., 0::2]
    real = data_proc[..., 1::2]

    amp = np.sqrt(real**2 + img**2)

    z = (real + 1j * img).astype(np.complex64)
    pd_01 = np.angle(z[:, 0, :, :] * np.conj(z[:, 1, :, :]))
    pd_02 = np.angle(z[:, 0, :, :] * np.conj(z[:, 2, :, :]))
    phase_diff = np.stack([pd_01, pd_02], axis=1).astype(np.float32)

    amp = amp[..., SUBCARRIER_START::step]
    phase_diff = phase_diff[..., SUBCARRIER_START::step]

    X_amp = amp.transpose(0, 2, 1, 3).reshape(amp.shape[0], SEQ_LENGTH, -1)
    X_phase = phase_diff.transpose(0, 2, 1, 3).reshape(phase_diff.shape[0], SEQ_LENGTH, -1)
    y_raw = raw_labels.astype(np.float32)

    return X_amp, X_phase, y_raw


def compute_norm_stats(x_amp: np.ndarray):
    """Return mean/std values for amplitude normalization."""
    mean = x_amp.mean()
    std = x_amp.std()
    return mean, std


def normalize_amp(x_amp: np.ndarray, mean: float, std: float):
    return (x_amp - mean) / (std + 1e-6)


def denorm_coords(normed: np.ndarray):
    out = normed.copy()
    out[:, 0] = out[:, 0] * (X_MAX - X_MIN) + X_MIN
    out[:, 1] = out[:, 1] * (Y_MAX - Y_MIN) + Y_MIN
    return out


def load_onnx_session(path: str, use_cuda: bool = True) -> ort.InferenceSession:
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
    )
    return ort.InferenceSession(path, providers=providers)


def run_detector(session: ort.InferenceSession, x_amp_s1: np.ndarray) -> (np.ndarray, np.ndarray):
    """返回 logits 和 softmax 置信度"""
    out = session.run(None, {"x_amp_s1": x_amp_s1.astype(np.float32)})
    logits = out[0]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    return logits, probs


def run_localizer(
    session: ort.InferenceSession,
    x_amp_s2: np.ndarray,
    x_phase_s2: np.ndarray,
    type_conf: np.ndarray,
) -> np.ndarray:
    out = session.run(
        None,
        {
            "x_amp_s2": x_amp_s2.astype(np.float32),
            "x_phase_s2": x_phase_s2.astype(np.float32),
            "type_conf": type_conf.astype(np.float32),
        },
    )
    return out[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--det-onnx", required=True)
    parser.add_argument("--loc-onnx", required=True)
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--mean", type=float, required=True, help="training amplitude mean")
    parser.add_argument("--std", type=float, required=True, help="training amplitude std")
    args = parser.parse_args()
    if not args.std > 0:
        parser.error("--std must be positive")
    data_path, label_path = args.data, args.label
    det_onnx, loc_onnx, use_cuda = args.det_onnx, args.loc_onnx, args.cuda
    test_idxs = [args.idx]
    # --- load data ---
    raw_data = np.load(data_path)
    raw_label = np.load(label_path)

    # --- preprocess ---
    X_amp_s1, _, y_raw = preprocess_stage_data(raw_data, raw_label, S1_STEP)
    X_amp_s2, X_phase_s2, _ = preprocess_stage_data(raw_data, raw_label, S2_STEP)

    if not 0 <= args.idx < len(raw_data):
        parser.error("--idx outside dataset")
    s1_mean, s1_std = args.mean, args.std
    s2_mean, s2_std = args.mean, args.std

    # --- ONNX sessions ---
    det_sess = load_onnx_session(det_onnx, use_cuda=use_cuda)
    loc_sess = load_onnx_session(loc_onnx, use_cuda=use_cuda)

    print("=== ONNX 推理测试 ===")
    for idx in test_idxs:
        if idx >= len(X_amp_s1):
            continue

        x_amp_s1 = normalize_amp(X_amp_s1[[idx]], s1_mean, s1_std)
        x_amp_s2 = normalize_amp(X_amp_s2[[idx]], s2_mean, s2_std)
        x_phase_s2 = X_phase_s2[[idx]] / np.pi

        logits, probs = run_detector(det_sess, x_amp_s1)
        pred_type = int(np.argmax(probs, axis=1)[0])

        gt_type = int(raw_label[idx, 2])
        gt_coords = raw_label[idx, :2].tolist()

        print(f"--- idx={idx} ---")
        print(f"GT 类型: {gt_type}  (0=NoTarget, 1=Small, 2=Large)   |   预测类型: {pred_type}")
        print("GT 坐标 (米):", gt_coords)
        print("置信度:", probs[0].tolist())

        if pred_type > 0:
            pred_coords_norm = run_localizer(loc_sess, x_amp_s2, x_phase_s2, probs)
            pred_coords_m = denorm_coords(pred_coords_norm)
            pred_m = pred_coords_m[0].tolist()
            print("预测坐标 (归一化):", pred_coords_norm[0].tolist())
            print("预测坐标 (米):", pred_m)

            # 计算定位误差（仅在存在真实目标时有意义）
            if gt_type > 0:
                err = float(np.linalg.norm(np.array(pred_m) - np.array(gt_coords)))
                print(f"定位误差 (米): {err:.4f}")
            else:
                print("GT 为无目标，未计算定位误差。")
        else:
            print("未检测到目标，跳过定位。")


if __name__ == "__main__":
    main()
