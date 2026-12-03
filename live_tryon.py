"""Live virtual try-on pipeline combining Webcam, MediaPipe Pose, U-Net/Parsing, GMM, and TOM."""

import argparse
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
GMM_DIR = ROOT / "GMM"
if str(GMM_DIR) not in sys.path:
    sys.path.insert(0, str(GMM_DIR))

from network import GMM, UnetGenerator, load_checkpoint  # noqa: E402

TARGET_W = 192
TARGET_H = 256
POSE_RADIUS = 5

# Map OpenPose 18-keypoint order to MediaPipe Pose 33-landmark indices (index 1 = Neck is computed).
OPENPOSE_TO_MEDIAPIPE = {
    0: 0,    # Nose
    2: 12,   # RShoulder
    3: 14,   # RElbow
    4: 16,   # RWrist
    5: 11,   # LShoulder
    6: 13,   # LElbow
    7: 15,   # LWrist
    8: 24,   # RHip
    9: 26,   # RKnee
    10: 28,  # RAnkle
    11: 23,  # LHip
    12: 25,  # LKnee
    13: 27,  # LAnkle
    14: 5,   # REye
    15: 2,   # LEye
    16: 8,   # REar
    17: 7,   # LEar
}


def get_gmm_config(checkpoint_path: Path):
    if checkpoint_path.exists():
        sd = torch.load(checkpoint_path, map_location="cpu")
        w_b = sd.get("extractionB.model.0.weight")
        b_nc = w_b.shape[1] if (w_b is not None and w_b.dim() == 4) else 3
        last_norm = "extractionA.model.17.weight" in sd
        strict = "gridGen.grid_X" in sd
        return b_nc, last_norm, strict
    return 3, True, True


def get_tom_input_nc(checkpoint_path: Path) -> int:
    if checkpoint_path.exists():
        sd = torch.load(checkpoint_path, map_location="cpu")
        w = sd.get("model.model.0.weight")
        if w is not None and w.dim() == 4:
            return w.shape[1]
    return 26


def load_optional_cloth_seg(weights_path: Path):
    """Load cloths_segments U-Net if both checkpoint and dependencies exist."""
    if not weights_path.exists():
        return None, None
    try:
        from cloths_segments.run import load_model as load_seg_model, predict_soft

        return load_seg_model(weights_path), predict_soft
    except Exception as exc:
        print(f"[INFO] Optional cloths_segments U-Net unavailable ({exc}); using MediaPipe segmentation.")
        return None, None


def rgb_to_norm_tensor(rgb_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert HxWx3 uint8 RGB image to [1, 3, H, W] float tensor in [-1, 1]."""
    arr = rgb_uint8.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def mask_to_tensor(mask_01: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert HxW float/uint8 [0, 1] mask to [1, 1, H, W] float tensor."""
    return torch.from_numpy(mask_01.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)


def load_garments(
    viton_cloth_dir: Path,
    viton_mask_dir: Path,
    dresses_dir: Path,
    device: torch.device,
    limit: int = 10,
):
    """Preload garments from RGBA dresses/ and/or GMM/data/test/{cloth,cloth-mask}."""
    garments = []

    if dresses_dir.exists():
        for png_path in sorted(dresses_dir.glob("*.png")):
            rgba = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
                continue
            alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
            bgr = rgba[:, :, :3].astype(np.float32)
            white_bg = bgr * alpha + 255.0 * (1.0 - alpha)
            rgb = cv2.cvtColor(white_bg.astype(np.uint8), cv2.COLOR_BGR2RGB)
            rgb_rs = cv2.resize(rgb, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
            mask_rs = cv2.resize(
                (rgba[:, :, 3] >= 128).astype(np.float32),
                (TARGET_W, TARGET_H),
                interpolation=cv2.INTER_NEAREST,
            )
            thumb = cv2.resize(white_bg.astype(np.uint8), (64, 85))
            garments.append({
                "name": png_path.stem,
                "cloth": rgb_to_norm_tensor(rgb_rs, device),
                "mask": mask_to_tensor(mask_rs, device),
                "thumb": thumb,
            })

    if viton_cloth_dir.exists() and viton_mask_dir.exists():
        for cloth_path in sorted(viton_cloth_dir.glob("*.jpg")):
            if len(garments) >= limit:
                break
            mask_path = viton_mask_dir / cloth_path.name
            if not mask_path.exists():
                continue
            c_rgb = np.array(
                Image.open(cloth_path).convert("RGB").resize((TARGET_W, TARGET_H), Image.BILINEAR)
            )
            m_gray = np.array(
                Image.open(mask_path).convert("L").resize((TARGET_W, TARGET_H), Image.NEAREST)
            )
            m_01 = (m_gray.astype(np.float32) / 255.0)
            thumb = cv2.resize(cv2.cvtColor(c_rgb, cv2.COLOR_RGB2BGR), (64, 85))
            garments.append({
                "name": cloth_path.stem,
                "cloth": rgb_to_norm_tensor(c_rgb, device),
                "mask": mask_to_tensor(m_01, device),
                "thumb": thumb,
            })

    if not garments:
        raise FileNotFoundError(
            f"No garments found in {dresses_dir} or {viton_cloth_dir}."
        )
    return garments


def compute_person_crop_box(landmarks, frame_w: int, frame_h: int):
    """Compute a 3:4 VITON-aligned bounding box (x1, y1, x2, y2) from MediaPipe landmarks."""
    l_sho, r_sho = landmarks[11], landmarks[12]
    sx1, sy1 = l_sho.x * frame_w, l_sho.y * frame_h
    sx2, sy2 = r_sho.x * frame_w, r_sho.y * frame_h

    shoulder_w = max(float(np.hypot(sx1 - sx2, sy1 - sy2)), 48.0)
    neck_x = 0.5 * (sx1 + sx2)
    neck_y = 0.5 * (sy1 + sy2)

    # Match median VITON test framing: shoulder_w / W ≈ 0.404, neck_y / H ≈ 0.331
    crop_w = shoulder_w / 0.404
    crop_h = crop_w * (TARGET_H / float(TARGET_W))

    x1 = int(round(neck_x - 0.50 * crop_w))
    y1 = int(round(neck_y - 0.331 * crop_h))
    x2 = int(round(x1 + crop_w))
    y2 = int(round(y1 + crop_h))
    return x1, y1, x2, y2


def extract_padded_crop(img: np.ndarray, box, border_value=0):
    """Extract box (x1, y1, x2, y2) with constant padding if box extends outside img."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)
    if pad_l or pad_t or pad_r or pad_b:
        img = cv2.copyMakeBorder(
            img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=border_value
        )
        x1 += pad_l
        x2 += pad_l
        y1 += pad_t
        y2 += pad_t
    return img[y1:y2, x1:x2]


def build_head_mask(landmarks, person_mask_rs: np.ndarray, box, frame_w: int, frame_h: int) -> np.ndarray:
    """Approximate the VITON head+hair mask inside the 192x256 crop."""
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    def to_crop(lm):
        return (lm.x * frame_w - x1) * TARGET_W / bw, (lm.y * frame_h - y1) * TARGET_H / bh

    nx, ny = to_crop(landmarks[0])
    l_shx, l_shy = to_crop(landmarks[11])
    r_shx, r_shy = to_crop(landmarks[12])
    shoulder_y = 0.5 * (l_shy + r_shy)
    shoulder_w = max(abs(l_shx - r_shx), 24.0)

    # Keep person segmentation above the chin/neck, tapering inward near shoulders so collar isn't clipped flat
    chin_y = ny + 0.36 * shoulder_w
    neck_cut_y = int(np.clip(min(chin_y, shoulder_y - 0.10 * shoulder_w), 0, TARGET_H))
    head_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.float32)

    hx_min = int(max(0, nx - 0.48 * shoulder_w))
    hx_max = int(min(TARGET_W, nx + 0.48 * shoulder_w))
    head_mask[:neck_cut_y, hx_min:hx_max] = person_mask_rs[:neck_cut_y, hx_min:hx_max]

    # Smooth oval for face + upper neck
    face_center = (int(np.clip(nx, 0, TARGET_W - 1)), int(np.clip(ny + 0.08 * shoulder_w, 0, TARGET_H - 1)))
    axes = (max(10, int(0.24 * shoulder_w)), max(12, int(0.36 * shoulder_w)))
    cv2.ellipse(head_mask, face_center, axes, 0, 0, 360, 1.0, -1)
    return np.clip(head_mask, 0.0, 1.0)


def clean_person_mask(mask_full: np.ndarray) -> np.ndarray:
    """Keep only the largest connected person component to remove stray background blobs."""
    binary = (mask_full > 0.45).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        binary = (labels == largest).astype(np.float32)
    else:
        binary = binary.astype(np.float32)
    return binary


def find_warped_garment_anchors(wm: np.ndarray):
    """Extract (r_shoulder, l_shoulder, torso_hem, torso_w, torso_h) from a 192x256 warped mask."""
    m = (wm > 0.4).astype(np.uint8)
    ys, xs = np.where(m > 0)
    if len(xs) < 100:
        return None
    gy_min, gy_max = int(ys.min()), int(ys.max())
    gh = max(1, gy_max - gy_min)
    x_mid = int(np.median(xs))

    # Central horizontal run at x_mid ignores separated hanging sleeves
    ls_x, rs_x = [], []
    for y in range(gy_min + int(0.35 * gh), gy_min + int(0.85 * gh)):
        row = m[y]
        if row[x_mid] == 0:
            continue
        lx, rx = x_mid, x_mid
        while lx > 0 and row[lx - 1] > 0:
            lx -= 1
        while rx < TARGET_W - 1 and row[rx + 1] > 0:
            rx += 1
        ls_x.append(lx)
        rs_x.append(rx)
    if not ls_x:
        return None

    tl = float(np.median(ls_x))
    tr = float(np.median(rs_x))
    tw = max(20.0, tr - tl)

    def top_y(cx):
        xa, xb = max(0, int(cx - 5)), min(TARGET_W, int(cx + 6))
        sub = m[gy_min:gy_min + int(0.4 * gh), xa:xb].max(axis=1)
        hit = np.where(sub > 0)[0]
        return float(gy_min + hit[0]) if len(hit) else float(gy_min + 0.08 * gh)

    gr_x = tl - 0.04 * tw
    gl_x = tr + 0.04 * tw
    gr_y = top_y(gr_x)
    gl_y = top_y(gl_x)
    g_neck = np.array([0.5 * (gr_x + gl_x), 0.5 * (gr_y + gl_y)], dtype=np.float32)

    xm = int(np.clip(round(0.5 * (tl + tr)), 0, TARGET_W - 1))
    torso_ys = np.where(m[:, xm] > 0)[0]
    g_hip_y = float(torso_ys[-1]) if len(torso_ys) else float(gy_max)
    g_hip = np.array([0.5 * (tl + tr), g_hip_y], dtype=np.float32)

    return (
        np.array([gr_x, gr_y], dtype=np.float32),
        np.array([gl_x, gl_y], dtype=np.float32),
        g_hip,
        tw,
        max(20.0, float(np.linalg.norm(g_hip - g_neck))),
    )


def snap_warped_to_pose(wb: np.ndarray, wm: np.ndarray, landmarks, box, fw: int, fh: int):
    """Snap GMM-warped garment onto exact live MediaPipe shoulder and torso landmarks."""
    anc = find_warped_garment_anchors(wm)
    if anc is None:
        return wb, wm
    g_rs, g_ls, g_hip, g_tw, g_th = anc

    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)

    def to_crop(i):
        return np.array(
            [(landmarks[i].x * fw - x1) * TARGET_W / bw, (landmarks[i].y * fh - y1) * TARGET_H / bh],
            dtype=np.float32,
        )

    p_rs, p_ls = to_crop(12), to_crop(11)
    p_rh, p_lh = to_crop(24), to_crop(23)
    sho_vec = p_ls - p_rs
    sho_w = max(float(np.linalg.norm(sho_vec)), 20.0)

    if landmarks[23].visibility > 0.35 and landmarks[24].visibility > 0.35:
        p_hip_mid = 0.5 * (p_rh + p_lh)
    else:
        down = np.array([-sho_vec[1], sho_vec[0]], dtype=np.float32) / sho_w
        if down[1] < 0:
            down = -down
        p_hip_mid = 0.5 * (p_rs + p_ls) + down * (1.8 * sho_w)

    neck_mid = 0.5 * (p_rs + p_ls)
    torso_dir = p_hip_mid - neck_mid
    torso_len = max(float(np.linalg.norm(torso_dir)), 1.2 * sho_w)
    torso_unit = torso_dir / torso_len

    # Lift shoulder targets slightly above joint center onto shoulder ridge and pad outward 12%
    lift = torso_unit * (0.12 * sho_w)
    dst_rs = p_rs - 0.12 * sho_vec - lift
    dst_ls = p_ls + 0.12 * sho_vec - lift
    dst_neck = 0.5 * (dst_rs + dst_ls)

    dst_th = np.clip((g_th / max(1.0, g_tw)) * (sho_w * 1.18), 0.72 * torso_len, 1.18 * torso_len)
    dst_hip = dst_neck + torso_unit * dst_th

    src_tri = np.array([g_rs, g_ls, g_hip], dtype=np.float32)
    dst_tri = np.array([dst_rs, dst_ls, dst_hip], dtype=np.float32)
    mat = cv2.getAffineTransform(src_tri, dst_tri)
    wb_out = cv2.warpAffine(
        wb, mat, (TARGET_W, TARGET_H), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    wm_out = cv2.warpAffine(
        wm, mat, (TARGET_W, TARGET_H), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    return wb_out, wm_out


def build_agnostic_representation(
    frame_bgr: np.ndarray,
    person_mask_full: np.ndarray,
    landmarks,
    box,
    device: torch.device,
    cloth_seg_mask_full: np.ndarray = None,
):
    """Build 22-channel agnostic tensor [1, 22, 256, 192] + torso blend mask [256, 192]."""
    frame_h, frame_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    crop_bgr = extract_padded_crop(frame_bgr, box, border_value=(128, 128, 128))
    crop_rgb = cv2.cvtColor(
        cv2.resize(crop_bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_BGR2RGB,
    )
    im = rgb_to_norm_tensor(crop_rgb, device).squeeze(0)  # [3, 256, 192]

    pm_crop = extract_padded_crop(person_mask_full, box, border_value=0.0)
    pm_rs = cv2.resize(pm_crop, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    pm_bin = (pm_rs > 0.45).astype(np.float32)

    # 1. Blurred body shape (1 channel), matching GMM/dataset.py
    shape_small = cv2.resize(pm_bin, (TARGET_W // 16, TARGET_H // 16), interpolation=cv2.INTER_LINEAR)
    shape_blur = cv2.resize(shape_small, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    shape_t = torch.from_numpy(shape_blur * 2.0 - 1.0).unsqueeze(0).to(device)

    # 2. Head image (3 channels): im * phead - (1 - phead)
    phead_np = build_head_mask(landmarks, pm_bin, box, frame_w, frame_h)
    if cloth_seg_mask_full is not None:
        cm_crop = extract_padded_crop(cloth_seg_mask_full, box, border_value=0.0)
        cm_rs = cv2.resize(cm_crop, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
        phead_np = phead_np * (1.0 - (cm_rs > 0.5).astype(np.float32))
    phead_t = torch.from_numpy(phead_np).unsqueeze(0).to(device)
    im_h = im * phead_t - (1.0 - phead_t)

    # 3. 18-channel OpenPose keypoint heatmap
    keypoints = {}
    for op_idx, mp_idx in OPENPOSE_TO_MEDIAPIPE.items():
        lm = landmarks[mp_idx]
        if lm.visibility > 0.30:
            px = (lm.x * frame_w - x1) * TARGET_W / bw
            py = (lm.y * frame_h - y1) * TARGET_H / bh
            keypoints[op_idx] = (px, py)
    if landmarks[11].visibility > 0.30 and landmarks[12].visibility > 0.30:
        neck_x = (0.5 * (landmarks[11].x + landmarks[12].x) * frame_w - x1) * TARGET_W / bw
        neck_y = (0.5 * (landmarks[11].y + landmarks[12].y) * frame_h - y1) * TARGET_H / bh
        keypoints[1] = (neck_x, neck_y)

    pose_map = np.full((18, TARGET_H, TARGET_W), -1.0, dtype=np.float32)
    r = POSE_RADIUS
    for idx in range(18):
        if idx in keypoints:
            px, py = keypoints[idx]
            x_a = max(0, int(round(px - r)))
            x_b = min(TARGET_W, int(round(px + r + 1)))
            y_a = max(0, int(round(py - r)))
            y_b = min(TARGET_H, int(round(py + r + 1)))
            if x_a < x_b and y_a < y_b:
                pose_map[idx, y_a:y_b, x_a:x_b] = 1.0
    pose_t = torch.from_numpy(pose_map).to(device)

    agnostic = torch.cat([shape_t, im_h, pose_t], dim=0).unsqueeze(0)  # [1, 22, 256, 192]
    # Keep original sharp head/face untouched while allowing garment on torso/arms
    head_excl_mask = np.clip(1.0 - phead_np, 0.0, 1.0)
    return agnostic, head_excl_mask


def run_gmm_tom(gmm, tom, agnostic, garment, gmm_b_nc: int, tom_in_nc: int):
    """Run GMM -> Warped Garment/Mask -> TOM -> Final Try-On tensor."""
    cloth = garment["cloth"]
    mask = garment["mask"]
    with torch.no_grad():
        grid, _ = gmm(agnostic, mask if gmm_b_nc == 1 else cloth)
        warped_cloth = F.grid_sample(cloth, grid, padding_mode="border", align_corners=False)
        warped_mask = F.grid_sample(mask, grid, padding_mode="zeros", align_corners=False)

        tom_input = (
            torch.cat([agnostic, warped_cloth, warped_mask], dim=1)
            if tom_in_nc == 26
            else torch.cat([agnostic, warped_cloth], dim=1)
        )
        outputs = tom(tom_input)
        p_rendered, m_composite = torch.split(outputs, 3, dim=1)
        p_rendered = torch.tanh(p_rendered)
        m_composite = torch.sigmoid(m_composite)
        p_tryon = warped_cloth * m_composite + p_rendered * (1.0 - m_composite)

    tryon_rgb = (
        ((p_tryon[0].clamp(-1, 1) + 1.0) * 127.5)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )
    warped_rgb = (
        ((warped_cloth[0].clamp(-1, 1) + 1.0) * 127.5)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )
    warped_m = warped_mask[0, 0].clamp(0, 1).cpu().numpy()
    comp_m = m_composite[0, 0].clamp(0, 1).cpu().numpy()
    return (
        cv2.cvtColor(tryon_rgb, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2BGR),
        warped_m,
        comp_m,
    )


def blend_tryon_onto_frame(
    frame_bgr: np.ndarray,
    tryon_bgr_192x256: np.ndarray,
    head_excl_mask_192x256: np.ndarray,
    warped_mask_192x256: np.ndarray,
    comp_mask_192x256: np.ndarray,
    box,
) -> np.ndarray:
    """Blend only the warped+shaded garment smoothly onto the full webcam frame."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    # Erode warped mask by 2px to remove white flat-lay edge halo, then feather softly
    wm_eroded = cv2.erode((warped_mask_192x256 > 0.45).astype(np.float32), np.ones((3, 3), np.uint8), iterations=2)
    garment_alpha = np.clip(wm_eroded * np.clip(comp_mask_192x256 * 1.25, 0.0, 1.0), 0.0, 1.0)
    alpha_192 = np.clip(garment_alpha * head_excl_mask_192x256, 0.0, 1.0)
    alpha_192 = cv2.GaussianBlur(alpha_192.astype(np.float32), (5, 5), 0)

    tryon_resized = cv2.resize(tryon_bgr_192x256, (bw, bh), interpolation=cv2.INTER_LINEAR)
    alpha_resized = cv2.resize(alpha_192, (bw, bh), interpolation=cv2.INTER_LINEAR)[:, :, None]

    # Clip region to visible frame bounds
    fx1, fy1 = max(0, x1), max(0, y1)
    fx2, fy2 = min(w, x2), min(h, y2)
    if fx1 >= fx2 or fy1 >= fy2:
        return frame_bgr

    cx1, cy1 = fx1 - x1, fy1 - y1
    cx2, cy2 = cx1 + (fx2 - fx1), cy1 + (fy2 - fy1)

    out = frame_bgr.copy()
    roi = out[fy1:fy2, fx1:fx2].astype(np.float32)
    fg = tryon_resized[cy1:cy2, cx1:cx2].astype(np.float32)
    a = alpha_resized[cy1:cy2, cx1:cx2]
    out[fy1:fy2, fx1:fx2] = np.clip(a * fg + (1.0 - a) * roi, 0, 255).astype(np.uint8)
    return out


class AsyncTryOnWorker:
    """Run GMM + TOM asynchronously so the camera UI stays responsive on CPU."""

    def __init__(self, gmm, tom, gmm_b_nc: int, tom_in_nc: int):
        self.gmm = gmm
        self.tom = tom
        self.gmm_b_nc = gmm_b_nc
        self.tom_in_nc = tom_in_nc
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.stop_flag = False
        self.pending = None
        self.latest_result = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, agnostic, torso_mask, garment, box, garment_idx: int):
        with self.lock:
            self.pending = (agnostic, torso_mask, garment, box, garment_idx)
        self.event.set()

    def get_latest(self):
        with self.lock:
            return self.latest_result

    def _run(self):
        while not self.stop_flag:
            self.event.wait(timeout=0.1)
            self.event.clear()
            with self.lock:
                job = self.pending
                self.pending = None
            if job is None:
                continue
            agnostic, torso_mask, garment, box, garment_idx = job
            tryon_bgr, warped_bgr, warped_m, comp_m = run_gmm_tom(
                self.gmm, self.tom, agnostic, garment, self.gmm_b_nc, self.tom_in_nc
            )
            with self.lock:
                self.latest_result = (tryon_bgr, warped_bgr, warped_m, comp_m, torso_mask, box, garment_idx)

    def close(self):
        self.stop_flag = True
        self.event.set()
        self.thread.join(timeout=1.0)


def draw_ui(frame: np.ndarray, garments, selected_idx: int, pose_ok: bool, fps: float, warped_bgr=None):
    """Draw clickable garment thumbnails and status HUD."""
    thumb_rects = []
    x = 12
    y = 12
    for i, g in enumerate(garments):
        th = g["thumb"]
        th_h, th_w = th.shape[:2]
        if x + th_w + 12 > frame.shape[1]:
            break
        frame[y:y + th_h, x:x + th_w] = th
        color = (0, 255, 0) if i == selected_idx else (200, 200, 200)
        cv2.rectangle(frame, (x, y), (x + th_w, y + th_h), color, 2 if i == selected_idx else 1)
        cv2.putText(frame, str(i + 1), (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        thumb_rects.append((x, y, x + th_w, y + th_h, i))
        x += th_w + 8

    if warped_bgr is not None:
        inset = cv2.resize(warped_bgr, (96, 128))
        ih, iw = inset.shape[:2]
        ix = frame.shape[1] - iw - 12
        iy = 12
        frame[iy:iy + ih, ix:ix + iw] = inset
        cv2.rectangle(frame, (ix, iy), (ix + iw, iy + ih), (255, 200, 0), 2)
        cv2.putText(frame, "Warped", (ix + 4, iy + ih - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)

    hud = (
        f"Dress: {garments[selected_idx]['name']} | Pose: {'ON' if pose_ok else '--'} | "
        f"FPS: {fps:.1f} | [1-9/Click] Select  [N/P] Next/Prev  [W] Warp  [S] Save  [Q] Quit"
    )
    cv2.rectangle(frame, (0, frame.shape[0] - 28), (frame.shape[1], frame.shape[0]), (20, 20, 20), -1)
    cv2.putText(frame, hud, (10, frame.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)
    return thumb_rects


def parse_args():
    parser = argparse.ArgumentParser(description="Live Virtual Try-On (MediaPipe + GMM + TOM)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--image", type=str, default="", help="Optional single image path for offline test")
    parser.add_argument("--output", type=str, default="tryon_output.png", help="Output image path in --image mode")
    parser.add_argument("--gmm_ckpt", type=str, default=str(ROOT / "models" / "gmm_final.pth"))
    parser.add_argument("--tom_ckpt", type=str, default=str(ROOT / "models" / "tom_final.pth"))
    parser.add_argument("--pose_model", type=str, default=str(ROOT / "models" / "pose_landmarker_heavy.task"))
    parser.add_argument("--seg_ckpt", type=str, default=str(ROOT / "model" / "best.ckpt"))
    parser.add_argument("--dress_idx", type=int, default=1, help="Initial dress index (0-based)")
    parser.add_argument("--limit_dresses", type=int, default=9, help="Max garments to preload")
    parser.add_argument("--no_flip", action="store_true", help="Disable horizontal mirror flip on webcam")
    parser.add_argument("--sync", action="store_true", help="Run GMM+TOM synchronously instead of background thread")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    gmm_ckpt = Path(args.gmm_ckpt)
    tom_ckpt = Path(args.tom_ckpt)
    pose_model_path = Path(args.pose_model)
    if not pose_model_path.exists():
        raise FileNotFoundError(f"Pose model not found: {pose_model_path}")

    gmm_b_nc, gmm_last_norm, gmm_strict = get_gmm_config(gmm_ckpt)
    gmm = GMM(
        SimpleNamespace(fine_height=TARGET_H, fine_width=TARGET_W, grid_size=5),
        extract_b_nc=gmm_b_nc,
        last_norm=gmm_last_norm,
    ).to(device)
    load_checkpoint(gmm, str(gmm_ckpt), strict=gmm_strict)
    gmm.eval()

    tom_in_nc = get_tom_input_nc(tom_ckpt)
    tom = UnetGenerator(tom_in_nc, 4, 6, ngf=64, norm_layer=nn.InstanceNorm2d).to(device)
    load_checkpoint(tom, str(tom_ckpt))
    tom.eval()

    seg_model, predict_soft_fn = load_optional_cloth_seg(Path(args.seg_ckpt))

    garments = load_garments(
        GMM_DIR / "data" / "test" / "cloth",
        GMM_DIR / "data" / "test" / "cloth-mask",
        ROOT / "dresses",
        device,
        limit=args.limit_dresses,
    )
    selected_idx = max(0, min(args.dress_idx, len(garments) - 1))
    print(f"[INFO] Loaded {len(garments)} garments. Starting with '{garments[selected_idx]['name']}'.")

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    # Offline single-image test mode
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        opts = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model_path)),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            output_segmentation_masks=True,
        )
        with PoseLandmarker.create_from_options(opts) as landmarker:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect(mp.Image(mp.ImageFormat.SRGB, data=rgb))
            if not res.pose_landmarks or not res.segmentation_masks:
                raise RuntimeError("No person/pose detected in input image.")
            pm = clean_person_mask(res.segmentation_masks[0].numpy_view().copy())
            cm_seg = predict_soft_fn(seg_model, rgb) if seg_model is not None else None
            box = compute_person_crop_box(res.pose_landmarks[0], frame.shape[1], frame.shape[0])
            agnostic, torso_mask = build_agnostic_representation(
                frame, pm, res.pose_landmarks[0], box, device, cm_seg
            )
            tryon_bgr, _, warped_m, comp_m = run_gmm_tom(
                gmm, tom, agnostic, garments[selected_idx], gmm_b_nc, tom_in_nc
            )
            tryon_bgr, warped_m = snap_warped_to_pose(
                tryon_bgr, warped_m, res.pose_landmarks[0], box, frame.shape[1], frame.shape[0]
            )
            out = blend_tryon_onto_frame(frame, tryon_bgr, torso_mask, warped_m, comp_m, box)
            cv2.imwrite(args.output, out)
            print(f"[INFO] Saved try-on image to {args.output}")
        return

    # Live webcam mode
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam {args.camera}. Run with Windows Python, not WSL.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    opts = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(pose_model_path)),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=True,
    )

    state = {"selected_idx": selected_idx, "rects": [], "show_warp": True}

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for rx1, ry1, rx2, ry2, idx in state["rects"]:
                if rx1 <= mx <= rx2 and ry1 <= my <= ry2:
                    state["selected_idx"] = idx
                    break

    win_name = "FashionNet Live Virtual Try-On"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    worker = None if args.sync else AsyncTryOnWorker(gmm, tom, gmm_b_nc, tom_in_nc)
    smooth_box = None
    last_ts = -1
    fps = 0.0
    prev_t = time.time()

    try:
        with PoseLandmarker.create_from_options(opts) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if not args.no_flip:
                    frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts_ms = max(int(time.time() * 1000), last_ts + 1)
                last_ts = ts_ms
                res = landmarker.detect_for_video(mp.Image(mp.ImageFormat.SRGB, data=rgb), ts_ms)

                pose_ok = bool(res.pose_landmarks and res.segmentation_masks)
                warped_preview = None
                display = frame.copy()

                if pose_ok:
                    raw_box = compute_person_crop_box(res.pose_landmarks[0], frame.shape[1], frame.shape[0])
                    if smooth_box is None:
                        smooth_box = np.array(raw_box, dtype=np.float32)
                    else:
                        smooth_box = 0.65 * smooth_box + 0.35 * np.array(raw_box, dtype=np.float32)
                    box = tuple(int(round(v)) for v in smooth_box)

                    pm = clean_person_mask(res.segmentation_masks[0].numpy_view().copy())
                    cm_seg = predict_soft_fn(seg_model, rgb) if seg_model is not None else None
                    agnostic, torso_mask = build_agnostic_representation(
                        frame, pm, res.pose_landmarks[0], box, device, cm_seg
                    )
                    idx = state["selected_idx"]

                    if args.sync:
                        tryon_bgr, warped_bgr, warped_m, comp_m = run_gmm_tom(
                            gmm, tom, agnostic, garments[idx], gmm_b_nc, tom_in_nc
                        )
                        tryon_bgr, warped_m = snap_warped_to_pose(
                            tryon_bgr, warped_m, res.pose_landmarks[0], box, frame.shape[1], frame.shape[0]
                        )
                        display = blend_tryon_onto_frame(display, tryon_bgr, torso_mask, warped_m, comp_m, box)
                        warped_preview = warped_bgr
                    else:
                        worker.submit(agnostic, torso_mask, garments[idx], box, idx)
                        latest = worker.get_latest()
                        if latest is not None:
                            tryon_bgr, warped_bgr, warped_m, comp_m, _, _, _ = latest
                            snapped_bgr, snapped_m = snap_warped_to_pose(
                                tryon_bgr, warped_m, res.pose_landmarks[0], box, frame.shape[1], frame.shape[0]
                            )
                            display = blend_tryon_onto_frame(display, snapped_bgr, torso_mask, snapped_m, comp_m, box)
                            warped_preview = warped_bgr

                now = time.time()
                fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-4))
                prev_t = now

                state["rects"] = draw_ui(
                    display,
                    garments,
                    state["selected_idx"],
                    pose_ok,
                    fps,
                    warped_preview if state["show_warp"] else None,
                )
                cv2.imshow(win_name, display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                elif key == ord("n"):
                    state["selected_idx"] = (state["selected_idx"] + 1) % len(garments)
                elif key == ord("p"):
                    state["selected_idx"] = (state["selected_idx"] - 1) % len(garments)
                elif key == ord("w"):
                    state["show_warp"] = not state["show_warp"]
                elif key == ord("s"):
                    cv2.imwrite(str(ROOT / "tryon_snapshot.png"), display)
                    print(f"[INFO] Saved {ROOT / 'tryon_snapshot.png'}")
                elif ord("1") <= key <= ord("9"):
                    idx = key - ord("1")
                    if idx < len(garments):
                        state["selected_idx"] = idx
    finally:
        if worker is not None:
            worker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
