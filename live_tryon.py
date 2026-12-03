"""Live virtual try-on pipeline: Webcam -> MediaPipe Pose -> Segmentation -> Garment Warping -> Blending."""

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
from scipy.interpolate import RBFInterpolator
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
GMM_DIR = ROOT / "GMM"
for _p in (str(ROOT), str(GMM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from GMM.network import GMM, UnetGenerator, load_checkpoint  # noqa: E402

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


def clean_garment_mask(cloth_bgr: np.ndarray, mask_01: np.ndarray) -> np.ndarray:
    """Remove internal white background holes (e.g. keyhole collar cutouts) from flat-lay masks."""
    m = (mask_01 > 0.45).astype(np.float32)
    is_white_bg = (cloth_bgr[:, :, 0] > 238) & (cloth_bgr[:, :, 1] > 238) & (cloth_bgr[:, :, 2] > 238)
    h, w = m.shape
    ys, xs = np.where(m > 0)
    if len(xs) > 0:
        gy_min, gy_max = int(ys.min()), int(ys.max())
        x_mid = int(np.median(xs))
        gh = max(1, gy_max - gy_min)
        collar_zone = np.zeros_like(m, dtype=bool)
        collar_zone[gy_min:gy_min + int(0.35 * gh), max(0, x_mid - w // 7):min(w, x_mid + w // 7)] = True
        body_pix = cloth_bgr[m > 0.5]
        if len(body_pix) > 0 and body_pix.mean() < 210:
            m[collar_zone & is_white_bg] = 0.0
    return m


def extract_garment_skeleton(mask_01: np.ndarray):
    """Extract torso, shoulder, armpit, hem, and sleeve anchors from a flat-lay garment mask."""
    h, w = mask_01.shape[:2]
    m = (mask_01 > 0.5).astype(np.uint8)
    ys, xs = np.where(m > 0)
    gy_min, gy_max = int(ys.min()), int(ys.max())
    gx_min, gx_max = int(xs.min()), int(xs.max())
    gh, gw = max(1, gy_max - gy_min), max(1, gx_max - gx_min)
    x_mid = int(np.median(xs))

    # Central horizontal run containing x_mid ignores separated sleeves
    spans = {}
    for y in range(gy_min, gy_max + 1):
        row = m[y]
        if row[x_mid] == 0:
            continue
        lx, rx = x_mid, x_mid
        while lx > 0 and row[lx - 1] > 0:
            lx -= 1
        while rx < w - 1 and row[rx + 1] > 0:
            rx += 1
        spans[y] = (lx, rx, rx - lx)

    mid_rows = [spans[y] for y in range(gy_min + int(0.35 * gh), gy_min + int(0.75 * gh)) if y in spans]
    if mid_rows:
        widths = np.array([s[2] for s in mid_rows])
        idx_25 = np.argsort(widths)[:max(1, len(widths) // 3)]
        tl = float(np.median([mid_rows[i][0] for i in idx_25]))
        tr = float(np.median([mid_rows[i][1] for i in idx_25]))
    else:
        tl, tr = float(gx_min + 0.2 * gw), float(gx_max - 0.2 * gw)
    tw = max(20.0, tr - tl)
    if tw > 0.72 * gw and gw > 110:
        tl = float(x_mid) - 0.30 * gw
        tr = float(x_mid) + 0.30 * gw
        tw = tr - tl

    c_ys = np.where(m[gy_min:gy_max + 1, max(0, x_mid - 3):min(w, x_mid + 4)].max(axis=1) > 0)[0]
    y_collar = float(gy_min + (int(c_ys[0]) if len(c_ys) else int(0.08 * gh)))

    torso_ys = np.where(m[:, x_mid] > 0)[0]
    y_hem = float(torso_ys[-1]) if len(torso_ys) else float(gy_max)

    def find_shoulder_peak(x_a, x_b, side):
        xa, xb = max(0, int(x_a)), min(w, int(x_b))
        sub = m[gy_min:gy_min + int(0.30 * gh), xa:xb]
        py_arr, px_arr = np.where(sub > 0)
        if len(py_arr) == 0:
            return float(0.5 * (xa + xb)), float(gy_min + 0.05 * gh), False
        min_y = int(py_arr.min())
        top_xs = px_arr[py_arr <= min_y + 3] + xa
        is_narrow_strap = (int(top_xs.max()) - int(top_xs.min())) < 0.14 * tw
        if is_narrow_strap:
            return float(np.mean(top_xs)), float(gy_min + min_y), True
        # For regular tops, measure height at outer shoulder seam (avoids flat collar top edge)
        outer_x = float(x_mid - 0.48 * tw) if side == "R" else float(x_mid + 0.48 * tw)
        ox_a, ox_b = max(0, int(outer_x - 4)), min(w, int(outer_x + 5))
        outer_sub = np.where(m[gy_min:gy_min + int(0.35 * gh), ox_a:ox_b].max(axis=1) > 0)[0]
        outer_y = float(gy_min + outer_sub[0]) if len(outer_sub) else float(gy_min + min_y)
        return outer_x, outer_y, False

    rx, ry, r_strap = find_shoulder_peak(x_mid - 0.65 * tw, x_mid - 0.12 * tw, "R")
    lx, ly, l_strap = find_shoulder_peak(x_mid + 0.12 * tw, x_mid + 0.65 * tw, "L")
    sho_y = min(ry, ly) if abs(ry - ly) > 10 else 0.5 * (ry + ly)
    is_strap = r_strap or l_strap
    if is_strap:
        dx_s = 0.5 * (abs(x_mid - rx) + abs(lx - x_mid))
        rx, lx = float(x_mid) - dx_s, float(x_mid) + dx_s

    torso_h = max(30.0, y_hem - sho_y)
    y_armpit = min(y_hem - 10.0, sho_y + 0.24 * torso_h)

    upper_xs = np.where(m[int(sho_y):int(sho_y + 0.60 * torso_h), :] > 0)[1]
    ux_min = float(upper_xs.min()) if len(upper_xs) else float(gx_min)
    ux_max = float(upper_xs.max()) if len(upper_xs) else float(gx_max)
    has_sleeves = (tl - ux_min) > 0.18 * tw and (ux_max - tr) > 0.18 * tw

    r_slv_ys = np.where(m[:, gx_min] > 0)[0]
    l_slv_ys = np.where(m[:, gx_max] > 0)[0]
    r_slv = (float(gx_min), float(np.mean(r_slv_ys)))
    l_slv = (float(gx_max), float(np.mean(l_slv_ys)))
    r_slv_frac = float(np.clip((r_slv[1] - sho_y) / torso_h, 0.18, 0.95))
    l_slv_frac = float(np.clip((l_slv[1] - sho_y) / torso_h, 0.18, 0.95))

    return {
        "collar": (float(x_mid), y_collar),
        "r_sho": (rx, sho_y),
        "l_sho": (lx, sho_y),
        "r_armpit": (tl, y_armpit),
        "l_armpit": (tr, y_armpit),
        "r_hip": (tl, y_hem),
        "l_hip": (tr, y_hem),
        "r_slv": r_slv,
        "l_slv": l_slv,
        "has_sleeves": has_sleeves,
        "is_strap": is_strap,
        "flat_collar": abs(y_collar - sho_y) < 0.08 * torso_h,
        "r_slv_frac": r_slv_frac,
        "l_slv_frac": l_slv_frac,
        "torso_w": tw,
        "torso_h": torso_h,
    }


def load_garments(
    viton_cloth_dir: Path,
    viton_mask_dir: Path,
    dresses_dir: Path,
    device: torch.device,
    limit: int = 10,
):
    """Preload garments from RGBA dresses/ and/or GMM/data/test/{cloth,cloth-mask}."""
    garments = []

    def add_garment(name: str, rgb_rs: np.ndarray, mask_rs: np.ndarray):
        bgr_rs = cv2.cvtColor(rgb_rs, cv2.COLOR_RGB2BGR)
        clean_m = clean_garment_mask(bgr_rs, mask_rs)
        skel = extract_garment_skeleton(clean_m)
        thumb = cv2.resize(bgr_rs, (64, 85))
        garments.append({
            "name": name,
            "bgr": bgr_rs,
            "mask_np": clean_m,
            "skel": skel,
            "cloth": rgb_to_norm_tensor(rgb_rs, device),
            "mask": mask_to_tensor(clean_m, device),
            "thumb": thumb,
        })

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
            add_garment(png_path.stem, rgb_rs, mask_rs)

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
            add_garment(cloth_path.stem, c_rgb, m_gray.astype(np.float32) / 255.0)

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

    crop_w = shoulder_w / 0.404
    crop_h = crop_w * (TARGET_H / float(TARGET_W))

    x1 = int(round(neck_x - 0.50 * crop_w))
    y1 = int(round(neck_y - 0.331 * crop_h))
    x2 = int(round(x1 + crop_w))
    y2 = int(round(y1 + crop_h))
    return x1, y1, x2, y2


def clean_person_mask(mask_full: np.ndarray) -> np.ndarray:
    """Keep only the largest connected person component to remove stray background blobs."""
    binary = (mask_full > 0.45).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return (labels == largest).astype(np.float32)
    return binary.astype(np.float32)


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

    chin_y = ny + 0.36 * shoulder_w
    neck_cut_y = int(np.clip(min(chin_y, shoulder_y - 0.10 * shoulder_w), 0, TARGET_H))
    head_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.float32)

    hx_min = int(max(0, nx - 0.48 * shoulder_w))
    hx_max = int(min(TARGET_W, nx + 0.48 * shoulder_w))
    head_mask[:neck_cut_y, hx_min:hx_max] = person_mask_rs[:neck_cut_y, hx_min:hx_max]

    face_center = (int(np.clip(nx, 0, TARGET_W - 1)), int(np.clip(ny + 0.08 * shoulder_w, 0, TARGET_H - 1)))
    axes = (max(10, int(0.24 * shoulder_w)), max(12, int(0.36 * shoulder_w)))
    cv2.ellipse(head_mask, face_center, axes, 0, 0, 360, 1.0, -1)
    return np.clip(head_mask, 0.0, 1.0)


def build_agnostic_representation(
    frame_bgr: np.ndarray,
    person_mask_full: np.ndarray,
    landmarks,
    box,
    device: torch.device,
    cloth_seg_mask_full: np.ndarray = None,
):
    """Build 22-channel agnostic tensor [1, 22, 256, 192] + head exclusion mask [256, 192]."""
    frame_h, frame_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    crop_bgr = extract_padded_crop(frame_bgr, box, border_value=(128, 128, 128))
    crop_rgb = cv2.cvtColor(
        cv2.resize(crop_bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_BGR2RGB,
    )
    im = rgb_to_norm_tensor(crop_rgb, device).squeeze(0)

    pm_crop = extract_padded_crop(person_mask_full, box, border_value=0.0)
    pm_rs = cv2.resize(pm_crop, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    pm_bin = (pm_rs > 0.45).astype(np.float32)

    shape_small = cv2.resize(pm_bin, (TARGET_W // 16, TARGET_H // 16), interpolation=cv2.INTER_LINEAR)
    shape_blur = cv2.resize(shape_small, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    shape_t = torch.from_numpy(shape_blur * 2.0 - 1.0).unsqueeze(0).to(device)

    phead_np = build_head_mask(landmarks, pm_bin, box, frame_w, frame_h)
    if cloth_seg_mask_full is not None:
        cm_crop = extract_padded_crop(cloth_seg_mask_full, box, border_value=0.0)
        cm_rs = cv2.resize(cm_crop, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
        phead_np = phead_np * (1.0 - (cm_rs > 0.5).astype(np.float32))
    phead_t = torch.from_numpy(phead_np).unsqueeze(0).to(device)
    im_h = im * phead_t - (1.0 - phead_t)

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

    agnostic = torch.cat([shape_t, im_h, pose_t], dim=0).unsqueeze(0)
    head_excl_mask = np.clip(1.0 - phead_np, 0.0, 1.0)
    return agnostic, head_excl_mask


def warp_garment_pose_tps(garment: dict, landmarks, fw: int, fh: int):
    """Warp garment directly onto live MediaPipe body landmarks using Thin-Plate Spline (TPS)."""
    skel = garment["skel"]
    cloth_bgr = garment["bgr"]
    mask_01 = garment["mask_np"]

    def pt(i):
        return np.array([landmarks[i].x * fw, landmarks[i].y * fh], dtype=np.float32)

    p_rs, p_ls = pt(12), pt(11)
    p_re, p_le = pt(14), pt(13)
    p_rw, p_lw = pt(16), pt(15)
    p_rh, p_lh = pt(24), pt(23)

    sho_vec = p_ls - p_rs
    sho_w = max(float(np.linalg.norm(sho_vec)), 20.0)
    sho_unit = sho_vec / sho_w

    if landmarks[23].visibility > 0.35 and landmarks[24].visibility > 0.35:
        hip_mid = 0.5 * (p_rh + p_lh)
    else:
        down = np.array([-sho_unit[1], sho_unit[0]], dtype=np.float32)
        if down[1] < 0:
            down = -down
        hip_mid = 0.5 * (p_rs + p_ls) + down * (1.85 * sho_w)

    neck_mid = 0.5 * (p_rs + p_ls)
    torso_vec = hip_mid - neck_mid
    torso_len = max(float(np.linalg.norm(torso_vec)), 1.25 * sho_w)
    torso_unit = torso_vec / torso_len

    if skel["is_strap"]:
        lift = torso_unit * (0.05 * sho_w)
        dst_rs = p_rs + 0.14 * sho_vec - lift
        dst_ls = p_ls - 0.14 * sho_vec - lift
    elif skel["flat_collar"]:
        # Lift onto upper trapezius/collarbone so underlying straps are covered cleanly
        lift = torso_unit * (0.16 * sho_w)
        dst_rs = p_rs - 0.04 * sho_vec - lift
        dst_ls = p_ls + 0.04 * sho_vec - lift
    else:
        lift = torso_unit * (0.06 * sho_w)
        dst_rs = p_rs - 0.05 * sho_vec - lift
        dst_ls = p_ls + 0.05 * sho_vec - lift
    dst_neck = 0.5 * (dst_rs + dst_ls)

    g_sho_y = 0.5 * (skel["r_sho"][1] + skel["l_sho"][1])
    collar_drop = (skel["collar"][1] - g_sho_y) / max(1.0, skel["torso_h"])
    g_ratio = skel["torso_h"] / max(1.0, skel["torso_w"])
    dst_torso_h = float(np.clip(g_ratio * (sho_w * 1.10), 0.72 * torso_len, 1.22 * torso_len))
    dst_collar = dst_neck + torso_unit * (collar_drop * dst_torso_h)

    dst_r_armpit = (p_rs - 0.02 * sho_vec) + torso_unit * (0.24 * dst_torso_h) + sho_unit * (0.08 * sho_w)
    dst_l_armpit = (p_ls + 0.02 * sho_vec) + torso_unit * (0.24 * dst_torso_h) - sho_unit * (0.08 * sho_w)

    hip_center = dst_neck + torso_unit * dst_torso_h
    if landmarks[23].visibility > 0.35 and landmarks[24].visibility > 0.35:
        hip_w = max(float(np.linalg.norm(p_lh - p_rh)), 0.78 * sho_w)
    else:
        hip_w = 0.88 * sho_w
    dst_r_hip = hip_center - sho_unit * (0.58 * hip_w)
    dst_l_hip = hip_center + sho_unit * (0.58 * hip_w)

    src_pts = [
        skel["collar"], skel["r_sho"], skel["l_sho"],
        skel["r_armpit"], skel["l_armpit"],
        skel["r_hip"], skel["l_hip"],
        (0.5 * (skel["r_armpit"][0] + skel["r_hip"][0]), 0.5 * (skel["r_armpit"][1] + skel["r_hip"][1])),
        (0.5 * (skel["l_armpit"][0] + skel["l_hip"][0]), 0.5 * (skel["l_armpit"][1] + skel["l_hip"][1])),
    ]
    dst_pts = [
        dst_collar, dst_rs, dst_ls,
        dst_r_armpit, dst_l_armpit,
        dst_r_hip, dst_l_hip,
        0.5 * (dst_r_armpit + dst_r_hip),
        0.5 * (dst_l_armpit + dst_l_hip),
    ]

    if skel["has_sleeves"]:
        def arm_target(sho_p, elb_p, wri_p, frac, outward_sign):
            if frac <= 0.50:
                t = frac / 0.50
                base = sho_p + t * (elb_p - sho_p)
            else:
                t = (frac - 0.50) / 0.50
                base = elb_p + t * (wri_p - elb_p)
            arm_dir = elb_p - sho_p
            arm_len = max(float(np.linalg.norm(arm_dir)), 10.0)
            perp = np.array([-arm_dir[1], arm_dir[0]], dtype=np.float32) / arm_len
            if np.dot(perp, sho_unit * outward_sign) < 0:
                perp = -perp
            return base + perp * (0.02 * sho_w)

        if landmarks[14].visibility > 0.30 and landmarks[16].visibility > 0.30:
            src_pts.append(skel["r_slv"])
            dst_pts.append(arm_target(dst_rs, p_re, p_rw, skel["r_slv_frac"], -1.0))
        if landmarks[13].visibility > 0.30 and landmarks[15].visibility > 0.30:
            src_pts.append(skel["l_slv"])
            dst_pts.append(arm_target(dst_ls, p_le, p_lw, skel["l_slv_frac"], +1.0))

    src_arr = np.array(src_pts, dtype=np.float32)
    dst_arr = np.array(dst_pts, dtype=np.float32)
    rbf = RBFInterpolator(dst_arr, src_arr, kernel="thin_plate_spline", smoothing=8.0)

    # Evaluate TPS only over the ROI bounding box for fast CPU execution
    pad = int(0.45 * sho_w)
    rx1 = max(0, int(dst_arr[:, 0].min()) - pad)
    ry1 = max(0, int(dst_arr[:, 1].min()) - pad)
    rx2 = min(fw, int(dst_arr[:, 0].max()) + pad)
    ry2 = min(fh, int(dst_arr[:, 1].max()) + pad)

    wb_full = np.full((fh, fw, 3), 255, dtype=np.uint8)
    wm_full = np.zeros((fh, fw), dtype=np.float32)
    if rx2 <= rx1 or ry2 <= ry1:
        return wb_full, wm_full

    gx, gy = np.meshgrid(np.arange(rx1, rx2, dtype=np.float32), np.arange(ry1, ry2, dtype=np.float32))
    mapped = rbf(np.stack([gx.ravel(), gy.ravel()], axis=1)).reshape(ry2 - ry1, rx2 - rx1, 2).astype(np.float32)
    wb_full[ry1:ry2, rx1:rx2] = cv2.remap(
        cloth_bgr, mapped[:, :, 0], mapped[:, :, 1], cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    wm_full[ry1:ry2, rx1:rx2] = cv2.remap(
        mask_01.astype(np.float32), mapped[:, :, 0], mapped[:, :, 1], cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    return wb_full, wm_full


def composite_pose_tryon(frame_bgr: np.ndarray, wb_full: np.ndarray, wm_full: np.ndarray, landmarks) -> np.ndarray:
    """Defringe garment mask, protect foreground head/hands occlusions, and blend smoothly."""
    fh, fw = frame_bgr.shape[:2]
    m_erode = cv2.erode((wm_full > 0.45).astype(np.float32), np.ones((3, 3), np.uint8), iterations=1)

    def pt(i):
        return np.array([landmarks[i].x * fw, landmarks[i].y * fh], dtype=np.float32)

    nose = pt(0)
    r_sho, l_sho = pt(12), pt(11)
    sho_w = max(float(np.linalg.norm(l_sho - r_sho)), 20.0)
    occ_mask = np.ones((fh, fw), dtype=np.float32)

    # Protect face & upper neck smoothly without cutting into garment collars
    face_c = (int(nose[0]), int(nose[1] + 0.10 * sho_w))
    cv2.ellipse(occ_mask, face_c, (max(8, int(0.22 * sho_w)), max(10, int(0.36 * sho_w))), 0, 0, 360, 0.0, -1)

    # Protect hands when crossing in front of torso
    for wi in (15, 16):
        if landmarks[wi].visibility > 0.4:
            wp = tuple(int(v) for v in pt(wi))
            cv2.circle(occ_mask, wp, max(8, int(0.14 * sho_w)), 0.0, -1)

    alpha = cv2.GaussianBlur(np.clip(m_erode * occ_mask, 0.0, 1.0), (5, 5), 0)[:, :, None]
    out = alpha * wb_full.astype(np.float32) + (1.0 - alpha) * frame_bgr.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def run_gmm_tom(gmm, tom, agnostic, garment, gmm_b_nc: int, tom_in_nc: int):
    """Run neural GMM -> Warped Garment/Mask -> TOM -> Final Try-On image."""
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

    tryon_rgb = ((p_tryon[0].clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    warped_rgb = ((warped_cloth[0].clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    warped_m = warped_mask[0, 0].clamp(0, 1).cpu().numpy()
    comp_m = m_composite[0, 0].clamp(0, 1).cpu().numpy()
    return (
        cv2.cvtColor(tryon_rgb, cv2.COLOR_RGB2BGR),
        cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2BGR),
        warped_m,
        comp_m,
    )


def blend_gmm_tom_onto_frame(
    frame_bgr: np.ndarray,
    tryon_bgr_192x256: np.ndarray,
    head_excl_mask_192x256: np.ndarray,
    warped_mask_192x256: np.ndarray,
    comp_mask_192x256: np.ndarray,
    box,
) -> np.ndarray:
    """Blend neural GMM+TOM 192x256 output onto the full camera frame."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)

    wm_eroded = cv2.erode((warped_mask_192x256 > 0.45).astype(np.float32), np.ones((3, 3), np.uint8), iterations=2)
    garment_alpha = np.clip(wm_eroded * np.clip(comp_mask_192x256 * 1.25, 0.0, 1.0), 0.0, 1.0)
    alpha_192 = cv2.GaussianBlur(np.clip(garment_alpha * head_excl_mask_192x256, 0.0, 1.0), (5, 5), 0)

    tryon_resized = cv2.resize(tryon_bgr_192x256, (bw, bh), interpolation=cv2.INTER_LINEAR)
    alpha_resized = cv2.resize(alpha_192, (bw, bh), interpolation=cv2.INTER_LINEAR)[:, :, None]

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
    """Run neural GMM + TOM asynchronously in --warp_mode gmm_tom."""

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


def draw_ui(frame: np.ndarray, garments, selected_idx: int, pose_ok: bool, fps: float, mode: str, warped_bgr=None):
    """Draw clickable garment thumbnails and status HUD."""
    thumb_rects = []
    x, y = 12, 12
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
        ix, iy = frame.shape[1] - iw - 12, 12
        frame[iy:iy + ih, ix:ix + iw] = inset
        cv2.rectangle(frame, (ix, iy), (ix + iw, iy + ih), (255, 200, 0), 2)
        cv2.putText(frame, "Warped", (ix + 4, iy + ih - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)

    hud = (
        f"Dress: {garments[selected_idx]['name']} | Mode: {mode} | Pose: {'ON' if pose_ok else '--'} | "
        f"FPS: {fps:.1f} | [1-9/Click] Dress [N/P] Next/Prev [M] Mode [W] Warp [S] Save [Q] Quit"
    )
    cv2.rectangle(frame, (0, frame.shape[0] - 28), (frame.shape[1], frame.shape[0]), (20, 20, 20), -1)
    cv2.putText(frame, hud, (10, frame.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1)
    return thumb_rects


def parse_args():
    parser = argparse.ArgumentParser(description="Live Virtual Try-On (MediaPipe + Pose-TPS / GMM+TOM)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--image", type=str, default="", help="Optional single image path for offline test")
    parser.add_argument("--cloth_image", type=str, default="", help="Optional custom garment image path for --image mode")
    parser.add_argument("--cloth_mask", type=str, default="", help="Optional custom garment mask path for --image mode")
    parser.add_argument("--output", type=str, default="tryon_output.png", help="Output image path in --image mode")
    parser.add_argument("--warp_mode", choices=["pose", "gmm_tom"], default="pose", help="Warping backend")
    parser.add_argument("--gmm_ckpt", type=str, default=str(ROOT / "models" / "gmm_final.pth"))
    parser.add_argument("--tom_ckpt", type=str, default=str(ROOT / "models" / "tom_final.pth"))
    parser.add_argument("--pose_model", type=str, default=str(ROOT / "models" / "pose_landmarker_heavy.task"))
    parser.add_argument("--seg_ckpt", type=str, default=str(ROOT / "model" / "best.ckpt"))
    parser.add_argument("--dress_idx", type=int, default=1, help="Initial dress index (0-based)")
    parser.add_argument("--limit_dresses", type=int, default=9, help="Max garments to preload")
    parser.add_argument("--no_flip", action="store_true", help="Disable horizontal mirror flip on webcam")
    parser.add_argument("--sync", action="store_true", help="Run gmm_tom synchronously instead of background thread")
    return parser.parse_args()


def load_custom_garment(cloth_path: Path, mask_path: Path, device: torch.device) -> dict:
    c_rgb = np.array(Image.open(cloth_path).convert("RGB").resize((TARGET_W, TARGET_H), Image.BILINEAR))
    c_bgr = cv2.cvtColor(c_rgb, cv2.COLOR_RGB2BGR)
    if mask_path.exists():
        m_01 = np.array(Image.open(mask_path).convert("L").resize((TARGET_W, TARGET_H), Image.NEAREST), dtype=np.float32) / 255.0
    else:
        # Auto foreground mask against white/light studio background
        m_01 = (~((c_bgr[:, :, 0] > 235) & (c_bgr[:, :, 1] > 235) & (c_bgr[:, :, 2] > 235))).astype(np.float32)
    clean_m = clean_garment_mask(c_bgr, m_01)
    return {
        "name": cloth_path.stem,
        "bgr": c_bgr,
        "mask_np": clean_m,
        "skel": extract_garment_skeleton(clean_m),
        "cloth": rgb_to_norm_tensor(c_rgb, device),
        "mask": mask_to_tensor(clean_m, device),
        "thumb": cv2.resize(c_bgr, (64, 85)),
    }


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

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        garment = (
            load_custom_garment(Path(args.cloth_image), Path(args.cloth_mask), device)
            if args.cloth_image
            else garments[selected_idx]
        )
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
            lms = res.pose_landmarks[0]
            if args.warp_mode == "pose":
                wb_full, wm_full = warp_garment_pose_tps(garment, lms, frame.shape[1], frame.shape[0])
                out = composite_pose_tryon(frame, wb_full, wm_full, lms)
            else:
                pm = clean_person_mask(res.segmentation_masks[0].numpy_view().copy())
                cm_seg = predict_soft_fn(seg_model, rgb) if seg_model is not None else None
                box = compute_person_crop_box(lms, frame.shape[1], frame.shape[0])
                agnostic, torso_mask = build_agnostic_representation(frame, pm, lms, box, device, cm_seg)
                tryon_bgr, _, warped_m, comp_m = run_gmm_tom(gmm, tom, agnostic, garment, gmm_b_nc, tom_in_nc)
                out = blend_gmm_tom_onto_frame(frame, tryon_bgr, torso_mask, warped_m, comp_m, box)
            cv2.imwrite(args.output, out)
            print(f"[INFO] Saved try-on image to {args.output}")
        return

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

    state = {"selected_idx": selected_idx, "rects": [], "show_warp": False, "warp_mode": args.warp_mode}

    def on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for rx1, ry1, rx2, ry2, idx in state["rects"]:
                if rx1 <= mx <= rx2 and ry1 <= my <= ry2:
                    state["selected_idx"] = idx
                    break

    win_name = "FashionNet Live Virtual Try-On"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    worker = AsyncTryOnWorker(gmm, tom, gmm_b_nc, tom_in_nc)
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
                    lms = res.pose_landmarks[0]
                    idx = state["selected_idx"]
                    garment = garments[idx]

                    if state["warp_mode"] == "pose":
                        wb_full, wm_full = warp_garment_pose_tps(garment, lms, frame.shape[1], frame.shape[0])
                        display = composite_pose_tryon(display, wb_full, wm_full, lms)
                        warped_preview = wb_full
                    else:
                        raw_box = compute_person_crop_box(lms, frame.shape[1], frame.shape[0])
                        smooth_box = (
                            np.array(raw_box, dtype=np.float32)
                            if smooth_box is None
                            else 0.65 * smooth_box + 0.35 * np.array(raw_box, dtype=np.float32)
                        )
                        box = tuple(int(round(v)) for v in smooth_box)
                        pm = clean_person_mask(res.segmentation_masks[0].numpy_view().copy())
                        cm_seg = predict_soft_fn(seg_model, rgb) if seg_model is not None else None
                        agnostic, torso_mask = build_agnostic_representation(frame, pm, lms, box, device, cm_seg)
                        if args.sync:
                            tryon_bgr, warped_bgr, warped_m, comp_m = run_gmm_tom(
                                gmm, tom, agnostic, garment, gmm_b_nc, tom_in_nc
                            )
                            display = blend_gmm_tom_onto_frame(display, tryon_bgr, torso_mask, warped_m, comp_m, box)
                            warped_preview = warped_bgr
                        else:
                            worker.submit(agnostic, torso_mask, garment, box, idx)
                            latest = worker.get_latest()
                            if latest is not None:
                                tryon_bgr, warped_bgr, warped_m, comp_m, l_torso, l_box, _ = latest
                                display = blend_gmm_tom_onto_frame(
                                    display, tryon_bgr, l_torso, warped_m, comp_m, l_box
                                )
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
                    state["warp_mode"],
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
                elif key == ord("m"):
                    state["warp_mode"] = "gmm_tom" if state["warp_mode"] == "pose" else "pose"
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
        worker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
