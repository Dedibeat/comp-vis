"""Candidate detector: RootSIFT with multi-k cross-template ratio voting to preserve shared-artwork localization."""
import cv2
import numpy as np


def descriptor(gray):
    patch = cv2.resize(gray, (64, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    patch -= cv2.GaussianBlur(patch, (0, 0), 3)
    patch -= patch.mean()
    return patch.ravel() / max(float(np.linalg.norm(patch)), 1.0)


def local_features(gray, limit, balanced=False):
    sift = cv2.SIFT_create(nfeatures=0 if balanced else limit, contrastThreshold=0.018)
    if balanced:
        cells = {}
        ranked = []
        cell_size = max(1, gray.shape[1] // 8)
        for p in sorted(sift.detect(gray, None), key=lambda p: -p.response):
            cell = (int(p.pt[0]) // cell_size, int(p.pt[1]) // cell_size)
            rank = cells.get(cell, 0)
            ranked.append((rank, p))
            cells[cell] = rank + 1
        chosen = sorted(ranked, key=lambda pair: pair[0])[:limit]
        points, desc = sift.compute(gray, [p for _, p in chosen])
    else:
        points, desc = sift.detectAndCompute(gray, None)
    if desc is not None:
        desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1)
        np.sqrt(desc, out=desc)
    return np.float32([p.pt for p in points]).reshape(-1, 2), desc


def prepare(templates):
    keys = list(templates)
    bank, scans = [], []
    cv2.setRNGSeed(1)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4))
    for key in keys:
        gray = cv2.cvtColor(templates[key], cv2.COLOR_RGB2GRAY)
        bank.append(descriptor(gray))
        scale = min(1.0, 384 / max(gray.shape))
        scans.append(clahe.apply(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)))
    indices = []
    for sigma in (0, 2.5):
        refs, descriptors = [], []
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
        for scan in scans:
            h, w = scan.shape
            gray = cv2.GaussianBlur(scan, (0, 0), sigma) if sigma else scan
            points, desc = local_features(gray, 600)
            refs.append((points, np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])))
            descriptors.append(desc)
        matcher.add(descriptors)
        matcher.train()
        indices.append((refs, matcher))
    return keys, np.stack(bank), indices


def local_candidates(gray, points, desc, keys, refs, matcher):
    votes = [[] for _ in keys]
    for nbrs in matcher.knnMatch(desc, k=7):
        if len(nbrs) < 7:
            continue
        d0 = nbrs[0].distance
        d1 = nbrs[1].distance
        d_bg = nbrs[6].distance
        if d_bg <= 1e-6:
            continue
        # Preserve classic unique matches AND shared-artwork matches that beat the 7th (background) neighbor.
        seen_img = {}
        for rank, m in enumerate(nbrs[:6]):
            img = m.imgIdx
            if img in seen_img:
                continue
            seen_img[img] = m.distance
            # Check if a second match in the SAME template is nearly as close (self-repeating ornament).
            same_d2 = d_bg
            for m2 in nbrs[rank + 1:]:
                if m2.imgIdx == img:
                    same_d2 = m2.distance
                    break
            if m.distance >= 0.90 * same_d2:
                continue
            unique_strong = (rank == 0 and d0 < 0.80 * d1)
            shared_strong = (m.distance < 0.74 * d_bg)
            if (rank == 0 and d0 < 0.92 * d1) or (m.distance < 0.85 * d_bg):
                votes[img].append((m.trainIdx, m.queryIdx, int(unique_strong), int(shared_strong), int(rank == 0)))

    candidates = []
    h, w = gray.shape
    for key, (ref, corners), pairs in zip(keys, refs, votes):
        if len(pairs) < 6:
            continue
        arr = np.array(pairs, dtype=np.int32)
        src = ref[arr[:, 0]]
        dst = points[arr[:, 1]]
        u_strong = arr[:, 2]
        s_strong = arr[:, 3]
        is_top1 = arr[:, 4]
        tmpl_area = cv2.contourArea(corners)
        while len(src) >= 6:
            transform, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4)
            if transform is None:
                break
            inside = mask.ravel().astype(bool)
            n_in = int(inside.sum())
            if n_in < 6:
                break
            u_cnt = int(u_strong[inside].sum())
            s_cnt = int(s_strong[inside].sum())
            t1_cnt = int(is_top1[inside].sum())
            if ((u_cnt >= 2 or (u_cnt >= 1 and s_cnt >= 4) or s_cnt >= 6)
                    and cv2.contourArea(cv2.convexHull(src[inside])) > 0.01 * tmpl_area):
                quad = cv2.transform(corners[None], transform)[0]
                quad = np.clip(quad, (0, 0), (w - 1, h - 1)).astype(np.float32)
                if cv2.isContourConvex(quad) and cv2.contourArea(quad) >= 1:
                    score = 1.0 + 1.5 * u_cnt + 0.6 * t1_cnt + 0.35 * s_cnt + 0.15 * n_in
                    candidates.append((score, key, quad))
            src = src[~inside]
            dst = dst[~inside]
            u_strong = u_strong[~inside]
            s_strong = s_strong[~inside]
            is_top1 = is_top1[~inside]
    return candidates


def detect(rgb, state):
    cv2.setRNGSeed(1)
    keys, bank, indices = state
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 25, 75)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    target = np.float32([[0, 0], [127, 0], [127, 63], [0, 63]])
    detail = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 6)).apply(gray)
    small = cv2.resize(detail, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    points, features = local_features(small, 1200, balanced=True)
    points = (points + 0.5) / 0.75 - 0.5
    candidates = []
    if features is not None:
        for refs, matcher in indices:
            candidates.extend(local_candidates(gray, points, features, keys, refs, matcher))
    for contour in contours:
        if cv2.contourArea(contour) < gray.size * 0.015:
            continue
        quad = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        pts = quad.reshape(4, 2).astype(np.float32)
        if cv2.contourArea(pts, oriented=True) < 0:
            pts = pts[::-1].copy()
        if np.linalg.norm(pts[1] - pts[0]) < np.linalg.norm(pts[2] - pts[1]):
            pts = np.roll(pts, 1, axis=0)
        warp = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(pts, target), (128, 64))
        desc = descriptor(warp)
        scores = np.maximum(bank @ desc, bank @ desc[::-1].copy())
        i = int(np.argmax(scores))
        if scores[i] >= 0.22:
            candidates.append((float(scores[i]), keys[i], pts))

    result = []
    kept = []
    for _, (denom, side), pts in sorted(candidates, key=lambda x: -x[0]):
        if any(cv2.intersectConvexConvex(pts, other)[0] >
               0.65 * min(cv2.contourArea(pts), cv2.contourArea(other)) for other in kept):
            continue
        kept.append(pts)
        result.append({"denom": denom, "side": side, "quad": pts.tolist()})
        if len(result) == 32:
            break
    return result
