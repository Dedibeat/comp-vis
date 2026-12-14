"""Candidate detector: RootSIFT + contour localization with padded-canvas discriminative structural re-classification."""
import cv2
import numpy as np


CANON_W, CANON_H = 128, 64
PAD_X, PAD_Y = 10, 6
FULL_W, FULL_H = CANON_W + 2 * PAD_X, CANON_H + 2 * PAD_Y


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


def dense_orient(gray):
    g = cv2.GaussianBlur(gray, (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    d1 = 0.70710677 * (gx + gy)
    d2 = 0.70710677 * (gx - gy)
    ch = np.stack([
        np.maximum(gx, 0.0), np.maximum(-gx, 0.0),
        np.maximum(gy, 0.0), np.maximum(-gy, 0.0),
        np.maximum(d1, 0.0), np.maximum(-d1, 0.0),
        np.maximum(d2, 0.0), np.maximum(-d2, 0.0),
    ], axis=2)
    ch = cv2.GaussianBlur(ch, (0, 0), 1.6)
    ch /= np.sqrt((ch * ch).sum(axis=2, keepdims=True) + 25.0)
    ch -= ch.mean(axis=2, keepdims=True)
    ch /= np.sqrt((ch * ch).sum(axis=2, keepdims=True) + 1e-6)
    return ch


def compose_affine(A, B):
    A3 = np.vstack([A, [0.0, 0.0, 1.0]])
    B3 = np.vstack([B, [0.0, 0.0, 1.0]])
    return (A3 @ B3)[:2].astype(np.float32)


def prepare(templates):
    keys = list(templates)
    bank, scans, canon_grays = [], [], []
    cv2.setRNGSeed(1)
    for key in keys:
        gray = cv2.cvtColor(templates[key], cv2.COLOR_RGB2GRAY)
        bank.append(descriptor(gray))
        canon_grays.append(cv2.resize(gray, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA))
        scale = min(1.0, 384 / max(gray.shape))
        scans.append(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    indices = []
    sharp_feats = []
    for sigma in (0, 2.5):
        refs, descriptors = [], []
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
        for scan in scans:
            h, w = scan.shape
            gray = cv2.GaussianBlur(scan, (0, 0), sigma) if sigma else scan
            points, desc = local_features(gray, 600)
            refs.append((points, np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), (w, h)))
            descriptors.append(desc)
            if sigma == 0:
                cpts = np.empty_like(points)
                cpts[:, 0] = points[:, 0] * (CANON_W / max(w, 1))
                cpts[:, 1] = points[:, 1] * (CANON_H / max(h, 1))
                sharp_feats.append((cpts[:400], desc[:400]))
        matcher.add(descriptors)
        matcher.train()
        indices.append((refs, matcher))

    # Automatically discover same-side shared-artwork neighbors and pre-align into padded canvas.
    n = len(keys)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    nbr_mats = [{i: np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])} for i in range(n)]
    for i in range(n):
        p1, d1 = sharp_feats[i]
        for j in range(i + 1, n):
            if keys[i][1] != keys[j][1]:
                continue
            p2, d2 = sharp_feats[j]
            ms = bf.knnMatch(d1, d2, k=2)
            good = [m[0] for m in ms if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
            if len(good) < 16:
                continue
            s = np.float32([p1[m.queryIdx] for m in good])
            t = np.float32([p2[m.trainIdx] for m in good])
            M_ij, mask = cv2.estimateAffine2D(s, t, ransacReprojThreshold=2.5)
            if M_ij is None or mask is None or int(mask.sum()) < 30:
                continue
            det = float(M_ij[0, 0] * M_ij[1, 1] - M_ij[0, 1] * M_ij[1, 0])
            if 0.65 < det < 1.55:
                M_ij = M_ij.astype(np.float32)
                M_ji = cv2.invertAffineTransform(M_ij).astype(np.float32)
                nbr_mats[i][j] = M_ji  # maps j canonical -> i canonical
                nbr_mats[j][i] = M_ij  # maps i canonical -> j canonical

    ones_c = np.full((CANON_H, CANON_W), 255, dtype=np.uint8)
    families = []
    for i in range(n):
        entries = []
        for j, M_ji in nbr_mats[i].items():
            M_pad = M_ji.copy()
            M_pad[0, 2] += PAD_X
            M_pad[1, 2] += PAD_Y
            w_gray = cv2.warpAffine(
                canon_grays[j], M_pad, (FULL_W, FULL_H),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
            vm = cv2.warpAffine(
                ones_c, M_pad, (FULL_W, FULL_H),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ) > 127
            or_j = dense_orient(w_gray) * vm[:, :, None].astype(np.float32)
            entries.append((j, M_ji, or_j.astype(np.float32)))
        ors = np.stack([e[2] for e in entries], axis=0)
        disc = np.sqrt(ors.var(axis=0).sum(axis=2))
        disc = (disc / (float(disc.mean()) + 1e-6)).astype(np.float32)
        families.append((entries, disc))
    return keys, np.stack(bank), indices, families


def local_candidates(gray, points, desc, keys, refs, matcher):
    votes = [[] for _ in keys]
    for a, b in matcher.knnMatch(desc, k=2):
        if a.distance < 0.92 * b.distance:
            votes[a.imgIdx].append((a.trainIdx, a.queryIdx, a.distance < 0.80 * b.distance))

    candidates = []
    h, w = gray.shape
    for idx, ((ref, corners, wh), pairs) in enumerate(zip(refs, votes)):
        if len(pairs) < 6:
            continue
        src, dst, strong = np.array(pairs).T
        src, dst = ref[src], points[dst]
        while len(src) >= 6:
            transform, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4)
            if transform is None:
                break
            inside = mask.ravel().astype(bool)
            if inside.sum() < 6:
                break
            anchors = int(strong[inside].sum())
            if anchors >= 2 and cv2.contourArea(cv2.convexHull(src[inside])) > 0.01 * cv2.contourArea(corners):
                quad = cv2.transform(corners[None], transform)[0]
                quad = np.clip(quad, (0, 0), (w - 1, h - 1)).astype(np.float32)
                if cv2.isContourConvex(quad) and cv2.contourArea(quad) >= 1:
                    sw, sh = wh
                    S = np.float32([[sw / CANON_W, 0.0, 0.0], [0.0, sh / CANON_H, 0.0]])
                    A_canon = compose_affine(transform, S)
                    candidates.append((1.0 + 0.5 * (anchors + inside.sum()), idx, quad, A_canon))
            src, dst, strong = src[~inside], dst[~inside], strong[~inside]
    return candidates


def reclassify_candidate(gray, idx, quad, A_canon, families):
    entries, disc = families[idx]
    if len(entries) <= 1:
        return idx, quad
    h_img, w_img = gray.shape[:2]
    # Shift canonical coords by (-PAD_X, -PAD_Y) so [PAD_X:PAD_X+CANON_W, PAD_Y:PAD_Y+CANON_H] maps to template idx
    T_unpad = np.float32([[1.0, 0.0, -PAD_X], [0.0, 1.0, -PAD_Y]])
    A_full = compose_affine(A_canon, T_unpad)
    w_gray = cv2.warpAffine(
        gray, A_full, (FULL_W, FULL_H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ).astype(np.float32)
    ones = np.full((h_img, w_img), 255, dtype=np.uint8)
    in_f = (cv2.warpAffine(
        ones, A_full, (FULL_W, FULL_H),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 127).astype(np.float32)
    q_or = dense_orient(w_gray)

    corrs = []
    for _, _, t_or in entries:
        dot = (q_or * t_or).sum(axis=2)
        corrs.append(cv2.GaussianBlur(dot, (0, 0), 2.5) * in_f)

    V = np.clip(np.max(np.stack(corrs, axis=0), axis=0), 0.0, 1.0)
    W_map = V * (1.0 + 1.5 * disc)
    denom = float(W_map.sum())
    if denom < 25.0:
        return idx, quad

    best_score = -1e9
    best_j = idx
    best_M = None
    for (j, M_ji, _), corr in zip(entries, corrs):
        sc = float((corr * W_map).sum() / denom)
        if sc > best_score:
            best_score = sc
            best_j = j
            best_M = M_ji

    if best_j != idx and best_M is not None:
        A_best = compose_affine(A_canon, best_M)
        c_corners = np.float32([[0, 0], [CANON_W - 1, 0], [CANON_W - 1, CANON_H - 1], [0, CANON_H - 1]])
        new_quad = cv2.transform(c_corners[None], A_best)[0]
        new_quad = np.clip(new_quad, (0, 0), (w_img - 1, h_img - 1)).astype(np.float32)
        if cv2.isContourConvex(new_quad) and cv2.contourArea(new_quad) >= 1:
            return best_j, new_quad
    return best_j, quad


def detect(rgb, state):
    cv2.setRNGSeed(1)
    keys, bank, indices, families = state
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
        s0 = bank @ desc
        s1 = bank @ desc[::-1].copy()
        scores = np.maximum(s0, s1)
        i = int(np.argmax(scores))
        if scores[i] >= 0.22:
            src_pts = pts if s0[i] >= s1[i] else np.roll(pts, 2, axis=0)
            A_c = cv2.getAffineTransform(target[:3], src_pts[:3]).astype(np.float32)
            candidates.append((float(scores[i]), i, pts, A_c))

    result = []
    kept = []
    for _, idx, pts, A_canon in sorted(candidates, key=lambda x: -x[0]):
        if any(cv2.intersectConvexConvex(pts, other)[0] >
               0.65 * min(cv2.contourArea(pts), cv2.contourArea(other)) for other in kept):
            continue
        idx, pts = reclassify_candidate(gray, idx, pts, A_canon, families)
        kept.append(pts)
        denom, side = keys[idx]
        result.append({"denom": denom, "side": side, "quad": pts.tolist()})
        if len(result) == 32:
            break
    return result
