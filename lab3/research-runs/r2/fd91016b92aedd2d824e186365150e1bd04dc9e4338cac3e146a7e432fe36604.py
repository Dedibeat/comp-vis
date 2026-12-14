"""Candidate detector: multi-k RootSIFT + contour localization with cluster-aware SIFT + adaptive ink-chroma fusion."""
import cv2
import numpy as np


CANON_W, CANON_H = 128, 64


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


def log_chroma(rgb_f):
    l = np.log(rgb_f + 8.0)
    return l - l.mean(axis=-1, keepdims=True)


def to_rb_gm(v):
    return np.stack([(v[..., 0] - v[..., 2]) * 0.70710677, v[..., 1] * 1.2247449], axis=-1)


def tmpl_color_profile(rgb):
    img = cv2.resize(rgb, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    p_hi = float(np.percentile(gray, 95))
    p_lo = float(np.percentile(gray, 25))
    paper = np.median(img[gray >= p_hi].astype(np.float32), axis=0)
    ink = np.median(img[gray <= p_lo].astype(np.float32), axis=0)
    return to_rb_gm(log_chroma(ink) - log_chroma(paper)).astype(np.float32)


def compose_affine(A, B):
    A3 = np.vstack([A, [0.0, 0.0, 1.0]])
    B3 = np.vstack([B, [0.0, 0.0, 1.0]])
    return (A3 @ B3)[:2].astype(np.float32)


def prepare(templates):
    keys = list(templates)
    bank, scans, color_profs = [], [], []
    cv2.setRNGSeed(1)
    for key in keys:
        rgb = templates[key]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        bank.append(descriptor(gray))
        color_profs.append(tmpl_color_profile(rgb))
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

    # Auto-discover same-side shared-artwork neighbors and their canonical affine alignments.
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
                nbr_mats[i][j] = M_ji
                nbr_mats[j][i] = M_ij
    return keys, np.stack(bank), indices, color_profs, nbr_mats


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
        seen_img = {}
        for rank, m in enumerate(nbrs[:6]):
            img = m.imgIdx
            if img in seen_img:
                continue
            seen_img[img] = m.distance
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
    for idx, ((ref, corners, wh), pairs) in enumerate(zip(refs, votes)):
        if len(pairs) < 6:
            continue
        arr = np.array(pairs, dtype=np.int32)
        src = ref[arr[:, 0]]
        dst = points[arr[:, 1]]
        u_strong = arr[:, 2]
        s_strong = arr[:, 3]
        is_top1 = arr[:, 4]
        tmpl_area = cv2.contourArea(corners)
        sw, sh = wh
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
                    S = np.float32([[sw / CANON_W, 0.0, 0.0], [0.0, sh / CANON_H, 0.0]])
                    A_canon = compose_affine(transform, S)
                    in_canon = np.empty((n_in, 2), dtype=np.float32)
                    in_canon[:, 0] = src[inside, 0] * (CANON_W / max(sw, 1))
                    in_canon[:, 1] = src[inside, 1] * (CANON_H / max(sh, 1))
                    candidates.append((score, idx, quad, A_canon, in_canon, u_cnt + 0.5 * t1_cnt))
            src = src[~inside]
            dst = dst[~inside]
            u_strong = u_strong[~inside]
            s_strong = s_strong[~inside]
            is_top1 = is_top1[~inside]
    return candidates


def resolve_cluster_denom(rgb, primary, members, color_profs, nbr_mats):
    _, idx, quad, A_canon, in_canon, _ = primary
    nbrs = nbr_mats[idx]
    if len(nbrs) <= 1:
        return idx, quad

    h_img, w_img = rgb.shape[:2]
    w_rgb = cv2.warpAffine(
        rgb, A_canon, (CANON_W, CANON_H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    ones = np.full((h_img, w_img), 255, dtype=np.uint8)
    in_frame = cv2.warpAffine(
        ones, A_canon, (CANON_W, CANON_H),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 127

    # Restrict color sampling to the unoccluded neighborhood of geometric inliers.
    if in_canon is not None and len(in_canon) >= 4:
        vis_u8 = np.zeros((CANON_H, CANON_W), dtype=np.uint8)
        for px, py in in_canon:
            cv2.circle(vis_u8, (int(round(px)), int(round(py))), 22, 255, -1)
        vis_mask = (vis_u8 > 0) & in_frame
        if int(vis_mask.sum()) < 200:
            vis_mask = in_frame
    else:
        vis_mask = in_frame

    if int(vis_mask.sum()) < 80:
        return idx, quad

    w_gray = cv2.cvtColor(w_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    vis_g = w_gray[vis_mask]
    unclip = vis_mask & (w_rgb.max(axis=2) < 242) & (w_rgb.min(axis=2) > 10)
    if int(unclip.sum()) >= 60:
        ug = w_gray[unclip]
        pm = unclip & (w_gray >= float(np.percentile(ug, 90)))
    else:
        pm = vis_mask & (w_gray >= float(np.percentile(vis_g, 92))) & (w_gray > 10)
        if int(pm.sum()) < 10:
            return idx, quad
    paper = np.median(w_rgb[pm].astype(np.float32), axis=0)
    u_paper = log_chroma(paper)
    paper_rb_gm = to_rb_gm(u_paper)

    p25 = float(np.percentile(vis_g, 25))
    im = vis_mask & (w_gray <= p25) & (w_gray > 8)
    if int(im.sum()) < 20:
        im = vis_mask & (w_gray <= p25)
    if int(im.sum()) < 10:
        return idx, quad
    ink = np.median(w_rgb[im].astype(np.float32), axis=0)
    cq = to_rb_gm(log_chroma(ink) - u_paper).astype(np.float32)

    # Smoothly attenuate R-B axis under strong white-balance cast; keep Planckian-invariant G-M strong.
    wb_rb = abs(float(paper_rb_gm[0]))
    w_rb = float(np.exp(-((wb_rb / 0.16) ** 2)))
    clip_frac = float((w_rgb.max(axis=2)[vis_mask] >= 245).mean())
    if clip_frac > 0.25 and wb_rb > 0.08:
        w_rb *= 0.5
    w_vec = np.array([w_rb, 1.25], dtype=np.float32)

    # Best SIFT unique+top1 evidence per template in this overlapping cluster.
    sift_ev = {}
    sift_quad = {}
    for _, m_idx, m_quad, _, _, m_ev in members:
        if m_ev > sift_ev.get(m_idx, -1.0):
            sift_ev[m_idx] = m_ev
            sift_quad[m_idx] = m_quad

    best_total = -1e9
    best_j = idx
    wq = w_vec * cq
    for j in nbrs:
        ct = color_profs[j]
        wt = w_vec * ct
        denom = float(np.dot(wt, wt)) + 1e-4
        alpha = float(np.clip(np.dot(wq, wt) / denom, 0.65, 1.35))
        cdist = float(np.linalg.norm(wq - alpha * wt))
        ev = sift_ev.get(j, 0.0)
        total = 0.65 * float(np.log1p(ev)) - 5.5 * cdist
        if total > best_total:
            best_total = total
            best_j = j

    if best_j == idx:
        return idx, quad
    if best_j in sift_quad:
        return best_j, sift_quad[best_j]
    A_best = compose_affine(A_canon, nbrs[best_j])
    c_corners = np.float32([[0, 0], [CANON_W - 1, 0], [CANON_W - 1, CANON_H - 1], [0, CANON_H - 1]])
    new_quad = cv2.transform(c_corners[None], A_best)[0]
    new_quad = np.clip(new_quad, (0, 0), (w_img - 1, h_img - 1)).astype(np.float32)
    if cv2.isContourConvex(new_quad) and cv2.contourArea(new_quad) >= 1:
        return best_j, new_quad
    return best_j, quad


def detect(rgb, state):
    cv2.setRNGSeed(1)
    keys, bank, indices, color_profs, nbr_mats = state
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
            candidates.append((float(scores[i]), i, pts, A_c, None, float(scores[i]) * 2.0))

    # Group overlapping proposals so competing same-note template votes are retained for color+SIFT fusion.
    clusters = []
    for cand in sorted(candidates, key=lambda x: -x[0]):
        pts = cand[2]
        area_p = cv2.contourArea(pts)
        attached = False
        for primary, members in clusters:
            other = primary[2]
            if cv2.intersectConvexConvex(pts, other)[0] > 0.65 * min(area_p, cv2.contourArea(other)):
                members.append(cand)
                attached = True
                break
        if not attached:
            clusters.append((cand, [cand]))
            if len(clusters) == 32:
                break

    result = []
    for primary, members in clusters:
        idx, pts = resolve_cluster_denom(rgb, primary, members, color_profs, nbr_mats)
        denom, side = keys[idx]
        result.append({"denom": denom, "side": side, "quad": pts.tolist()})
    return result
