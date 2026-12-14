"""Candidate detector: RootSIFT + contour localization with regularized homography/affine refinement."""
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
    for key in keys:
        gray = cv2.cvtColor(templates[key], cv2.COLOR_RGB2GRAY)
        bank.append(descriptor(gray))
        scale = min(1.0, 384 / max(gray.shape))
        scans.append(cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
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


def valid_projected_quad(quad, w, h, max_edge_ratio=2.0):
    if not np.all(np.isfinite(quad)):
        return None
    if cv2.contourArea(quad, oriented=True) <= 10.0 or not cv2.isContourConvex(quad):
        return None
    e0 = float(np.linalg.norm(quad[1] - quad[0]))
    e1 = float(np.linalg.norm(quad[2] - quad[1]))
    e2 = float(np.linalg.norm(quad[3] - quad[2]))
    e3 = float(np.linalg.norm(quad[0] - quad[3]))
    if min(e0, e1, e2, e3) < 8.0:
        return None
    if max(e0 / e2, e2 / e0, e1 / e3, e3 / e1) > max_edge_ratio:
        return None
    aspect = (e0 + e2) / max(e1 + e3, 1e-6)
    if not (0.85 <= aspect <= 4.5):
        return None
    # Reject quads mostly outside the image frame
    if quad[:, 0].min() < -0.25 * w or quad[:, 0].max() > 1.25 * w:
        return None
    if quad[:, 1].min() < -0.25 * h or quad[:, 1].max() > 1.25 * h:
        return None
    clipped = np.clip(quad, (0, 0), (w - 1, h - 1)).astype(np.float32)
    if not cv2.isContourConvex(clipped) or cv2.contourArea(clipped) < 100.0:
        return None
    return clipped


def local_candidates(gray, points, desc, keys, refs, matcher):
    votes = [[] for _ in keys]
    for a, b in matcher.knnMatch(desc, k=2):
        if a.distance < 0.92 * b.distance:
            votes[a.imgIdx].append((a.trainIdx, a.queryIdx, a.distance < 0.80 * b.distance))

    candidates = []
    h, w = gray.shape
    for key, (ref, corners), pairs in zip(keys, refs, votes):
        if len(pairs) < 6:
            continue
        src, dst, strong = np.array(pairs).T
        src, dst = ref[src], points[dst]
        tmpl_area = cv2.contourArea(corners)
        while len(src) >= 6:
            # Seed with 2-point similarity (tolerant to tilt) to isolate one note instance.
            sim, sim_mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=7.0)
            if sim is None:
                break
            sim_in = sim_mask.ravel().astype(bool)
            if sim_in.sum() < 6:
                break

            # Gather all correspondences near the similarity seed for perspective/affine refinement.
            pred_sim = cv2.transform(src[None], sim)[0]
            err_sim = np.linalg.norm(pred_sim - dst, axis=1)
            pool = err_sim < 14.0
            best_quad = None
            best_in = err_sim < 4.0

            # 1. Try 8-DOF projective homography when well-supported across the note.
            if int(pool.sum()) >= 10:
                H, h_mask = cv2.findHomography(src[pool], dst[pool], cv2.RANSAC, 4.0)
                if H is not None and h_mask is not None:
                    h_in_local = h_mask.ravel().astype(bool)
                    if int(h_in_local.sum()) >= 10:
                        hull_area = cv2.contourArea(cv2.convexHull(src[pool][h_in_local]))
                        if hull_area > 0.04 * tmpl_area:
                            q_h = cv2.perspectiveTransform(corners[None], H)[0]
                            q_valid = valid_projected_quad(q_h, w, h, max_edge_ratio=1.85)
                            if q_valid is not None:
                                # Recompute inliers over all remaining points using H
                                p_all = cv2.perspectiveTransform(src[None], H)[0]
                                h_in = np.linalg.norm(p_all - dst, axis=1) < 4.0
                                if int(h_in.sum()) >= max(10, int(best_in.sum())):
                                    best_quad = q_valid
                                    best_in = h_in

            # 2. Fall back to 6-DOF affine (handles 3D foreshortening without trapezoid blow-up).
            if best_quad is None and int(pool.sum()) >= 7:
                aff, a_mask = cv2.estimateAffine2D(src[pool], dst[pool], ransacReprojThreshold=4.0)
                if aff is not None and a_mask is not None:
                    a_in_local = a_mask.ravel().astype(bool)
                    if int(a_in_local.sum()) >= 7:
                        hull_area = cv2.contourArea(cv2.convexHull(src[pool][a_in_local]))
                        if hull_area > 0.02 * tmpl_area:
                            q_a = cv2.transform(corners[None], aff)[0]
                            q_valid = valid_projected_quad(q_a, w, h, max_edge_ratio=1.5)
                            if q_valid is not None:
                                p_all = cv2.transform(src[None], aff)[0]
                                a_in = np.linalg.norm(p_all - dst, axis=1) < 4.0
                                if int(a_in.sum()) >= max(7, int(best_in.sum())):
                                    best_quad = q_valid
                                    best_in = a_in

            # 3. Fall back to strict 4-DOF similarity (safest for sparse/occluded strips).
            if best_quad is None:
                sim4, m4 = cv2.estimateAffinePartial2D(src[pool], dst[pool], ransacReprojThreshold=4.0)
                if sim4 is not None and m4 is not None:
                    p_all = cv2.transform(src[None], sim4)[0]
                    s_in = np.linalg.norm(p_all - dst, axis=1) < 4.0
                    if int(s_in.sum()) >= 6:
                        q_s = cv2.transform(corners[None], sim4)[0]
                        q_s = np.clip(q_s, (0, 0), (w - 1, h - 1)).astype(np.float32)
                        if cv2.isContourConvex(q_s) and cv2.contourArea(q_s) >= 1:
                            best_quad = q_s
                            best_in = s_in

            consume = best_in | sim_in
            if best_quad is not None and int(best_in.sum()) >= 6:
                anchors = int(strong[best_in].sum())
                if anchors >= 2 and cv2.contourArea(cv2.convexHull(src[best_in])) > 0.01 * tmpl_area:
                    candidates.append((1.0 + 0.5 * (anchors + int(best_in.sum())), key, best_quad))
            src, dst, strong = src[~consume], dst[~consume], strong[~consume]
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
