"""Recognize notes by their borders or by constellations of printed details."""
import cv2
import numpy as np


def descriptor(gray):
    patch = cv2.resize(gray, (64, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    patch -= cv2.GaussianBlur(patch, (0, 0), 3)
    patch -= patch.mean()
    return patch.ravel() / max(float(np.linalg.norm(patch)), 1.0)


def local_features(gray, limit):
    sift = cv2.SIFT_create(nfeatures=limit, contrastThreshold=0.018)
    points, desc = sift.detectAndCompute(gray, None)
    if desc is not None:
        desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1)
        np.sqrt(desc, out=desc)
    return np.float32([p.pt for p in points]).reshape(-1, 2), desc


def prepare(templates):
    keys = list(templates)
    bank, refs, descriptors = [], [], []
    cv2.setRNGSeed(1)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    for key in keys:
        gray = cv2.cvtColor(templates[key], cv2.COLOR_RGB2GRAY)
        bank.append(descriptor(gray))
        scale = min(1.0, 384 / max(gray.shape))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = gray.shape
        points, desc = local_features(gray, 600)
        refs.append((points, np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])))
        descriptors.append(desc)
    matcher.add(descriptors)
    matcher.train()
    return keys, np.stack(bank), refs, matcher


def local_candidates(gray, keys, bank, refs, matcher):
    points, desc = local_features(gray, 1200)
    if desc is None:
        return []
    votes = [[] for _ in keys]
    for a, b in matcher.knnMatch(desc, k=2):
        if a.distance < 0.80 * b.distance:
            votes[a.imgIdx].append((a.trainIdx, a.queryIdx))

    candidates = []
    h, w = gray.shape
    target = np.float32([[0, 0], [127, 0], [127, 63], [0, 63]])
    for key, pattern, (ref, corners), pairs in zip(keys, bank, refs, votes):
        if len(pairs) < 2:
            continue
        src, dst = np.array(pairs).T
        src, dst = ref[src], points[dst]
        while len(src) >= 2:
            transform, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4)
            if transform is None or not np.isfinite(transform).all():
                break
            inside = mask.ravel().astype(bool)
            n = int(inside.sum())
            if n < 2:
                break
            support = src[inside]
            quad = cv2.transform(corners[None], transform)[0]
            quad = np.clip(quad, (0, 0), (w-1, h-1)).astype(np.float32)
            if cv2.isContourConvex(quad) and cv2.contourArea(quad) >= 1:
                if n >= 6 and cv2.contourArea(cv2.convexHull(support)) > 0.01 * cv2.contourArea(corners):
                    candidates.append((1.0 + n, key, quad))
                elif np.linalg.norm(np.ptp(support, axis=0)) > 0.15 * corners[2, 0]:
                    # Two separated landmarks suggest a pose; the print must confirm it.
                    warp = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(quad, target), (128, 64))
                    score = float(pattern @ descriptor(warp))
                    if score >= 0.26:
                        candidates.append((score, key, quad))
            src, dst = src[~inside], dst[~inside]
    return candidates


def detect(rgb, state):
    keys, bank, refs, matcher = state
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 25, 75)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    target = np.float32([[0, 0], [127, 0], [127, 63], [0, 63]])
    candidates = local_candidates(gray, keys, bank, refs, matcher)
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
