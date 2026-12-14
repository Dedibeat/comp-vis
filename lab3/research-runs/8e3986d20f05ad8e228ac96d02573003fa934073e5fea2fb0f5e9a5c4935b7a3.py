"""Recognize notes by their borders or by constellations of printed details."""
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
        # Give each occupied region a turn before filling up on busy texture.
        cells = {}
        ranked = []
        for p in sorted(sift.detect(gray, None), key=lambda p: -p.response):
            cell = (int(p.pt[0]) // 80, int(p.pt[1]) // 80)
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


def local_candidates(gray, keys, refs, matcher):
    points, desc = local_features(gray, 1200, balanced=True)
    if desc is None:
        return []
    votes = [[] for _ in keys]
    for a, b in matcher.knnMatch(desc, k=2):
        if a.distance < 0.80 * b.distance:
            votes[a.imgIdx].append((a.trainIdx, a.queryIdx))

    candidates = []
    h, w = gray.shape
    for key, (ref, corners), pairs in zip(keys, refs, votes):
        if len(pairs) < 6:
            continue
        src, dst = np.array(pairs).T
        src, dst = ref[src], points[dst]
        while len(src) >= 6:
            transform, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4)
            if transform is None:
                break
            inside = mask.ravel().astype(bool)
            if inside.sum() < 6:
                break
            # A small repeated ornament alone cannot locate the whole sheet.
            if cv2.contourArea(cv2.convexHull(src[inside])) > 0.01 * cv2.contourArea(corners):
                quad = cv2.transform(corners[None], transform)[0]
                quad = np.clip(quad, (0, 0), (w-1, h-1)).astype(np.float32)
                if cv2.isContourConvex(quad) and cv2.contourArea(quad) >= 1:
                    candidates.append((1.0 + float(inside.sum()), key, quad))
            src, dst = src[~inside], dst[~inside]
    return candidates


def color_outlines(rgb):
    small = cv2.pyrDown(rgb)
    smooth = cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)
    rim = np.concatenate((smooth[0], smooth[-1], smooth[:, 0], smooth[:, -1]))
    residual = smooth - np.median(rim, axis=0)
    distance = np.sqrt(np.mean(residual * residual, axis=2)).astype(np.uint8)
    _, mask = cv2.threshold(distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for c in contours:
        if cv2.contourArea(c) < mask.size * 0.015:
            continue
        q = cv2.approxPolyDP(c, 0.025 * cv2.arcLength(c, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            q = cv2.boxPoints(cv2.minAreaRect(c))
        q = np.clip(2 * q.reshape(4, 2), (0, 0), (rgb.shape[1]-1, rgb.shape[0]-1))
        if cv2.isContourConvex(q.astype(np.float32)):
            quads.append(q.astype(np.float32))
    return quads


def detect(rgb, state):
    keys, bank, refs, matcher = state
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 25, 75)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    target = np.float32([[0, 0], [127, 0], [127, 63], [0, 63]])
    candidates = local_candidates(gray, keys, refs, matcher)
    for contour in (*contours, *color_outlines(rgb)):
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
