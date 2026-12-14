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
    bank, refs, descriptors = [], [], []
    cv2.setRNGSeed(1)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    for key in keys:
        gray = cv2.cvtColor(templates[key], cv2.COLOR_RGB2GRAY)
        bank.append(descriptor(gray))
        scale = min(1.0, 384 / max(gray.shape))
        scan = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = scan.shape
        sharp, soft = local_features(scan, 600), local_features(cv2.GaussianBlur(scan, (0, 0), 2.5), 600)
        refs.append((np.vstack((sharp[0], soft[0])),
                     np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])))
        descriptors.append(np.vstack((sharp[1], soft[1])))
    matcher.add(descriptors)
    matcher.train()
    return keys, np.stack(bank), refs, matcher


def local_candidates(gray, points, desc, keys, refs, matcher):
    votes = [[] for _ in keys]
    for a, *others in matcher.knnMatch(desc, k=4):
        ref = refs[a.imgIdx][0]
        for b in others:
            # Two focus versions of the same mark are not competing identities.
            if a.imgIdx == b.imgIdx and np.linalg.norm(ref[a.trainIdx] - ref[b.trainIdx]) < 4:
                continue
            if a.distance < 0.92 * b.distance:
                votes[a.imgIdx].append((a.trainIdx, a.queryIdx, a.distance < 0.80 * b.distance))
            break

    candidates = []
    h, w = gray.shape
    for key, (ref, corners), pairs in zip(keys, refs, votes):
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
            # A small repeated ornament alone cannot locate the whole sheet.
            # Repeated motifs can confirm, but not initiate, a note hypothesis.
            anchors = int(strong[inside].sum())
            if anchors >= 2 and cv2.contourArea(cv2.convexHull(src[inside])) > 0.01 * cv2.contourArea(corners):
                quad = cv2.transform(corners[None], transform)[0]
                quad = np.clip(quad, (0, 0), (w-1, h-1)).astype(np.float32)
                if cv2.isContourConvex(quad) and cv2.contourArea(quad) >= 1:
                    candidates.append((1.0 + 0.5 * (anchors + inside.sum()), key, quad))
            src, dst, strong = src[~inside], dst[~inside], strong[~inside]
    return candidates


def detect(rgb, state):
    keys, bank, refs, matcher = state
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
        candidates = local_candidates(gray, points, features, keys, refs, matcher)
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
