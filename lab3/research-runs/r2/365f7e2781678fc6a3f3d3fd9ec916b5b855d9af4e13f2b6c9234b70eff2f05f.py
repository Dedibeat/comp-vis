"""Candidate detector: multi-k RootSIFT + homography refinement with 3-signal (SIFT + discriminative structure + ink-chroma) cluster fusion."""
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
    ch = cv2.GaussianBlur(ch, (0, 0), 1.8)
    ch /= np.sqrt((ch * ch).sum(axis=2, keepdims=True) + 25.0)
    ch -= ch.mean(axis=2, keepdims=True)
    ch /= np.sqrt((ch * ch).sum(axis=2, keepdims=True) + 1e-6)
    return ch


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


def aff_to_h(M):
    return np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])


def valid_projected_quad(quad, w, h, max_edge_ratio=1.85):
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
    if quad[:, 0].min() < -0.25 * w or quad[:, 0].max() > 1.25 * w:
        return None
    if quad[:, 1].min() < -0.25 * h or quad[:, 1].max() > 1.25 * h:
        return None
    clipped = np.clip(quad, (0, 0), (w - 1, h - 1)).astype(np.float32)
    if not cv2.isContourConvex(clipped) or cv2.contourArea(clipped) < 100.0:
        return None
    return clipped


def prepare(templates):
    keys = list(templates)
    bank, scans, color_profs, canon_grays = [], [], [], []
    cv2.setRNGSeed(1)
    for key in keys:
        rgb = templates[key]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        bank.append(descriptor(gray))
        color_profs.append(tmpl_color_profile(rgb))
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
                sharp_feats.append((cpts, desc))
        matcher.add(descriptors)
        matcher.train()
        indices.append((refs, matcher))

    # Reuse the sharp FLANN index across all 600 keypoints/template for complete same-side family discovery.
    n = len(keys)
    sharp_matcher = indices[0][1]
    pair_votes = {}
    for i in range(n):
        _, d1 = sharp_feats[i]
        for nbrs in sharp_matcher.knnMatch(d1, k=10):
            if len(nbrs) < 10:
                continue
            d_bg = nbrs[9].distance
            if d_bg <= 1e-6:
                continue
            seen = set()
            for nm in nbrs[:9]:
                j = nm.imgIdx
                if j <= i or j in seen or keys[i][1] != keys[j][1]:
                    continue
                seen.add(j)
                if nm.distance < 0.82 * d_bg:
                    pair_votes.setdefault((i, j), []).append((nm.queryIdx, nm.trainIdx))

    nbr_aff = [{i: np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])} for i in range(n)]
    nbr_mats = [{i: np.eye(3, dtype=np.float64)} for i in range(n)]
    for (i, j), pv in pair_votes.items():
        if len(pv) < 16:
            continue
        p1 = sharp_feats[i][0]
        p2 = sharp_feats[j][0]
        s = np.float32([p1[a] for a, _ in pv])
        t = np.float32([p2[b] for _, b in pv])
        M_ij, mask = cv2.estimateAffine2D(s, t, ransacReprojThreshold=2.5)
        if M_ij is None or mask is None or int(mask.sum()) < 30:
            continue
        det = float(M_ij[0, 0] * M_ij[1, 1] - M_ij[0, 1] * M_ij[1, 0])
        if 0.65 < det < 1.55:
            M_ij = M_ij.astype(np.float32)
            M_ji = cv2.invertAffineTransform(M_ij).astype(np.float32)
            nbr_aff[i][j] = M_ji
            nbr_aff[j][i] = M_ij
            nbr_mats[i][j] = aff_to_h(M_ji)
            nbr_mats[j][i] = aff_to_h(M_ij)

    # Precompute dense orientation ONCE per template (22 calls) and warp into padded aligned family frames.
    base_ors = [dense_orient(g.astype(np.float32)).astype(np.float32) for g in canon_grays]
    struct_families = []
    for i in range(n):
        entries = {}
        ors = []
        for j, M_ji in nbr_aff[i].items():
            M_pad = M_ji.copy()
            M_pad[0, 2] += PAD_X
            M_pad[1, 2] += PAD_Y
            or_j = cv2.warpAffine(
                base_ors[j], M_pad, (FULL_W, FULL_H),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ).astype(np.float32)
            entries[j] = or_j
            ors.append(or_j)
        if len(ors) > 1:
            disc = np.sqrt(np.stack(ors, axis=0).var(axis=0).sum(axis=2))
            disc = (disc / (float(disc.mean()) + 1e-6)).astype(np.float32)
        else:
            disc = np.ones((FULL_H, FULL_W), dtype=np.float32)
        struct_families.append((entries, disc))

    return keys, np.stack(bank), indices, color_profs, nbr_mats, struct_families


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
        S_scale = np.array([[sw / CANON_W, 0.0, 0.0], [0.0, sh / CANON_H, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        while len(src) >= 6:
            sim, sim_mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4.5)
            if sim is None:
                break
            sim_in = sim_mask.ravel().astype(bool)
            n_sim = int(sim_in.sum())
            if n_sim < 6:
                break

            pred_sim = cv2.transform(src[None], sim)[0]
            err_sim = np.linalg.norm(pred_sim - dst, axis=1)
            pool = err_sim < 12.0

            best_H = aff_to_h(sim)
            best_in = sim_in
            best_quad = None
            is_proj = False

            if int(pool.sum()) >= 10:
                H, h_mask = cv2.findHomography(src[pool], dst[pool], cv2.RANSAC, 4.0)
                if H is not None and h_mask is not None:
                    h_in_loc = h_mask.ravel().astype(bool)
                    if int(h_in_loc.sum()) >= 10 and cv2.contourArea(cv2.convexHull(src[pool][h_in_loc])) > 0.04 * tmpl_area:
                        q_h = cv2.perspectiveTransform(corners[None], H)[0]
                        q_valid = valid_projected_quad(q_h, w, h, max_edge_ratio=1.85)
                        if q_valid is not None:
                            p_all = cv2.perspectiveTransform(src[None], H)[0]
                            h_in = np.linalg.norm(p_all - dst, axis=1) < 4.0
                            if int(h_in.sum()) >= max(10, n_sim):
                                best_H = H
                                best_in = h_in
                                best_quad = q_valid
                                is_proj = True

            if best_quad is None and int(pool.sum()) >= 7:
                aff, a_mask = cv2.estimateAffine2D(src[pool], dst[pool], ransacReprojThreshold=4.0)
                if aff is not None and a_mask is not None:
                    a_in_loc = a_mask.ravel().astype(bool)
                    if int(a_in_loc.sum()) >= 7 and cv2.contourArea(cv2.convexHull(src[pool][a_in_loc])) > 0.02 * tmpl_area:
                        q_a = cv2.transform(corners[None], aff)[0]
                        q_valid = valid_projected_quad(q_a, w, h, max_edge_ratio=1.5)
                        if q_valid is not None:
                            p_all = cv2.transform(src[None], aff)[0]
                            a_in = np.linalg.norm(p_all - dst, axis=1) < 4.0
                            if int(a_in.sum()) >= max(7, n_sim):
                                best_H = aff_to_h(aff)
                                best_in = a_in
                                best_quad = q_valid
                                is_proj = True

            if best_quad is None:
                q_s = cv2.transform(corners[None], sim)[0]
                q_s = np.clip(q_s, (0, 0), (w - 1, h - 1)).astype(np.float32)
                if cv2.isContourConvex(q_s) and cv2.contourArea(q_s) >= 1:
                    best_quad = q_s

            n_in = int(best_in.sum())
            if best_quad is not None and n_in >= 6:
                u_cnt = int(u_strong[best_in].sum())
                s_cnt = int(s_strong[best_in].sum())
                t1_cnt = int(is_top1[best_in].sum())
                if ((u_cnt >= 2 or (u_cnt >= 1 and s_cnt >= 4) or s_cnt >= 6)
                        and cv2.contourArea(cv2.convexHull(src[best_in])) > 0.01 * tmpl_area):
                    score = 1.0 + 1.5 * u_cnt + 0.6 * t1_cnt + 0.35 * s_cnt + 0.15 * n_in
                    H_canon = best_H @ S_scale
                    in_canon = np.empty((n_in, 2), dtype=np.float32)
                    in_canon[:, 0] = src[best_in, 0] * (CANON_W / max(sw, 1))
                    in_canon[:, 1] = src[best_in, 1] * (CANON_H / max(sh, 1))
                    candidates.append((score, idx, best_quad, H_canon, in_canon, u_cnt + 0.5 * t1_cnt, is_proj))

            src = src[~best_in]
            dst = dst[~best_in]
            u_strong = u_strong[~best_in]
            s_strong = s_strong[~best_in]
            is_top1 = is_top1[~best_in]
    return candidates


def resolve_cluster_denom(rgb, ones, primary, members, color_profs, nbr_mats, struct_families):
    _, idx, quad, H_canon, in_canon, _, is_proj = primary
    nbrs = nbr_mats[idx]
    if len(nbrs) <= 1:
        return idx, quad

    h_img, w_img = rgb.shape[:2]
    T_unpad = np.array([[1.0, 0.0, -PAD_X], [0.0, 1.0, -PAD_Y], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_full = H_canon @ T_unpad
    full_rgb = cv2.warpPerspective(
        rgb, H_full, (FULL_W, FULL_H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    full_in = cv2.warpPerspective(
        ones, H_full, (FULL_W, FULL_H),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 127

    w_rgb = full_rgb[PAD_Y:PAD_Y + CANON_H, PAD_X:PAD_X + CANON_W]
    in_frame = full_in[PAD_Y:PAD_Y + CANON_H, PAD_X:PAD_X + CANON_W]

    # 1. Homography-aligned discriminative structural correlation on padded canvas.
    entries, disc = struct_families[idx]
    corrs = {}
    struct_scores = {}
    if int(full_in.sum()) >= 150:
        full_gray = cv2.cvtColor(full_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        q_or = dense_orient(full_gray)
        in_f = full_in.astype(np.float32)
        for j, t_or in entries.items():
            dot = (q_or * t_or).sum(axis=2)
            corrs[j] = cv2.GaussianBlur(dot, (0, 0), 2.5) * in_f
        V = np.clip(np.max(np.stack(list(corrs.values()), axis=0), axis=0), 0.0, 1.0)
        W_map = V * (1.0 + 1.5 * disc)
        w_denom = float(W_map.sum())
        if w_denom >= 25.0:
            for j, c in corrs.items():
                struct_scores[j] = float((c * W_map).sum() / w_denom)

    # 2. Adaptive paper-normalized dark-ink log-chromaticity on unoccluded inlier neighborhood.
    color_dists = None
    if in_canon is not None and len(in_canon) >= 4:
        vis_u8 = np.zeros((CANON_H, CANON_W), dtype=np.uint8)
        for px, py in in_canon:
            cv2.circle(vis_u8, (int(round(px)), int(round(py))), 22, 255, -1)
        vis_mask = (vis_u8 > 0) & in_frame
        if int(vis_mask.sum()) < 200:
            vis_mask = in_frame
    else:
        vis_mask = in_frame

    if int(vis_mask.sum()) >= 80:
        w_gray = cv2.cvtColor(w_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        vis_g = w_gray[vis_mask]
        unclip = vis_mask & (w_rgb.max(axis=2) < 242) & (w_rgb.min(axis=2) > 10)
        if int(unclip.sum()) >= 60:
            ug = w_gray[unclip]
            pm = unclip & (w_gray >= float(np.percentile(ug, 90)))
        else:
            pm = vis_mask & (w_gray >= float(np.percentile(vis_g, 92))) & (w_gray > 10)
        p25 = float(np.percentile(vis_g, 25))
        im = vis_mask & (w_gray <= p25) & (w_gray > 8)
        if int(im.sum()) < 20:
            im = vis_mask & (w_gray <= p25)
        if int(pm.sum()) >= 10 and int(im.sum()) >= 10:
            paper = np.median(w_rgb[pm].astype(np.float32), axis=0)
            u_paper = log_chroma(paper)
            paper_rb_gm = to_rb_gm(u_paper)
            ink = np.median(w_rgb[im].astype(np.float32), axis=0)
            cq = to_rb_gm(log_chroma(ink) - u_paper).astype(np.float32)

            wb_rb = abs(float(paper_rb_gm[0]))
            w_rb = float(np.exp(-((wb_rb / 0.16) ** 2)))
            clip_frac = float((w_rgb.max(axis=2)[vis_mask] >= 245).mean())
            if clip_frac > 0.25 and wb_rb > 0.08:
                w_rb *= 0.5
            w_vec = np.array([w_rb, 1.25], dtype=np.float32)
            wq = w_vec * cq
            color_dists = {}
            for j in nbrs:
                wt = w_vec * color_profs[j]
                denom_c = float(np.dot(wt, wt)) + 1e-4
                alpha = float(np.clip(np.dot(wq, wt) / denom_c, 0.65, 1.35))
                color_dists[j] = float(np.linalg.norm(wq - alpha * wt))

    # 3. Pairwise discriminative runoff fusing capped SIFT evidence, pairwise structural margin, and ink chroma.
    sift_ev = {}
    sift_quad = {}
    for _, m_idx, m_quad, _, _, m_ev, _ in members:
        if m_ev > sift_ev.get(m_idx, -1.0):
            sift_ev[m_idx] = m_ev
            sift_quad[m_idx] = m_quad

    w_st = 3.5 if is_proj else 1.8
    prelim = []
    for j in nbrs:
        ev = sift_ev.get(j, 0.0)
        sc = 0.40 * float(np.log1p(ev))
        if color_dists is not None:
            sc -= 5.0 * color_dists[j]
        if struct_scores:
            sc += w_st * struct_scores.get(j, 0.0)
        prelim.append((sc, j))
    prelim.sort(reverse=True)
    top_js = [j for _, j in prelim[:4]]
    if idx not in top_js:
        top_js.append(idx)

    if len(top_js) >= 2 and corrs:
        totals = {j: 0.0 for j in top_js}
        for ai in range(len(top_js)):
            a = top_js[ai]
            for bi in range(ai + 1, len(top_js)):
                b = top_js[bi]
                sift_ab = float(np.clip(
                    0.35 * (np.log1p(sift_ev.get(a, 0.0)) - np.log1p(sift_ev.get(b, 0.0))),
                    -0.95, 0.95,
                ))
                col_ab = 5.0 * (color_dists[b] - color_dists[a]) if color_dists is not None else 0.0
                diff_ab = np.sqrt(((entries[a] - entries[b]) ** 2).sum(axis=2))
                V_ab = np.clip(np.maximum(corrs[a], corrs[b]), 0.0, 1.0)
                W_ab = V_ab * diff_ab
                w_sum = float(W_ab.sum())
                s_ab = float(((corrs[a] - corrs[b]) * W_ab).sum() / w_sum) if w_sum >= 25.0 else 0.0
                margin = sift_ab + w_st * s_ab + col_ab
                totals[a] += margin
                totals[b] -= margin
        best_j = max(top_js, key=lambda j: totals[j])
    else:
        best_j = prelim[0][1]

    if best_j == idx:
        return idx, quad
    if best_j in sift_quad:
        return best_j, sift_quad[best_j]
    H_best = H_canon @ nbrs[best_j]
    c_corners = np.float32([[0, 0], [CANON_W - 1, 0], [CANON_W - 1, CANON_H - 1], [0, CANON_H - 1]])
    new_quad = cv2.perspectiveTransform(c_corners[None], H_best)[0]
    q_valid = valid_projected_quad(new_quad, w_img, h_img, max_edge_ratio=2.2)
    if q_valid is not None:
        return best_j, q_valid
    return best_j, quad


def detect(rgb, state):
    cv2.setRNGSeed(1)
    keys, bank, indices, color_profs, nbr_mats, struct_families = state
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
            H_c = cv2.getPerspectiveTransform(target, src_pts).astype(np.float64)
            candidates.append((float(scores[i]), i, pts, H_c, None, float(scores[i]) * 2.0, True))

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

    ones = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    result = []
    for primary, members in clusters:
        idx, pts = resolve_cluster_denom(rgb, ones, primary, members, color_profs, nbr_mats, struct_families)
        denom, side = keys[idx]
        result.append({"denom": denom, "side": side, "quad": pts.tolist()})
    return result
