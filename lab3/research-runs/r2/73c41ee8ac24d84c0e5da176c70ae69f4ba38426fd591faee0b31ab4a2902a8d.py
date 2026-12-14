"""Candidate detector: full-resolution finer-grid RootSIFT (1600 kps, cT=0.013, 12x9 cells) with 4D Hough clustering, homography refinement, and 3-signal fusion."""
import cv2
import numpy as np


CANON_W, CANON_H = 128, 64
PAD_X, PAD_Y = 10, 6
FULL_W, FULL_H = CANON_W + 2 * PAD_X, CANON_H + 2 * PAD_Y
HP_W, HP_H = 256, 128


def highpass(gray_f):
    return (gray_f - cv2.GaussianBlur(gray_f, (0, 0), 4.0)).astype(np.float32)


def descriptor(gray):
    patch = cv2.resize(gray, (64, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    patch -= cv2.GaussianBlur(patch, (0, 0), 3)
    patch -= patch.mean()
    return patch.ravel() / max(float(np.linalg.norm(patch)), 1.0)


def local_features(gray, limit, balanced=False, contrast=0.018, grid_cols=8):
    sift = cv2.SIFT_create(nfeatures=0 if balanced else limit, contrastThreshold=contrast)
    points, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(points) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), None
    if balanced and len(points) > limit:
        cells = {}
        ranked = []
        cell_size = max(1, gray.shape[1] // grid_cols)
        for idx_p, p in sorted(enumerate(points), key=lambda ip: -ip[1].response):
            cell = (int(p.pt[0]) // cell_size, int(p.pt[1]) // cell_size)
            rank = cells.get(cell, 0)
            ranked.append((rank, idx_p))
            cells[cell] = rank + 1
        chosen = [idx_p for _, idx_p in sorted(ranked, key=lambda pair: pair[0])[:limit]]
        points = [points[i] for i in chosen]
        desc = desc[chosen]
    desc = desc.copy()
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1)
    np.sqrt(desc, out=desc)
    pts = np.float32([p.pt for p in points]).reshape(-1, 2)
    sizes = np.float32([p.size for p in points])
    angles = np.float32([p.angle for p in points])
    return pts, sizes, angles, desc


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
    u_paper = to_rb_gm(log_chroma(paper)).astype(np.float32)
    c_global = (to_rb_gm(log_chroma(ink)) - u_paper).astype(np.float32)
    u_map = cv2.GaussianBlur(to_rb_gm(log_chroma(img.astype(np.float32))), (0, 0), 1.5)
    du_map = (u_map - u_paper[None, None, :]).astype(np.float32)
    return c_global, du_map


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
    if min(e0, e1, e2, e3) < 16.0:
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
    if not cv2.isContourConvex(clipped) or cv2.contourArea(clipped) < 800.0:
        return None
    return clipped


def prepare(templates):
    keys = list(templates)
    bank, scans, color_profs, base_dus, canon_grays, base_hps = [], [], [], [], [], []
    cv2.setRNGSeed(1)
    for key in keys:
        rgb = templates[key]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        bank.append(descriptor(gray))
        c_glob, du_map = tmpl_color_profile(rgb)
        color_profs.append(c_glob)
        base_dus.append(du_map)
        canon_grays.append(cv2.resize(gray, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA))
        g_hp = cv2.resize(gray, (HP_W, HP_H), interpolation=cv2.INTER_AREA).astype(np.float32)
        p5, p95 = float(np.percentile(g_hp, 5)), float(np.percentile(g_hp, 95))
        g_hp = np.clip((g_hp - p5) * (220.0 / max(p95 - p5, 20.0)) + 20.0, 0.0, 255.0)
        base_hps.append(highpass(g_hp))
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
            points, sizes, angles, desc = local_features(gray, 600, contrast=0.018)
            corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            refs.append((points, sizes, angles, corners, (w, h)))
            descriptors.append(desc)
            if sigma == 0:
                cpts = np.empty_like(points)
                cpts[:, 0] = points[:, 0] * (CANON_W / max(w, 1))
                cpts[:, 1] = points[:, 1] * (CANON_H / max(h, 1))
                sharp_feats.append((cpts, desc))
        matcher.add(descriptors)
        matcher.train()
        indices.append((refs, matcher))

    n = len(keys)
    nbr_aff = [{i: np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])} for i in range(n)]
    nbr_mats = [{i: np.eye(3, dtype=np.float64)} for i in range(n)]
    for i in range(n):
        p1, d1 = sharp_feats[i]
        for j in range(i + 1, n):
            if keys[i][1] != keys[j][1]:
                continue
            p2, d2 = sharp_feats[j]
            sim_mat = d1 @ d2.T
            top2 = np.argpartition(sim_mat, -2, axis=1)[:, -2:]
            row_idx = np.arange(len(d1))
            s0 = sim_mat[row_idx, top2[:, 1]]
            s1 = sim_mat[row_idx, top2[:, 0]]
            swap = s0 < s1
            best_col = np.where(swap, top2[:, 0], top2[:, 1])
            best_s = np.where(swap, s1, s0)
            sec_s = np.where(swap, s0, s1)
            d0_sq = np.maximum(2.0 - 2.0 * best_s, 0.0)
            d1_sq = np.maximum(2.0 - 2.0 * sec_s, 1e-6)
            good_mask = d0_sq < 0.6084 * d1_sq
            if int(good_mask.sum()) < 15:
                continue
            s = p1[good_mask]
            t = p2[best_col[good_mask]]
            M_ij, mask = cv2.estimateAffine2D(s, t, ransacReprojThreshold=2.5)
            if M_ij is None or mask is None or int(mask.sum()) < 38:
                continue
            det = float(M_ij[0, 0] * M_ij[1, 1] - M_ij[0, 1] * M_ij[1, 0])
            if 0.65 < det < 1.55:
                M_ij = M_ij.astype(np.float32)
                M_ji = cv2.invertAffineTransform(M_ij).astype(np.float32)
                nbr_aff[i][j] = M_ji
                nbr_aff[j][i] = M_ij
                nbr_mats[i][j] = aff_to_h(M_ji)
                nbr_mats[j][i] = aff_to_h(M_ij)

    base_ors = [dense_orient(g.astype(np.float32)).astype(np.float32) for g in canon_grays]
    struct_families = []
    for i in range(n):
        j_list = []
        ors = []
        dus = []
        hps = []
        for j, M_ji in nbr_aff[i].items():
            M_pad = M_ji.copy()
            M_pad[0, 2] += PAD_X
            M_pad[1, 2] += PAD_Y
            or_j = cv2.warpAffine(
                base_ors[j], M_pad, (FULL_W, FULL_H),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ).astype(np.float32)
            du_j = cv2.warpAffine(
                base_dus[j], M_ji, (CANON_W, CANON_H),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
            M_hp = M_ji.copy()
            M_hp[0, 2] *= (HP_W / CANON_W)
            M_hp[1, 2] *= (HP_H / CANON_H)
            hp_j = cv2.warpAffine(
                base_hps[j], M_hp, (HP_W, HP_H),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ).astype(np.float32)
            j_list.append(j)
            ors.append(or_j)
            dus.append(du_j)
            hps.append(hp_j)
        stacked = np.stack(ors, axis=0)
        stacked_du = np.stack(dus, axis=0)
        stacked_hp = np.stack(hps, axis=0)
        PW, PH, RAD = 28, 22, 4
        ys = list(range(RAD + 2, HP_H - PH - RAD + 1, 10))
        xs = list(range(RAD + 2, HP_W - PW - RAD + 1, 14))
        std_ok = [[float(stacked_hp[k, yy:yy + PH, xx:xx + PW].std()) >= 10.0 for xx in xs for yy in ys] for k in range(len(j_list))]
        coords = [(yy, xx) for xx in xs for yy in ys]
        pair_patches = {}
        for ka in range(len(j_list)):
            hp_a = stacked_hp[ka]
            ok_a = std_ok[ka]
            for kb in range(ka + 1, len(j_list)):
                hp_b = stacked_hp[kb]
                ok_b = std_ok[kb]
                plist = []
                for idx_c, (yy, xx) in enumerate(coords):
                    if not (ok_a[idx_c] and ok_b[idx_c]):
                        continue
                    pa = hp_a[yy:yy + PH, xx:xx + PW]
                    win_b = hp_b[yy - RAD:yy + PH + RAD, xx - RAD:xx + PW + RAD]
                    cross = float(cv2.matchTemplate(win_b, pa, cv2.TM_CCOEFF_NORMED).max())
                    if cross < 0.45:
                        plist.append((yy, xx, 1.0 - cross))
                pair_patches[(ka, kb)] = plist
                pair_patches[(kb, ka)] = plist
        if len(ors) > 1:
            disc = np.sqrt(stacked.var(axis=0).sum(axis=2))
            disc = (disc / (float(disc.mean()) + 1e-6)).astype(np.float32)
        else:
            disc = np.ones((FULL_H, FULL_W), dtype=np.float32)
        struct_families.append((j_list, stacked, stacked_du, stacked_hp, disc, pair_patches))

    return keys, np.stack(bank), indices, color_profs, nbr_mats, struct_families


def fit_and_refine(src, dst, scales, dthetas, u_strong, s_strong, is_top1,
                   sub_mask, active_mask, corners, sw, sh, tmpl_area, w, h, idx, S_scale, sim_iters=220):
    sub_idx = np.flatnonzero(sub_mask)
    if len(sub_idx) < 5:
        return None, None
    if int(u_strong[sub_idx].sum()) == 0 and int(s_strong[sub_idx].sum()) < 4:
        return None, None
    sim, sim_mask = cv2.estimateAffinePartial2D(
        src[sub_idx], dst[sub_idx], ransacReprojThreshold=4.5, maxIters=sim_iters,
    )
    if sim is None or sim_mask is None:
        return None, None

    act_idx = np.flatnonzero(active_mask)
    pred_sim = cv2.transform(src[act_idx][None], sim)[0]
    err_sim = np.linalg.norm(pred_sim - dst[act_idx], axis=1)
    sim_in_act = err_sim < 4.5
    n_sim = int(sim_in_act.sum())
    if n_sim < 5:
        return None, None

    pool_act = err_sim < 12.0
    pool_idx = act_idx[pool_act]
    n_pool = len(pool_idx)

    best_H = aff_to_h(sim)
    best_in_idx = act_idx[sim_in_act]
    best_quad = None
    is_proj = False

    pool_ok = (int(u_strong[pool_idx].sum()) >= 1 or int(s_strong[pool_idx].sum()) >= 4)
    if pool_ok and n_pool >= 10:
        H, h_mask = cv2.findHomography(src[pool_idx], dst[pool_idx], cv2.RANSAC, 4.0, maxIters=200)
        if H is not None and h_mask is not None:
            h_in_loc = h_mask.ravel().astype(bool)
            if int(h_in_loc.sum()) >= 10 and cv2.contourArea(cv2.convexHull(src[pool_idx][h_in_loc])) > 0.04 * tmpl_area:
                q_h = cv2.perspectiveTransform(corners[None], H)[0]
                q_valid = valid_projected_quad(q_h, w, h, max_edge_ratio=1.85)
                if q_valid is not None:
                    p_all = cv2.perspectiveTransform(src[act_idx][None], H)[0]
                    h_in_act = np.linalg.norm(p_all - dst[act_idx], axis=1) < 4.0
                    if int(h_in_act.sum()) >= max(10, n_sim):
                        best_H = H
                        best_in_idx = act_idx[h_in_act]
                        best_quad = q_valid
                        is_proj = True

    if pool_ok and best_quad is None and n_pool >= 7:
        aff, a_mask = cv2.estimateAffine2D(src[pool_idx], dst[pool_idx], ransacReprojThreshold=4.0, maxIters=200)
        if aff is not None and a_mask is not None:
            a_in_loc = a_mask.ravel().astype(bool)
            if int(a_in_loc.sum()) >= 7 and cv2.contourArea(cv2.convexHull(src[pool_idx][a_in_loc])) > 0.02 * tmpl_area:
                q_a = cv2.transform(corners[None], aff)[0]
                q_valid = valid_projected_quad(q_a, w, h, max_edge_ratio=1.5)
                if q_valid is not None:
                    p_all = cv2.transform(src[act_idx][None], aff)[0]
                    a_in_act = np.linalg.norm(p_all - dst[act_idx], axis=1) < 4.0
                    if int(a_in_act.sum()) >= max(7, n_sim):
                        best_H = aff_to_h(aff)
                        best_in_idx = act_idx[a_in_act]
                        best_quad = q_valid
                        is_proj = True

    if best_quad is None:
        q_s = cv2.transform(corners[None], sim)[0]
        best_quad = valid_projected_quad(q_s, w, h, max_edge_ratio=1.5)

    n_in = len(best_in_idx)
    if best_quad is None or n_in < 5:
        return None, best_in_idx

    u_cnt = int(u_strong[best_in_idx].sum())
    s_cnt = int(s_strong[best_in_idx].sum())
    t1_cnt = int(is_top1[best_in_idx].sum())
    hull = cv2.contourArea(cv2.convexHull(src[best_in_idx]))

    m_ang = float(np.rad2deg(np.arctan2(sim[1, 0], sim[0, 0])))
    m_sc = float(np.hypot(sim[0, 0], sim[1, 0]))
    ang_err = np.abs(((dthetas[best_in_idx] - m_ang + 180.0) % 360.0) - 180.0)
    sc_rat = scales[best_in_idx] / max(m_sc, 1e-4)
    geo_ok = int(((ang_err <= 35.0) & (sc_rat >= 0.45) & (sc_rat <= 2.2)).sum())

    accepted = False
    if n_in >= 6 and (u_cnt >= 2 or (u_cnt >= 1 and s_cnt >= 4) or s_cnt >= 6) and hull > 0.01 * tmpl_area:
        accepted = True
    elif n_in >= 5 and geo_ok >= 5 and (u_cnt >= 2 or (u_cnt >= 1 and s_cnt >= 3) or s_cnt >= 5) and hull > 0.006 * tmpl_area:
        accepted = True

    if not accepted:
        return None, best_in_idx

    score = 1.0 + 1.5 * u_cnt + 0.6 * t1_cnt + 0.35 * s_cnt + 0.15 * n_in
    H_canon = best_H @ S_scale
    in_canon = np.empty((n_in, 2), dtype=np.float32)
    in_canon[:, 0] = src[best_in_idx, 0] * (CANON_W / max(sw, 1))
    in_canon[:, 1] = src[best_in_idx, 1] * (CANON_H / max(sh, 1))
    cand = (score, idx, best_quad, H_canon, in_canon, u_cnt + 0.5 * t1_cnt, is_proj)
    return cand, best_in_idx


def local_candidates(gray, points, q_sizes, q_angles, desc, keys, refs, matcher):
    votes = [[] for _ in keys]
    for nbrs in matcher.knnMatch(desc, k=7):
        if len(nbrs) < 7:
            continue
        d0 = nbrs[0].distance
        d1 = nbrs[1].distance
        d_bg = nbrs[6].distance
        if d_bg <= 1e-6 or (d0 >= 0.85 * d_bg and d0 >= 0.92 * d1):
            continue
        bg_cut = 0.85 * d_bg
        sh_cut = 0.74 * d_bg
        seen_mask = 0
        for rank in range(6):
            m = nbrs[rank]
            md = m.distance
            if rank > 0 and md >= bg_cut:
                break
            img = m.imgIdx
            bit = 1 << img
            if seen_mask & bit:
                continue
            seen_mask |= bit
            same_d2 = d_bg
            for r2 in range(rank + 1, 7):
                m2 = nbrs[r2]
                if m2.imgIdx == img:
                    same_d2 = m2.distance
                    break
            if md >= 0.90 * same_d2:
                continue
            unique_strong = (rank == 0 and d0 < 0.80 * d1)
            shared_strong = (md < sh_cut)
            if (rank == 0 and d0 < 0.92 * d1) or md < bg_cut:
                votes[img].append((m.trainIdx, m.queryIdx, int(unique_strong), int(shared_strong), int(rank == 0)))

    candidates = []
    h, w = gray.shape
    for idx, ((ref, r_sizes, r_angles, corners, (sw, sh)), pairs) in enumerate(zip(refs, votes)):
        if len(pairs) < 5:
            continue
        arr = np.array(pairs, dtype=np.int32)
        u_strong = arr[:, 2]
        s_strong = arr[:, 3]
        if int(u_strong.sum()) == 0 and int(s_strong.sum()) < 5:
            continue
        t_idx = arr[:, 0]
        q_idx = arr[:, 1]
        src = ref[t_idx]
        dst = points[q_idx]
        scales = q_sizes[q_idx] / np.maximum(r_sizes[t_idx], 1e-3)
        dthetas = (q_angles[q_idx] - r_angles[t_idx]) % 360.0
        is_top1 = arr[:, 4]
        tmpl_area = cv2.contourArea(corners)
        S_scale = np.array([[sw / CANON_W, 0.0, 0.0], [0.0, sh / CANON_H, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        active = np.ones(len(src), dtype=bool)
        if len(src) >= 10:
            rad = np.deg2rad(dthetas)
            ca, sa = np.cos(rad), np.sin(rad)
            dx = src[:, 0] - 0.5 * sw
            dy = src[:, 1] - 0.5 * sh
            pcx = dst[:, 0] - scales * (ca * dx - sa * dy)
            pcy = dst[:, 1] - scales * (sa * dx + ca * dy)
            ls = np.log2(np.maximum(scales, 1e-3))

            valid_idx = np.flatnonzero((scales >= 0.12) & (scales <= 3.5))
            if len(valid_idx) >= 5:
                af = dthetas[valid_idx] * (1.0 / 36.0)
                a0 = np.floor(af).astype(np.int32)
                a1 = (a0 + np.where((af - a0) >= 0.5, 1, -1)) % 10
                a0 = a0 % 10
                l0 = np.rint(ls[valid_idx] * (1.0 / 0.85)).astype(np.int32)
                pw = np.maximum(36.0, 0.35 * scales[valid_idx] * sw)
                xf = pcx[valid_idx] / pw
                x0 = np.floor(xf).astype(np.int32)
                x1 = x0 + np.where((xf - x0) >= 0.5, 1, -1)
                yf = pcy[valid_idx] / pw
                y0 = np.floor(yf).astype(np.int32)
                y1 = y0 + np.where((yf - y0) >= 0.5, 1, -1)

                bins = {}
                bins_get = bins.get
                v_l = valid_idx.tolist()
                a0_l, a1_l = a0.tolist(), a1.tolist()
                l0_l = l0.tolist()
                x0_l, x1_l = x0.tolist(), x1.tolist()
                y0_l, y1_l = y0.tolist(), y1.tolist()
                for k_i in range(len(v_l)):
                    vi = v_l[k_i]
                    lk = l0_l[k_i]
                    aa0, aa1 = a0_l[k_i], a1_l[k_i]
                    xx0, xx1 = x0_l[k_i], x1_l[k_i]
                    yy0, yy1 = y0_l[k_i], y1_l[k_i]
                    for aa in (aa0, aa1):
                        for xx in (xx0, xx1):
                            for yy in (yy0, yy1):
                                key_b = (aa, lk, xx, yy)
                                lst = bins_get(key_b)
                                if lst is None:
                                    bins[key_b] = [vi]
                                else:
                                    lst.append(vi)

                ranked_bins = sorted((b for b in bins.values() if len(b) >= 5), key=len, reverse=True)[:18]
                tried = []
                for b in ranked_bins:
                    if int(active.sum()) < 5:
                        break
                    b_act = [i for i in b if active[i]]
                    if len(b_act) < 5:
                        continue
                    b_arr = np.array(b_act, dtype=np.int32)
                    med_ls = float(np.median(ls[b_arr]))
                    med_sc = float(2.0 ** med_ls)
                    med_ang = float(np.rad2deg(np.arctan2(np.mean(sa[b_arr]), np.mean(ca[b_arr]))))
                    med_cx = float(np.median(pcx[b_arr]))
                    med_cy = float(np.median(pcy[b_arr]))
                    if any(abs(med_cx - tx) < 28.0 and abs(med_cy - ty) < 28.0
                           and abs(((med_ang - ta + 180.0) % 360.0) - 180.0) < 25.0
                           for tx, ty, ta in tried):
                        continue
                    tried.append((med_cx, med_cy, med_ang))
                    ang_d = np.abs(((dthetas - med_ang + 180.0) % 360.0) - 180.0)
                    pos_d = np.hypot(pcx - med_cx, pcy - med_cy)
                    sub_mask = active & (ang_d <= 45.0) & (np.abs(ls - med_ls) <= 0.85) & (pos_d <= max(50.0, 0.55 * med_sc * sw))
                    cand, used_idx = fit_and_refine(
                        src, dst, scales, dthetas, u_strong, s_strong, is_top1,
                        sub_mask, active, corners, sw, sh, tmpl_area, w, h, idx, S_scale, sim_iters=220,
                    )
                    if used_idx is not None and len(used_idx) >= 5:
                        if cand is not None:
                            candidates.append(cand)
                        active[used_idx] = False

        while int(active.sum()) >= 6:
            if int(u_strong[active].sum()) == 0 and int(s_strong[active].sum()) < 5:
                break
            cand, used_idx = fit_and_refine(
                src, dst, scales, dthetas, u_strong, s_strong, is_top1,
                active, active, corners, sw, sh, tmpl_area, w, h, idx, S_scale, sim_iters=450,
            )
            if used_idx is None or len(used_idx) < 6:
                break
            if cand is not None:
                candidates.append(cand)
            active[used_idx] = False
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

    j_list, stacked_ors, stacked_dus, stacked_hps, disc, pair_patches = struct_families[idx]
    struct_scores = {}
    if is_proj and int(full_in.sum()) >= 150:
        full_gray = cv2.cvtColor(full_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        q_or = dense_orient(full_gray)
        in_f = full_in.astype(np.float32)
        dots = (stacked_ors * q_or[None]).sum(axis=3)
        corrs = np.stack([cv2.GaussianBlur(dots[k], (0, 0), 2.5) * in_f for k in range(len(j_list))], axis=0)
        V = np.clip(corrs.max(axis=0), 0.0, 1.0)
        W_map = V * (1.0 + 1.5 * disc)
        w_denom = float(W_map.sum())
        if w_denom >= 25.0:
            vals = (corrs * W_map[None]).sum(axis=(1, 2)) / w_denom
            for k, j in enumerate(j_list):
                struct_scores[j] = float(vals[k])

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
            u_paper_3 = log_chroma(paper)
            paper_rb_gm = to_rb_gm(u_paper_3).astype(np.float32)
            ink = np.median(w_rgb[im].astype(np.float32), axis=0)
            cq = to_rb_gm(log_chroma(ink) - u_paper_3).astype(np.float32)

            wb_rb = abs(float(paper_rb_gm[0]))
            w_rb = float(np.exp(-((wb_rb / 0.16) ** 2)))
            clip_frac = float((w_rgb.max(axis=2)[vis_mask] >= 245).mean())
            if clip_frac > 0.25 and wb_rb > 0.08:
                w_rb *= 0.5
            w_vec = np.array([w_rb, 1.25], dtype=np.float32)
            wq = w_vec * cq

            # Aligned spatial (RB, GM) ink-chromaticity on query-inked visible pixels (robust to print-year additions).
            sp_dists = None
            if is_proj:
                p85 = float(np.percentile(vis_g, 85))
                p35 = float(np.percentile(vis_g, 35))
                ink_q = np.clip((p85 - w_gray) / max(p85 - p35, 15.0), 0.0, 1.0)
                ink_q *= vis_mask.astype(np.float32) * (w_rgb.max(axis=2) < 245).astype(np.float32)
                w_sum_sp = float(ink_q.sum())
                if w_sum_sp >= 30.0:
                    u_q = cv2.GaussianBlur(to_rb_gm(log_chroma(w_rgb.astype(np.float32))), (0, 0), 1.5)
                    wq_map = (u_q - paper_rb_gm[None, None, :]) * w_vec[None, None, :]
                    wt_maps = stacked_dus * w_vec[None, None, None, :]
                    num = ((wq_map[None] * wt_maps).sum(axis=3) * ink_q[None]).sum(axis=(1, 2))
                    den = ((wt_maps * wt_maps).sum(axis=3) * ink_q[None]).sum(axis=(1, 2)) + 1e-4
                    alphas = np.clip(num / den, 0.65, 1.35)[:, None, None, None]
                    diff_sq = (((wq_map[None] - alphas * wt_maps) ** 2).sum(axis=3) * ink_q[None]).sum(axis=(1, 2)) / w_sum_sp
                    sp_dists = {j: float(np.sqrt(max(float(diff_sq[k]), 0.0))) for k, j in enumerate(j_list)}

            color_dists = {}
            for j in nbrs:
                wt = w_vec * color_profs[j]
                denom_c = float(np.dot(wt, wt)) + 1e-4
                alpha = float(np.clip(np.dot(wq, wt) / denom_c, 0.65, 1.35))
                gd = float(np.linalg.norm(wq - alpha * wt))
                if sp_dists is not None and j in sp_dists:
                    color_dists[j] = 0.70 * sp_dists[j] + 0.30 * gd
                else:
                    color_dists[j] = gd

    sift_ev = {}
    sift_quad = {}
    for _, m_idx, m_quad, _, _, m_ev, _ in members:
        if m_ev > sift_ev.get(m_idx, -1.0):
            sift_ev[m_idx] = m_ev
            sift_quad[m_idx] = m_quad

    totals = {}
    for j in nbrs:
        ev = sift_ev.get(j, 0.0)
        total = 0.65 * float(np.log1p(ev))
        if color_dists is not None:
            total -= 5.5 * color_dists[j]
        if struct_scores:
            total += 3.0 * struct_scores.get(j, 0.0)
        totals[j] = total

    ranked = sorted(nbrs, key=lambda j: -totals[j])
    best_j = ranked[0]
    if is_proj and len(ranked) >= 2 and (totals[ranked[0]] - totals[ranked[1]]) < 2.2:
        j_to_k = {j: k for k, j in enumerate(j_list)}
        T_hp = np.array([[CANON_W / HP_W, 0.0, 0.0], [0.0, CANON_H / HP_H, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_hp = H_canon @ T_hp
        hp_rgb = cv2.warpPerspective(
            rgb, H_hp, (HP_W, HP_H),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )
        hp_all_in = bool(full_in.all())
        if not hp_all_in:
            hp_in = cv2.warpPerspective(
                ones, H_hp, (HP_W, HP_H),
                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            ) > 127
        else:
            hp_in = None
        hp_q = highpass(cv2.cvtColor(hp_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32))
        PW, PH, RAD = 28, 22, 4
        for chal in ranked[1:3]:
            if (totals[best_j] - totals[chal]) >= 2.2:
                continue
            if best_j not in j_to_k or chal not in j_to_k:
                continue
            ka = j_to_k[best_j]
            kb = j_to_k[chal]
            plist = pair_patches.get((ka, kb))
            if not plist:
                continue
            hp_a = stacked_hps[ka]
            hp_b = stacked_hps[kb]
            sa_sum = 0.0
            sb_sum = 0.0
            w_sum = 0.0
            n_p = 0
            for yy, xx, inv_cross in plist:
                if not hp_all_in and float(hp_in[yy - RAD:yy + PH + RAD, xx - RAD:xx + PW + RAD].mean()) < 0.90:
                    continue
                win_q = hp_q[yy - RAD:yy + PH + RAD, xx - RAD:xx + PW + RAD]
                if float(win_q.std()) < 6.0:
                    continue
                na = float(cv2.matchTemplate(win_q, hp_a[yy:yy + PH, xx:xx + PW], cv2.TM_CCOEFF_NORMED).max())
                nb = float(cv2.matchTemplate(win_q, hp_b[yy:yy + PH, xx:xx + PW], cv2.TM_CCOEFF_NORMED).max())
                conf = max(na, nb)
                if conf < 0.38:
                    continue
                w_p = (min(conf, 0.85) - 0.30) * inv_cross
                sa_sum += w_p * na
                sb_sum += w_p * nb
                w_sum += w_p
                n_p += 1
            if n_p >= 3 and w_sum >= 0.60:
                alpha_p = w_sum / (w_sum + 1.0)
                base_diff = totals[chal] - totals[best_j]
                if struct_scores:
                    base_diff -= 1.5 * alpha_p * (struct_scores.get(chal, 0.0) - struct_scores.get(best_j, 0.0))
                margin = base_diff + (4.6 * alpha_p) * ((sb_sum - sa_sum) / w_sum)
                if margin > 0.0:
                    best_j = chal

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
    # Full 640x480 resolution with finer 12x9 spatial cells, contrastThreshold=0.016, and 1600 keypoints.
    points, sizes, angles, features = local_features(detail, 1600, balanced=True, contrast=0.016, grid_cols=12)
    candidates = []
    if features is not None:
        for refs, matcher in indices:
            candidates.extend(local_candidates(gray, points, sizes, angles, features, keys, refs, matcher))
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
