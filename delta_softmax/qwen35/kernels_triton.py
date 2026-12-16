from __future__ import annotations

import importlib.util
import math
import torch

HAS_TRITON = importlib.util.find_spec("triton") is not None
if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _spherical_cap_damage_fwd_kernel(
        U_ptr,
        W_ptr,
        Beta_ptr,
        Gamma_ptr,
        Kappa_ptr,
        Out_ptr,
        stride_ub,
        stride_uh,
        stride_ut,
        stride_ud,
        stride_wb,
        stride_wh,
        stride_wp,
        stride_wd,
        stride_bb,
        stride_bh,
        stride_bt,
        stride_gb,
        stride_gh,
        stride_gp,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_op,
        T_len,
        P_len,
        D_ERASE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_p = tl.program_id(2)
        b_idx = 0
        h_idx = pid_bh

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        offs_d = tl.arange(0, D_ERASE)

        mask_t = offs_t < T_len
        mask_p = offs_p < P_len

        u_ptrs = U_ptr + b_idx * stride_ub + h_idx * stride_uh + offs_t[:, None] * stride_ut + offs_d[None, :] * stride_ud
        w_ptrs = W_ptr + b_idx * stride_wb + h_idx * stride_wh + offs_p[:, None] * stride_wp + offs_d[None, :] * stride_wd

        u_tile = tl.load(u_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
        w_tile = tl.load(w_ptrs, mask=mask_p[:, None], other=0.0).to(tl.float32)

        sim = tl.dot(u_tile, tl.trans(w_tile))
        kap = tl.load(Kappa_ptr + h_idx).to(tl.float32)
        denom = tl.maximum(1.0 - kap, 1e-4)
        hinge = tl.maximum(sim - kap, 0.0) / denom
        cap_sq = hinge * hinge

        beta_v = tl.load(Beta_ptr + b_idx * stride_bb + h_idx * stride_bh + offs_t * stride_bt, mask=mask_t, other=0.0).to(tl.float32)
        gamma_v = tl.load(Gamma_ptr + b_idx * stride_gb + h_idx * stride_gh + offs_p * stride_gp, mask=mask_p, other=0.0).to(tl.float32)

        dmg = cap_sq * beta_v[:, None] * gamma_v[None, :]
        out_ptrs = Out_ptr + b_idx * stride_ob + h_idx * stride_oh + offs_t[:, None] * stride_ot + offs_p[None, :] * stride_op
        tl.store(out_ptrs, dmg, mask=mask_t[:, None] & mask_p[None, :])

    @triton.jit
    def _chunk_page_mass_fwd_kernel(
        sim_ptr,
        beta_ptr,
        g_ptr,
        margin_ptr,
        init_lm_ptr,
        pages_ptr,
        end_ptr,
        stride_sb,
        stride_sh,
        stride_sp,
        stride_st,
        stride_bb,
        stride_bh,
        stride_bt,
        stride_gb,
        stride_gh,
        stride_gp,
        stride_ib,
        stride_ih,
        stride_ip,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        stride_eb,
        stride_eh,
        stride_ep,
        clen,
        n_alive,
        H_KV: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        pid_bh = tl.program_id(1)
        off_b = (pid_bh // H_KV).to(tl.int64)
        off_h = (pid_bh % H_KV).to(tl.int64)
        p_i64 = pid_p.to(tl.int64)

        m = tl.load(margin_ptr + off_h).to(tl.float32)
        inv_d = 1.0 / tl.maximum(1.0 - m, 1e-4)
        gp = tl.load(g_ptr + off_b * stride_gb + off_h * stride_gh + p_i64 * stride_gp).to(tl.float32)

        is_hist = pid_p < n_alive
        init_val = tl.load(
            init_lm_ptr + off_b * stride_ib + off_h * stride_ih + p_i64 * stride_ip,
            mask=is_hist,
            other=0.0,
        ).to(tl.float32)
        close_t = tl.where(is_hist, -1, (pid_p - n_alive + 1) * BLK - 1)

        sim_base = sim_ptr + off_b * stride_sb + off_h * stride_sh + p_i64 * stride_sp
        beta_base = beta_ptr + off_b * stride_bb + off_h * stride_bh
        pages_base = pages_ptr + off_b * stride_pb + off_h * stride_ph + p_i64 * stride_pp

        running = 0.0
        first_t0 = tl.where(is_hist, 0, ((close_t + 1) // BLOCK_T) * BLOCK_T)
        # Zero-fill closed-in-future tiles for intra-chunk pages so pages_ptr can be allocated with torch.empty
        for z_t0 in range(0, first_t0, BLOCK_T):
            offs_z = z_t0 + tl.arange(0, BLOCK_T)
            tl.store(pages_base + offs_z * stride_pt, 0.0, mask=offs_z < clen)

        for t0 in range(first_t0, clen, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            mask_t = offs_t < clen
            active = mask_t & (offs_t > close_t)
            s = tl.load(sim_base + offs_t * stride_st, mask=active, other=0.0).to(tl.float32)
            bt = tl.load(beta_base + offs_t * stride_bt, mask=active, other=0.0).to(tl.float32)
            r = tl.maximum(s - m, 0.0) * inv_d
            step = tl.where(active, gp * bt * r * r, 0.0)
            csum = tl.cumsum(step, axis=0) + running
            running += tl.sum(step, axis=0)
            out_val = tl.where(offs_t > close_t, init_val - csum, 0.0)
            tl.store(pages_base + offs_t * stride_pt, out_val, mask=mask_t)

        tl.store(end_ptr + off_b * stride_eb + off_h * stride_eh + p_i64 * stride_ep, init_val - running)

    @triton.jit
    def _chunk_page_mass_bwd_kernel(
        sim_ptr,
        beta_ptr,
        g_ptr,
        margin_ptr,
        dpages_ptr,
        dend_ptr,
        dsim_ptr,
        dbeta_ptr,
        dg_ptr,
        dmargin_ptr,
        dinit_ptr,
        stride_sb,
        stride_sh,
        stride_sp,
        stride_st,
        stride_bb,
        stride_bh,
        stride_bt,
        stride_gb,
        stride_gh,
        stride_gp,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        stride_eb,
        stride_eh,
        stride_ep,
        stride_ib,
        stride_ih,
        stride_ip,
        clen,
        n_alive,
        HAS_DPAGES: tl.constexpr,
        HAS_DEND: tl.constexpr,
        CALC_DMARGIN: tl.constexpr,
        CALC_DINIT: tl.constexpr,
        H_KV: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        pid_bh = tl.program_id(1)
        off_b = (pid_bh // H_KV).to(tl.int64)
        off_h = (pid_bh % H_KV).to(tl.int64)
        p_i64 = pid_p.to(tl.int64)

        m = tl.load(margin_ptr + off_h).to(tl.float32)
        inv_d = 1.0 / tl.maximum(1.0 - m, 1e-4)
        gp = tl.load(g_ptr + off_b * stride_gb + off_h * stride_gh + p_i64 * stride_gp).to(tl.float32)

        is_hist = pid_p < n_alive
        close_t = tl.where(is_hist, -1, (pid_p - n_alive + 1) * BLK - 1)

        sim_base = sim_ptr + off_b * stride_sb + off_h * stride_sh + p_i64 * stride_sp
        dsim_base = dsim_ptr + off_b * stride_sb + off_h * stride_sh + p_i64 * stride_sp
        beta_base = beta_ptr + off_b * stride_bb + off_h * stride_bh
        dbeta_base = dbeta_ptr + off_b * stride_bb + off_h * stride_bh
        dpages_base = dpages_ptr + off_b * stride_pb + off_h * stride_ph + p_i64 * stride_pp

        suffix = (
            tl.load(dend_ptr + off_b * stride_eb + off_h * stride_eh + p_i64 * stride_ep).to(tl.float32)
            if HAS_DEND
            else 0.0
        )
        dgp_acc = 0.0
        dm_acc = 0.0

        num_tiles = tl.cdiv(clen, BLOCK_T)
        min_tile = tl.where(is_hist, 0, tl.minimum((close_t + 1) // BLOCK_T, num_tiles))
        for z_tile in range(0, min_tile):
            offs_z = z_tile * BLOCK_T + tl.arange(0, BLOCK_T)
            tl.store(dsim_base + offs_z * stride_st, 0.0, mask=offs_z < clen)

        for rev_i in range(0, num_tiles - min_tile):
            t0 = (num_tiles - 1 - rev_i) * BLOCK_T
            offs_t = t0 + (BLOCK_T - 1) - tl.arange(0, BLOCK_T)
            mask_t = offs_t < clen
            active = mask_t & (offs_t > close_t)
            if HAS_DPAGES:
                dp = tl.load(dpages_base + offs_t * stride_pt, mask=active, other=0.0).to(tl.float32)
                inc_suffix = tl.cumsum(dp, axis=0) + suffix
                suffix += tl.sum(dp, axis=0)
            else:
                inc_suffix = tl.full((BLOCK_T,), suffix, dtype=tl.float32)
            d_step = tl.where(active, -inc_suffix, 0.0)

            s = tl.load(sim_base + offs_t * stride_st, mask=active, other=0.0).to(tl.float32)
            bt = tl.load(beta_base + offs_t * stride_bt, mask=active, other=0.0).to(tl.float32)
            pos = active & (s > m)
            r = tl.where(pos, (s - m) * inv_d, 0.0)
            hinge = r * r
            dgp_acc += tl.sum(d_step * bt * hinge, axis=0)
            tl.atomic_add(dbeta_base + offs_t * stride_bt, d_step * gp * hinge, mask=pos)
            d_hinge = d_step * gp * bt
            ds_val = tl.where(pos, d_hinge * 2.0 * r * inv_d, 0.0)
            tl.store(dsim_base + offs_t * stride_st, ds_val, mask=mask_t)
            if CALC_DMARGIN:
                dm_factor = tl.where(m < 0.9999, r - 1.0, -1.0)
                dm_contrib = tl.where(pos, d_hinge * 2.0 * r * dm_factor * inv_d, 0.0)
                dm_acc += tl.sum(dm_contrib, axis=0)

        tl.store(dg_ptr + off_b * stride_gb + off_h * stride_gh + p_i64 * stride_gp, dgp_acc)
        if CALC_DMARGIN:
            tl.atomic_add(dmargin_ptr + off_h, dm_acc)
        if CALC_DINIT and is_hist:
            tl.store(dinit_ptr + off_b * stride_ib + off_h * stride_ih + p_i64 * stride_ip, suffix)

    @triton.jit
    def _load_chunk_unmasked_bias(
        pages_base,
        n_start,
        offs_m,
        stride_pp,
        stride_pt,
        scale_factor,
        BLK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAGES_PER_TILE: tl.constexpr,
    ):
        offs_p = (n_start // BLK) + tl.arange(0, PAGES_PER_TILE)
        tile_pm = tl.load(
            pages_base + offs_p[:, None].to(tl.int64) * stride_pp + offs_m[None, :].to(tl.int64) * stride_pt
        ).to(tl.float32)
        tile_pm = tl.maximum(tile_pm, -1e4)
        scaled = tl.trans(tile_pm * scale_factor)
        if BLK == 1:
            return scaled
        if PAGES_PER_TILE == 1:
            return tl.broadcast_to(scaled, (BLOCK_M, BLOCK_N))
        return tl.reshape(tl.broadcast_to(scaled[:, :, None], (BLOCK_M, PAGES_PER_TILE, BLK)), (BLOCK_M, BLOCK_N))

    @triton.jit
    def _load_chunk_masked_bias(
        pages_base,
        n_start,
        offs_m,
        mask_m,
        p_tot,
        stride_pp,
        stride_pt,
        BLK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAGES_PER_TILE: tl.constexpr,
    ):
        offs_p = (n_start // BLK) + tl.arange(0, PAGES_PER_TILE)
        mask_pm = (offs_p[:, None] < p_tot) & mask_m[None, :]
        tile_pm = tl.load(
            pages_base + offs_p[:, None].to(tl.int64) * stride_pp + offs_m[None, :].to(tl.int64) * stride_pt,
            mask=mask_pm,
            other=0.0,
        ).to(tl.float32)
        trans_pm = tl.trans(tile_pm)
        if BLK == 1:
            return trans_pm
        if PAGES_PER_TILE == 1:
            return tl.broadcast_to(trans_pm, (BLOCK_M, BLOCK_N))
        return tl.reshape(tl.broadcast_to(trans_pm[:, :, None], (BLOCK_M, PAGES_PER_TILE, BLK)), (BLOCK_M, BLOCK_N))

    @triton.jit
    def _chunk_page_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        pages_ptr,
        out_ptr,
        lse_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        stride_lb,
        stride_lh,
        stride_lt,
        clen,
        n_tot,
        n_hist,
        p_tot,
        n_alive,
        scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAGES_PER_TILE: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        RCP_LN2: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        pid_m = tl.program_id(0)
        pid_bhq = tl.program_id(1)
        q_start = pid_m * BLOCK_M
        off_b = (pid_bhq // H_Q).to(tl.int64)
        off_hq = (pid_bhq % H_Q).to(tl.int64)
        off_hkv = off_hq // GQA_GROUP

        offs_m = q_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < clen
        offs_d = tl.arange(0, HEAD_DIM)
        q_page = n_alive + (offs_m // BLK)

        q_base = q_ptr + off_b * stride_qb + off_hq * stride_qh
        k_base = k_ptr + off_b * stride_kb + off_hkv * stride_kh
        v_base = v_ptr + off_b * stride_vb + off_hkv * stride_vh
        pages_base = pages_ptr + off_b * stride_pb + off_hkv * stride_ph

        q_tile = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * stride_qt + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        n_limit = tl.minimum(n_hist + q_start + BLOCK_M, n_tot)
        scale_log2 = scale * RCP_LN2
        full_n_end = 0
        if not USE_IEEE:
            full_n_end = tl.where(
                q_start + BLOCK_M <= clen,
                ((n_hist + (q_start // BLK) * BLK) // BLOCK_N) * BLOCK_N,
                0,
            )

        for n_start in range(0, full_n_end, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            k_tile = tl.load(k_base + offs_n[:, None].to(tl.int64) * stride_kt + offs_d[None, :] * stride_kd)
            v_tile = tl.load(v_base + offs_n[:, None].to(tl.int64) * stride_vt + offs_d[None, :] * stride_vd)
            qk_log2 = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
            scores_log2 = qk_log2 + _load_chunk_unmasked_bias(
                pages_base,
                n_start,
                offs_m,
                stride_pp,
                stride_pt,
                RCP_LN2,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            m_ij = tl.maximum(m_i, tl.max(scores_log2, axis=1))
            m_prev_safe = tl.where(m_i == float("-inf"), m_ij, m_i)
            alpha = tl.math.exp2(m_prev_safe - m_ij)
            p = tl.math.exp2(scores_log2 - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
            m_i = m_ij

        if not USE_IEEE:
            m_i = tl.where(m_i == float("-inf"), float("-inf"), m_i * LN2)

        for n_start in range(full_n_end, n_limit, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_tot
            p_for_n = offs_n // BLK
            k_tile = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_kt + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v_tile = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_vt + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            if USE_IEEE:
                qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * scale
            else:
                qk = tl.dot(q_tile, tl.trans(k_tile)) * scale

            causal_mn = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= (n_hist + offs_m[:, None]))
            prev_mn = causal_mn & (p_for_n[None, :] < q_page[:, None]) & (p_for_n[None, :] < p_tot)
            raw_bias = _load_chunk_masked_bias(
                pages_base,
                n_start,
                offs_m,
                mask_m,
                p_tot,
                stride_pp,
                stride_pt,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            dead_mn = prev_mn & (raw_bias <= -1e30)
            valid_mn = causal_mn & (~dead_mn)
            safe_bias = tl.where(prev_mn & (~dead_mn), raw_bias, 0.0)
            scores = tl.where(valid_mn, qk + safe_bias, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
            m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            m_prev_safe = tl.where(m_i == float("-inf"), m_safe, m_i)
            alpha = tl.exp(m_prev_safe - m_safe)
            p = tl.where(valid_mn, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if USE_IEEE:
                acc = acc * alpha[:, None] + tl.dot(p, v_tile, input_precision="ieee")
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
            m_i = m_ij

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))
        out_base = out_ptr + off_b * stride_ob + off_hq * stride_oh
        lse_base = lse_ptr + off_b * stride_lb + off_hq * stride_lh
        tl.store(
            out_base + offs_m[:, None].to(tl.int64) * stride_ot + offs_d[None, :] * stride_od,
            out.to(q_tile.dtype),
            mask=mask_m[:, None],
        )
        tl.store(lse_base + offs_m.to(tl.int64) * stride_lt, lse, mask=mask_m)

    @triton.jit
    def _bwd_preprocess_kernel(
        out_ptr,
        do_ptr,
        delta_ptr,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_db,
        stride_dh,
        stride_dt,
        clen,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < clen
        offs_d = tl.arange(0, HEAD_DIM)
        off_b = pid_bh // H_Q
        off_h = pid_bh % H_Q
        o_ptrs = out_ptr + off_b * stride_ob + off_h * stride_oh + offs_m[:, None].to(tl.int64) * stride_ot + offs_d[None, :] * stride_od
        do_ptrs = do_ptr + off_b * stride_dob + off_h * stride_doh + offs_m[:, None].to(tl.int64) * stride_dot + offs_d[None, :] * stride_dod
        o = tl.load(o_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(delta_ptr + off_b * stride_db + off_h * stride_dh + offs_m.to(tl.int64) * stride_dt, delta, mask=mask_m)

    @triton.jit
    def _chunk_page_kv_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        pages_ptr,
        dk_ptr,
        dv_ptr,
        dpages_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_dkb,
        stride_dkh,
        stride_dkt,
        stride_dkd,
        stride_dvb,
        stride_dvh,
        stride_dvt,
        stride_dvd,
        stride_lb,
        stride_lh,
        stride_lt,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        clen,
        n_tot,
        n_hist,
        p_tot,
        n_alive,
        scale,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAGES_PER_TILE: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        RCP_LN2: tl.constexpr = 1.4426950408889634
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        n_start = pid_n * BLOCK_N
        p_start = pid_n * PAGES_PER_TILE
        off_b = (pid_bh // H_KV).to(tl.int64)
        off_hkv = (pid_bh % H_KV).to(tl.int64)

        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_tot
        p_for_n = offs_n // BLK
        offs_p = p_start + tl.arange(0, PAGES_PER_TILE)
        offs_d = tl.arange(0, HEAD_DIM)

        k_base = k_ptr + off_b * stride_kb + off_hkv * stride_kh
        v_base = v_ptr + off_b * stride_vb + off_hkv * stride_vh
        k_tile = tl.load(
            k_base + offs_n[:, None].to(tl.int64) * stride_kt + offs_d[None, :] * stride_kd,
            mask=mask_n[:, None],
            other=0.0,
        )
        v_tile = tl.load(
            v_base + offs_n[:, None].to(tl.int64) * stride_vt + offs_d[None, :] * stride_vd,
            mask=mask_n[:, None],
            other=0.0,
        )
        kt = tl.trans(k_tile)
        vt = tl.trans(v_tile)
        pages_base = pages_ptr + off_b * stride_pb + off_hkv * stride_ph
        dpages_base = dpages_ptr + off_b * stride_pb + off_hkv * stride_ph

        dk_acc = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

        q_first = (tl.maximum(0, n_start - n_hist) // BLOCK_M) * BLOCK_M
        scale_log2 = scale * RCP_LN2

        mid_start = clen
        mid_end = clen
        if not USE_IEEE:
            req_m = tl.maximum(0, n_start + BLOCK_N - n_hist)
            cand_start = ((req_m + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
            cand_end = (clen // BLOCK_M) * BLOCK_M
            has_mid = (n_start + BLOCK_N <= n_tot) & (cand_start < cand_end)
            mid_start = tl.where(has_mid, cand_start, clen)
            mid_end = tl.where(has_mid, cand_end, clen)

        head_limit = tl.minimum(mid_start, clen)
        for q_start in range(q_first, head_limit, BLOCK_M):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < clen
            q_page = n_alive + (offs_m // BLK)
            causal_mn = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= (n_hist + offs_m[:, None]))
            prev_mn = causal_mn & (p_for_n[None, :] < q_page[:, None]) & (p_for_n[None, :] < p_tot)
            raw_bias = _load_chunk_masked_bias(
                pages_base,
                n_start,
                offs_m,
                mask_m,
                p_tot,
                stride_pp,
                stride_pt,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            dead_mn = prev_mn & (raw_bias <= -1e30)
            valid_mn = causal_mn & (~dead_mn)
            safe_bias = tl.where(prev_mn & (~dead_mn), raw_bias, 0.0)
            dp_acc = tl.zeros((BLOCK_M, PAGES_PER_TILE), dtype=tl.float32)
            for g in tl.range(0, GQA_GROUP, num_stages=1):
                off_hq = off_hkv * GQA_GROUP + g
                q_tile = tl.load(
                    q_ptr + off_b * stride_qb + off_hq * stride_qh + offs_m[:, None].to(tl.int64) * stride_qt + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                do_tile = tl.load(
                    do_ptr + off_b * stride_dob + off_hq * stride_doh + offs_m[:, None].to(tl.int64) * stride_dot + offs_d[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                lse_raw = tl.load(lse_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
                lse_vec = tl.where(lse_raw == float("-inf"), 0.0, lse_raw)
                delta_vec = tl.load(delta_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
                if USE_IEEE:
                    qk = tl.dot(q_tile, kt, input_precision="ieee") * scale
                    dov = tl.dot(do_tile, vt, input_precision="ieee")
                    probs = tl.where(valid_mn, tl.exp(qk + safe_bias - lse_vec[:, None]), 0.0)
                    ds = probs * (dov - delta_vec[:, None])
                    dv_acc += tl.dot(tl.trans(probs), do_tile, input_precision="ieee")
                    dk_acc += tl.dot(tl.trans(ds), q_tile, input_precision="ieee")
                else:
                    qk = tl.dot(q_tile, kt) * scale
                    dov = tl.dot(do_tile, vt)
                    probs = tl.where(valid_mn, tl.exp(qk + safe_bias - lse_vec[:, None]), 0.0)
                    ds = probs * (dov - delta_vec[:, None])
                    dv_acc += tl.dot(tl.trans(probs.to(do_tile.dtype)), do_tile)
                    dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile)
                ds_prev = tl.where(prev_mn & (~dead_mn), ds, 0.0)
                if BLK == 1:
                    dp_acc += ds_prev
                elif PAGES_PER_TILE == 1:
                    dp_acc += tl.sum(ds_prev, axis=1)[:, None]
                else:
                    dp_acc += tl.sum(tl.reshape(ds_prev, (BLOCK_M, PAGES_PER_TILE, BLK)), axis=2)
            out_mask = (offs_p[:, None] < p_tot) & mask_m[None, :]
            tl.store(
                dpages_base + offs_p[:, None].to(tl.int64) * stride_pp + offs_m[None, :].to(tl.int64) * stride_pt,
                tl.trans(dp_acc),
                mask=out_mask,
            )

        for q_start in range(mid_start, mid_end, BLOCK_M):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            bias_log2 = _load_chunk_unmasked_bias(
                pages_base,
                n_start,
                offs_m,
                stride_pp,
                stride_pt,
                RCP_LN2,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            dp_acc = tl.zeros((BLOCK_M, PAGES_PER_TILE), dtype=tl.float32)
            for g in tl.range(0, GQA_GROUP, num_stages=1):
                off_hq = off_hkv * GQA_GROUP + g
                q_tile = tl.load(
                    q_ptr + off_b * stride_qb + off_hq * stride_qh + offs_m[:, None].to(tl.int64) * stride_qt + offs_d[None, :] * stride_qd
                )
                do_tile = tl.load(
                    do_ptr + off_b * stride_dob + off_hq * stride_doh + offs_m[:, None].to(tl.int64) * stride_dot + offs_d[None, :] * stride_dod
                )
                lse_log2 = tl.load(lse_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt) * RCP_LN2
                delta_vec = tl.load(delta_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt)
                qk_log2 = tl.dot(q_tile, kt) * scale_log2
                dov = tl.dot(do_tile, vt)
                probs = tl.math.exp2(qk_log2 + bias_log2 - lse_log2[:, None])
                ds = probs * (dov - delta_vec[:, None])
                dv_acc += tl.dot(tl.trans(probs.to(do_tile.dtype)), do_tile)
                dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile)
                if BLK == 1:
                    dp_acc += ds
                elif PAGES_PER_TILE == 1:
                    dp_acc += tl.sum(ds, axis=1)[:, None]
                else:
                    dp_acc += tl.sum(tl.reshape(ds, (BLOCK_M, PAGES_PER_TILE, BLK)), axis=2)
            tl.store(
                dpages_base + offs_p[:, None].to(tl.int64) * stride_pp + offs_m[None, :].to(tl.int64) * stride_pt,
                tl.trans(dp_acc),
            )

        tail_start = tl.where(mid_start < mid_end, mid_end, clen)
        for q_start in range(tail_start, clen, BLOCK_M):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < clen
            q_page = n_alive + (offs_m // BLK)
            causal_mn = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= (n_hist + offs_m[:, None]))
            prev_mn = causal_mn & (p_for_n[None, :] < q_page[:, None]) & (p_for_n[None, :] < p_tot)
            raw_bias = _load_chunk_masked_bias(
                pages_base,
                n_start,
                offs_m,
                mask_m,
                p_tot,
                stride_pp,
                stride_pt,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            dead_mn = prev_mn & (raw_bias <= -1e30)
            valid_mn = causal_mn & (~dead_mn)
            safe_bias = tl.where(prev_mn & (~dead_mn), raw_bias, 0.0)
            dp_acc = tl.zeros((BLOCK_M, PAGES_PER_TILE), dtype=tl.float32)
            for g in tl.range(0, GQA_GROUP, num_stages=1):
                off_hq = off_hkv * GQA_GROUP + g
                q_tile = tl.load(
                    q_ptr + off_b * stride_qb + off_hq * stride_qh + offs_m[:, None].to(tl.int64) * stride_qt + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                do_tile = tl.load(
                    do_ptr + off_b * stride_dob + off_hq * stride_doh + offs_m[:, None].to(tl.int64) * stride_dot + offs_d[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                lse_raw = tl.load(lse_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
                lse_vec = tl.where(lse_raw == float("-inf"), 0.0, lse_raw)
                delta_vec = tl.load(delta_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
                qk = tl.dot(q_tile, kt) * scale
                dov = tl.dot(do_tile, vt)
                probs = tl.where(valid_mn, tl.exp(qk + safe_bias - lse_vec[:, None]), 0.0)
                ds = probs * (dov - delta_vec[:, None])
                dv_acc += tl.dot(tl.trans(probs.to(do_tile.dtype)), do_tile)
                dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile)
                ds_prev = tl.where(prev_mn & (~dead_mn), ds, 0.0)
                if BLK == 1:
                    dp_acc += ds_prev
                elif PAGES_PER_TILE == 1:
                    dp_acc += tl.sum(ds_prev, axis=1)[:, None]
                else:
                    dp_acc += tl.sum(tl.reshape(ds_prev, (BLOCK_M, PAGES_PER_TILE, BLK)), axis=2)
            out_mask = (offs_p[:, None] < p_tot) & mask_m[None, :]
            tl.store(
                dpages_base + offs_p[:, None].to(tl.int64) * stride_pp + offs_m[None, :].to(tl.int64) * stride_pt,
                tl.trans(dp_acc),
                mask=out_mask,
            )

        dk_acc = dk_acc * scale
        dk_base = dk_ptr + off_b * stride_dkb + off_hkv * stride_dkh
        dv_base = dv_ptr + off_b * stride_dvb + off_hkv * stride_dvh
        tl.store(
            dk_base + offs_n[:, None].to(tl.int64) * stride_dkt + offs_d[None, :] * stride_dkd,
            dk_acc.to(k_tile.dtype),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_base + offs_n[:, None].to(tl.int64) * stride_dvt + offs_d[None, :] * stride_dvd,
            dv_acc.to(v_tile.dtype),
            mask=mask_n[:, None],
        )

    @triton.jit
    def _chunk_page_q_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        pages_ptr,
        dq_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_dqb,
        stride_dqh,
        stride_dqt,
        stride_dqd,
        stride_lb,
        stride_lh,
        stride_lt,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        clen,
        n_tot,
        n_hist,
        p_tot,
        n_alive,
        scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAGES_PER_TILE: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        RCP_LN2: tl.constexpr = 1.4426950408889634
        pid_m = tl.program_id(0)
        pid_bhq = tl.program_id(1)
        q_start = pid_m * BLOCK_M
        off_b = (pid_bhq // H_Q).to(tl.int64)
        off_hq = (pid_bhq % H_Q).to(tl.int64)
        off_hkv = off_hq // GQA_GROUP

        offs_m = q_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < clen
        offs_d = tl.arange(0, HEAD_DIM)
        q_page = n_alive + (offs_m // BLK)

        q_base = q_ptr + off_b * stride_qb + off_hq * stride_qh
        do_base = do_ptr + off_b * stride_dob + off_hq * stride_doh
        lse_base = lse_ptr + off_b * stride_lb + off_hq * stride_lh
        delta_base = delta_ptr + off_b * stride_lb + off_hq * stride_lh
        q_tile = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * stride_qt + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )
        do_tile = tl.load(
            do_base + offs_m[:, None].to(tl.int64) * stride_dot + offs_d[None, :] * stride_dod,
            mask=mask_m[:, None],
            other=0.0,
        )
        lse_raw = tl.load(lse_base + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
        lse_vec = tl.where(lse_raw == float("-inf"), 0.0, lse_raw)
        delta_vec = tl.load(delta_base + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)

        k_base = k_ptr + off_b * stride_kb + off_hkv * stride_kh
        v_base = v_ptr + off_b * stride_vb + off_hkv * stride_vh
        pages_base = pages_ptr + off_b * stride_pb + off_hkv * stride_ph

        dq_acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        n_limit = tl.minimum(n_hist + q_start + BLOCK_M, n_tot)
        scale_log2 = scale * RCP_LN2
        lse_log2 = lse_vec * RCP_LN2
        full_n_end = 0
        if not USE_IEEE:
            full_n_end = tl.where(
                q_start + BLOCK_M <= clen,
                ((n_hist + (q_start // BLK) * BLK) // BLOCK_N) * BLOCK_N,
                0,
            )

        for n_start in range(0, full_n_end, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            k_tile = tl.load(k_base + offs_n[:, None].to(tl.int64) * stride_kt + offs_d[None, :] * stride_kd)
            v_tile = tl.load(v_base + offs_n[:, None].to(tl.int64) * stride_vt + offs_d[None, :] * stride_vd)
            bias_log2 = _load_chunk_unmasked_bias(
                pages_base,
                n_start,
                offs_m,
                stride_pp,
                stride_pt,
                RCP_LN2,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            qk_log2 = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
            dov = tl.dot(do_tile, tl.trans(v_tile))
            probs = tl.math.exp2(qk_log2 + bias_log2 - lse_log2[:, None])
            ds = probs * (dov - delta_vec[:, None])
            dq_acc += tl.dot(ds.to(k_tile.dtype), k_tile)

        for n_start in range(full_n_end, n_limit, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_tot
            p_for_n = offs_n // BLK
            k_tile = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_kt + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v_tile = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_vt + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            causal_mn = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= (n_hist + offs_m[:, None]))
            prev_mn = causal_mn & (p_for_n[None, :] < q_page[:, None]) & (p_for_n[None, :] < p_tot)
            raw_bias = _load_chunk_masked_bias(
                pages_base,
                n_start,
                offs_m,
                mask_m,
                p_tot,
                stride_pp,
                stride_pt,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            dead_mn = prev_mn & (raw_bias <= -1e30)
            valid_mn = causal_mn & (~dead_mn)
            safe_bias = tl.where(prev_mn & (~dead_mn), raw_bias, 0.0)
            if USE_IEEE:
                qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * scale
                dov = tl.dot(do_tile, tl.trans(v_tile), input_precision="ieee")
                probs = tl.where(valid_mn, tl.exp(qk + safe_bias - lse_vec[:, None]), 0.0)
                ds = probs * (dov - delta_vec[:, None])
                dq_acc += tl.dot(ds, k_tile, input_precision="ieee")
            else:
                qk = tl.dot(q_tile, tl.trans(k_tile)) * scale
                dov = tl.dot(do_tile, tl.trans(v_tile))
                probs = tl.where(valid_mn, tl.exp(qk + safe_bias - lse_vec[:, None]), 0.0)
                ds = probs * (dov - delta_vec[:, None])
                dq_acc += tl.dot(ds.to(k_tile.dtype), k_tile)

        dq_acc = dq_acc * scale
        dq_base = dq_ptr + off_b * stride_dqb + off_hq * stride_dqh
        tl.store(
            dq_base + offs_m[:, None].to(tl.int64) * stride_dqt + offs_d[None, :] * stride_dqd,
            dq_acc.to(q_tile.dtype),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _chunk_page_attn_fwd_split256_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        pages_ptr,
        out_ptr,
        lse_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        stride_lb,
        stride_lh,
        stride_lt,
        clen,
        n_tot,
        n_hist,
        p_tot,
        n_alive,
        scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAGES_PER_TILE: tl.constexpr,
    ):
        RCP_LN2: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        pid_m = tl.program_id(0)
        pid_bhq = tl.program_id(1)
        q_start = pid_m * BLOCK_M
        off_b = (pid_bhq // H_Q).to(tl.int64)
        off_hq = (pid_bhq % H_Q).to(tl.int64)
        off_hkv = off_hq // GQA_GROUP

        q_base = q_ptr + off_b * stride_qb + off_hq * stride_qh
        k_base = k_ptr + off_b * stride_kb + off_hkv * stride_kh
        v_base = v_ptr + off_b * stride_vb + off_hkv * stride_vh
        pages_base = pages_ptr + off_b * stride_pb + off_hkv * stride_ph

        q0_bp = tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 0), (BLOCK_M, 128), (1, 0))
        q1_bp = tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 128), (BLOCK_M, 128), (1, 0))
        kt0_bp = tl.make_block_ptr(k_base, (256, n_tot), (stride_kd, stride_kt), (0, 0), (128, BLOCK_N), (0, 1))
        kt1_bp = tl.make_block_ptr(k_base, (256, n_tot), (stride_kd, stride_kt), (128, 0), (128, BLOCK_N), (0, 1))
        v0_bp = tl.make_block_ptr(v_base, (n_tot, 256), (stride_vt, stride_vd), (0, 0), (BLOCK_N, 128), (1, 0))
        v1_bp = tl.make_block_ptr(v_base, (n_tot, 256), (stride_vt, stride_vd), (0, 128), (BLOCK_N, 128), (1, 0))

        q0 = tl.load(q0_bp, boundary_check=(0,), padding_option="zero")
        q1 = tl.load(q1_bp, boundary_check=(0,), padding_option="zero")
        offs_m = q_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < clen
        q_page = n_alive + (offs_m // BLK)

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

        n_limit = tl.minimum(n_hist + q_start + BLOCK_M, n_tot)
        scale_log2 = scale * RCP_LN2
        full_n_end = tl.where(
            q_start + BLOCK_M <= clen,
            ((n_hist + (q_start // BLK) * BLK) // BLOCK_N) * BLOCK_N,
            0,
        )

        for n_start in range(0, full_n_end, BLOCK_N):
            kt0 = tl.load(kt0_bp)
            qk = tl.dot(q0, kt0)
            kt1 = tl.load(kt1_bp)
            qk = tl.dot(q1, kt1, qk)
            scores_log2 = qk * scale_log2 + _load_chunk_unmasked_bias(
                pages_base,
                n_start,
                offs_m,
                stride_pp,
                stride_pt,
                RCP_LN2,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            m_ij = tl.maximum(m_i, tl.max(scores_log2, axis=1))
            m_prev_safe = tl.where(m_i == float("-inf"), m_ij, m_i)
            alpha = tl.math.exp2(m_prev_safe - m_ij)
            p = tl.math.exp2(scores_log2 - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_lp = p.to(q0.dtype)
            v0 = tl.load(v0_bp)
            acc0 = tl.dot(p_lp, v0, acc0 * alpha[:, None])
            v1 = tl.load(v1_bp)
            acc1 = tl.dot(p_lp, v1, acc1 * alpha[:, None])
            m_i = m_ij
            kt0_bp = tl.advance(kt0_bp, (0, BLOCK_N))
            kt1_bp = tl.advance(kt1_bp, (0, BLOCK_N))
            v0_bp = tl.advance(v0_bp, (BLOCK_N, 0))
            v1_bp = tl.advance(v1_bp, (BLOCK_N, 0))

        m_i = tl.where(m_i == float("-inf"), float("-inf"), m_i * LN2)

        for n_start in range(full_n_end, n_limit, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_tot
            p_for_n = offs_n // BLK
            kt0 = tl.load(kt0_bp, boundary_check=(1,), padding_option="zero")
            qk = tl.dot(q0, kt0)
            kt1 = tl.load(kt1_bp, boundary_check=(1,), padding_option="zero")
            qk = tl.dot(q1, kt1, qk) * scale
            causal_mn = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= (n_hist + offs_m[:, None]))
            prev_mn = causal_mn & (p_for_n[None, :] < q_page[:, None]) & (p_for_n[None, :] < p_tot)
            raw_bias = _load_chunk_masked_bias(
                pages_base,
                n_start,
                offs_m,
                mask_m,
                p_tot,
                stride_pp,
                stride_pt,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            dead_mn = prev_mn & (raw_bias <= -1e30)
            valid_mn = causal_mn & (~dead_mn)
            safe_bias = tl.where(prev_mn & (~dead_mn), raw_bias, 0.0)
            scores = tl.where(valid_mn, qk + safe_bias, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
            m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            m_prev_safe = tl.where(m_i == float("-inf"), m_safe, m_i)
            alpha = tl.exp(m_prev_safe - m_safe)
            p = tl.where(valid_mn, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_lp = p.to(q0.dtype)
            v0 = tl.load(v0_bp, boundary_check=(0,), padding_option="zero")
            acc0 = tl.dot(p_lp, v0, acc0 * alpha[:, None])
            v1 = tl.load(v1_bp, boundary_check=(0,), padding_option="zero")
            acc1 = tl.dot(p_lp, v1, acc1 * alpha[:, None])
            m_i = m_ij
            kt0_bp = tl.advance(kt0_bp, (0, BLOCK_N))
            kt1_bp = tl.advance(kt1_bp, (0, BLOCK_N))
            v0_bp = tl.advance(v0_bp, (BLOCK_N, 0))
            v1_bp = tl.advance(v1_bp, (BLOCK_N, 0))

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))
        out_base = out_ptr + off_b * stride_ob + off_hq * stride_oh
        o0_bp = tl.make_block_ptr(out_base, (clen, 256), (stride_ot, stride_od), (q_start, 0), (BLOCK_M, 128), (1, 0))
        o1_bp = tl.make_block_ptr(out_base, (clen, 256), (stride_ot, stride_od), (q_start, 128), (BLOCK_M, 128), (1, 0))
        tl.store(o0_bp, (acc0 * inv_l[:, None]).to(q0.dtype), boundary_check=(0,))
        tl.store(o1_bp, (acc1 * inv_l[:, None]).to(q0.dtype), boundary_check=(0,))
        tl.store(lse_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, lse, mask=mask_m)

    @triton.jit
    def _chunk_page_kv_bwd_split256_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        pages_ptr,
        dk_ptr,
        dv_ptr,
        dpages_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_dkb,
        stride_dkh,
        stride_dkt,
        stride_dkd,
        stride_dvb,
        stride_dvh,
        stride_dvt,
        stride_dvd,
        stride_lb,
        stride_lh,
        stride_lt,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        clen,
        n_tot,
        n_hist,
        p_tot,
        n_alive,
        scale,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAGES_PER_TILE: tl.constexpr,
    ):
        RCP_LN2: tl.constexpr = 1.4426950408889634
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        n_start = pid_n * BLOCK_N
        p_start = pid_n * PAGES_PER_TILE
        off_b = (pid_bh // H_KV).to(tl.int64)
        off_hkv = (pid_bh % H_KV).to(tl.int64)

        k_base = k_ptr + off_b * stride_kb + off_hkv * stride_kh
        v_base = v_ptr + off_b * stride_vb + off_hkv * stride_vh
        kt0 = tl.load(
            tl.make_block_ptr(k_base, (256, n_tot), (stride_kd, stride_kt), (0, n_start), (128, BLOCK_N), (0, 1)),
            boundary_check=(1,),
            padding_option="zero",
        )
        kt1 = tl.load(
            tl.make_block_ptr(k_base, (256, n_tot), (stride_kd, stride_kt), (128, n_start), (128, BLOCK_N), (0, 1)),
            boundary_check=(1,),
            padding_option="zero",
        )
        vt0 = tl.load(
            tl.make_block_ptr(v_base, (256, n_tot), (stride_vd, stride_vt), (0, n_start), (128, BLOCK_N), (0, 1)),
            boundary_check=(1,),
            padding_option="zero",
        )
        vt1 = tl.load(
            tl.make_block_ptr(v_base, (256, n_tot), (stride_vd, stride_vt), (128, n_start), (128, BLOCK_N), (0, 1)),
            boundary_check=(1,),
            padding_option="zero",
        )

        pages_base = pages_ptr + off_b * stride_pb + off_hkv * stride_ph
        dpages_base = dpages_ptr + off_b * stride_pb + off_hkv * stride_ph
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_tot
        p_for_n = offs_n // BLK
        offs_p = p_start + tl.arange(0, PAGES_PER_TILE)

        dk0 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dk1 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dv0 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)
        dv1 = tl.zeros((BLOCK_N, 128), dtype=tl.float32)

        q_first = (tl.maximum(0, n_start - n_hist) // BLOCK_M) * BLOCK_M
        scale_log2 = scale * RCP_LN2
        req_m = tl.maximum(0, n_start + BLOCK_N - n_hist)
        cand_start = ((req_m + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
        cand_end = (clen // BLOCK_M) * BLOCK_M
        has_mid = (n_start + BLOCK_N <= n_tot) & (cand_start < cand_end)
        mid_start = tl.where(has_mid, cand_start, clen)
        mid_end = tl.where(has_mid, cand_end, clen)

        head_limit = tl.minimum(mid_start, clen)
        for q_start in range(q_first, head_limit, BLOCK_M):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < clen
            q_page = n_alive + (offs_m // BLK)
            causal_mn = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= (n_hist + offs_m[:, None]))
            prev_mn = causal_mn & (p_for_n[None, :] < q_page[:, None]) & (p_for_n[None, :] < p_tot)
            raw_bias = _load_chunk_masked_bias(
                pages_base, n_start, offs_m, mask_m, p_tot, stride_pp, stride_pt, BLK, BLOCK_M, BLOCK_N, PAGES_PER_TILE
            )
            dead_mn = prev_mn & (raw_bias <= -1e30)
            valid_mn = causal_mn & (~dead_mn)
            safe_bias = tl.where(prev_mn & (~dead_mn), raw_bias, 0.0)
            dp_acc = tl.zeros((BLOCK_M, PAGES_PER_TILE), dtype=tl.float32)
            for g in tl.range(0, GQA_GROUP, num_stages=1):
                off_hq = off_hkv * GQA_GROUP + g
                q_base = q_ptr + off_b * stride_qb + off_hq * stride_qh
                do_base = do_ptr + off_b * stride_dob + off_hq * stride_doh
                q0 = tl.load(tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 0), (BLOCK_M, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                q1 = tl.load(tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 128), (BLOCK_M, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                qk = tl.dot(q1, kt1, tl.dot(q0, kt0)) * scale
                do0 = tl.load(tl.make_block_ptr(do_base, (clen, 256), (stride_dot, stride_dod), (q_start, 0), (BLOCK_M, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                do1 = tl.load(tl.make_block_ptr(do_base, (clen, 256), (stride_dot, stride_dod), (q_start, 128), (BLOCK_M, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                dov = tl.dot(do1, vt1, tl.dot(do0, vt0))
                lse_raw = tl.load(lse_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
                lse_vec = tl.where(lse_raw == float("-inf"), 0.0, lse_raw)
                delta_vec = tl.load(delta_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
                probs = tl.where(valid_mn, tl.exp(qk + safe_bias - lse_vec[:, None]), 0.0)
                ds = probs * (dov - delta_vec[:, None])
                p_t = tl.trans(probs.to(do0.dtype))
                ds_t = tl.trans(ds.to(q0.dtype))
                dv0 = tl.dot(p_t, do0, dv0)
                dv1 = tl.dot(p_t, do1, dv1)
                dk0 = tl.dot(ds_t, q0, dk0)
                dk1 = tl.dot(ds_t, q1, dk1)
                ds_prev = tl.where(prev_mn & (~dead_mn), ds, 0.0)
                if BLK == 1:
                    dp_acc += ds_prev
                elif PAGES_PER_TILE == 1:
                    dp_acc += tl.sum(ds_prev, axis=1)[:, None]
                else:
                    dp_acc += tl.sum(tl.reshape(ds_prev, (BLOCK_M, PAGES_PER_TILE, BLK)), axis=2)
            out_mask = (offs_p[:, None] < p_tot) & mask_m[None, :]
            tl.store(dpages_base + offs_p[:, None].to(tl.int64) * stride_pp + offs_m[None, :].to(tl.int64) * stride_pt, tl.trans(dp_acc), mask=out_mask)

        for q_start in range(mid_start, mid_end, BLOCK_M):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            bias_log2 = _load_chunk_unmasked_bias(
                pages_base, n_start, offs_m, stride_pp, stride_pt, RCP_LN2, BLK, BLOCK_M, BLOCK_N, PAGES_PER_TILE
            )
            dp_acc = tl.zeros((BLOCK_M, PAGES_PER_TILE), dtype=tl.float32)
            for g in tl.range(0, GQA_GROUP, num_stages=1):
                off_hq = off_hkv * GQA_GROUP + g
                q_base = q_ptr + off_b * stride_qb + off_hq * stride_qh
                do_base = do_ptr + off_b * stride_dob + off_hq * stride_doh
                q0 = tl.load(tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 0), (BLOCK_M, 128), (1, 0)))
                q1 = tl.load(tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 128), (BLOCK_M, 128), (1, 0)))
                qk_log2 = tl.dot(q1, kt1, tl.dot(q0, kt0)) * scale_log2
                do0 = tl.load(tl.make_block_ptr(do_base, (clen, 256), (stride_dot, stride_dod), (q_start, 0), (BLOCK_M, 128), (1, 0)))
                do1 = tl.load(tl.make_block_ptr(do_base, (clen, 256), (stride_dot, stride_dod), (q_start, 128), (BLOCK_M, 128), (1, 0)))
                dov = tl.dot(do1, vt1, tl.dot(do0, vt0))
                lse_log2 = tl.load(lse_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt) * RCP_LN2
                delta_vec = tl.load(delta_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt)
                probs = tl.math.exp2(qk_log2 + bias_log2 - lse_log2[:, None])
                ds = probs * (dov - delta_vec[:, None])
                p_t = tl.trans(probs.to(do0.dtype))
                ds_t = tl.trans(ds.to(q0.dtype))
                dv0 = tl.dot(p_t, do0, dv0)
                dv1 = tl.dot(p_t, do1, dv1)
                dk0 = tl.dot(ds_t, q0, dk0)
                dk1 = tl.dot(ds_t, q1, dk1)
                if BLK == 1:
                    dp_acc += ds
                elif PAGES_PER_TILE == 1:
                    dp_acc += tl.sum(ds, axis=1)[:, None]
                else:
                    dp_acc += tl.sum(tl.reshape(ds, (BLOCK_M, PAGES_PER_TILE, BLK)), axis=2)
            tl.store(dpages_base + offs_p[:, None].to(tl.int64) * stride_pp + offs_m[None, :].to(tl.int64) * stride_pt, tl.trans(dp_acc))

        tail_start = tl.where(mid_start < mid_end, mid_end, clen)
        for q_start in range(tail_start, clen, BLOCK_M):
            offs_m = q_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < clen
            q_page = n_alive + (offs_m // BLK)
            causal_mn = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= (n_hist + offs_m[:, None]))
            prev_mn = causal_mn & (p_for_n[None, :] < q_page[:, None]) & (p_for_n[None, :] < p_tot)
            raw_bias = _load_chunk_masked_bias(
                pages_base, n_start, offs_m, mask_m, p_tot, stride_pp, stride_pt, BLK, BLOCK_M, BLOCK_N, PAGES_PER_TILE
            )
            dead_mn = prev_mn & (raw_bias <= -1e30)
            valid_mn = causal_mn & (~dead_mn)
            safe_bias = tl.where(prev_mn & (~dead_mn), raw_bias, 0.0)
            dp_acc = tl.zeros((BLOCK_M, PAGES_PER_TILE), dtype=tl.float32)
            for g in tl.range(0, GQA_GROUP, num_stages=1):
                off_hq = off_hkv * GQA_GROUP + g
                q_base = q_ptr + off_b * stride_qb + off_hq * stride_qh
                do_base = do_ptr + off_b * stride_dob + off_hq * stride_doh
                q0 = tl.load(tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 0), (BLOCK_M, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                q1 = tl.load(tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 128), (BLOCK_M, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                qk = tl.dot(q1, kt1, tl.dot(q0, kt0)) * scale
                do0 = tl.load(tl.make_block_ptr(do_base, (clen, 256), (stride_dot, stride_dod), (q_start, 0), (BLOCK_M, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                do1 = tl.load(tl.make_block_ptr(do_base, (clen, 256), (stride_dot, stride_dod), (q_start, 128), (BLOCK_M, 128), (1, 0)), boundary_check=(0,), padding_option="zero")
                dov = tl.dot(do1, vt1, tl.dot(do0, vt0))
                lse_raw = tl.load(lse_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
                lse_vec = tl.where(lse_raw == float("-inf"), 0.0, lse_raw)
                delta_vec = tl.load(delta_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
                probs = tl.where(valid_mn, tl.exp(qk + safe_bias - lse_vec[:, None]), 0.0)
                ds = probs * (dov - delta_vec[:, None])
                p_t = tl.trans(probs.to(do0.dtype))
                ds_t = tl.trans(ds.to(q0.dtype))
                dv0 = tl.dot(p_t, do0, dv0)
                dv1 = tl.dot(p_t, do1, dv1)
                dk0 = tl.dot(ds_t, q0, dk0)
                dk1 = tl.dot(ds_t, q1, dk1)
                ds_prev = tl.where(prev_mn & (~dead_mn), ds, 0.0)
                if BLK == 1:
                    dp_acc += ds_prev
                elif PAGES_PER_TILE == 1:
                    dp_acc += tl.sum(ds_prev, axis=1)[:, None]
                else:
                    dp_acc += tl.sum(tl.reshape(ds_prev, (BLOCK_M, PAGES_PER_TILE, BLK)), axis=2)
            out_mask = (offs_p[:, None] < p_tot) & mask_m[None, :]
            tl.store(dpages_base + offs_p[:, None].to(tl.int64) * stride_pp + offs_m[None, :].to(tl.int64) * stride_pt, tl.trans(dp_acc), mask=out_mask)

        dk_base = dk_ptr + off_b * stride_dkb + off_hkv * stride_dkh
        dv_base = dv_ptr + off_b * stride_dvb + off_hkv * stride_dvh
        tl.store(
            tl.make_block_ptr(dk_base, (n_tot, 256), (stride_dkt, stride_dkd), (n_start, 0), (BLOCK_N, 128), (1, 0)),
            (dk0 * scale).to(kt0.dtype),
            boundary_check=(0,),
        )
        tl.store(
            tl.make_block_ptr(dk_base, (n_tot, 256), (stride_dkt, stride_dkd), (n_start, 128), (BLOCK_N, 128), (1, 0)),
            (dk1 * scale).to(kt1.dtype),
            boundary_check=(0,),
        )
        tl.store(
            tl.make_block_ptr(dv_base, (n_tot, 256), (stride_dvt, stride_dvd), (n_start, 0), (BLOCK_N, 128), (1, 0)),
            dv0.to(vt0.dtype),
            boundary_check=(0,),
        )
        tl.store(
            tl.make_block_ptr(dv_base, (n_tot, 256), (stride_dvt, stride_dvd), (n_start, 128), (BLOCK_N, 128), (1, 0)),
            dv1.to(vt1.dtype),
            boundary_check=(0,),
        )

    @triton.jit
    def _chunk_page_q_bwd_split256_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        pages_ptr,
        dq_ptr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_dqb,
        stride_dqh,
        stride_dqt,
        stride_dqd,
        stride_lb,
        stride_lh,
        stride_lt,
        stride_pb,
        stride_ph,
        stride_pp,
        stride_pt,
        clen,
        n_tot,
        n_hist,
        p_tot,
        n_alive,
        scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        BLK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAGES_PER_TILE: tl.constexpr,
    ):
        RCP_LN2: tl.constexpr = 1.4426950408889634
        pid_m = tl.program_id(0)
        pid_bhq = tl.program_id(1)
        q_start = pid_m * BLOCK_M
        off_b = (pid_bhq // H_Q).to(tl.int64)
        off_hq = (pid_bhq % H_Q).to(tl.int64)
        off_hkv = off_hq // GQA_GROUP

        q_base = q_ptr + off_b * stride_qb + off_hq * stride_qh
        do_base = do_ptr + off_b * stride_dob + off_hq * stride_doh
        k_base = k_ptr + off_b * stride_kb + off_hkv * stride_kh
        v_base = v_ptr + off_b * stride_vb + off_hkv * stride_vh
        pages_base = pages_ptr + off_b * stride_pb + off_hkv * stride_ph

        q0 = tl.load(
            tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 0), (BLOCK_M, 128), (1, 0)),
            boundary_check=(0,),
            padding_option="zero",
        )
        q1 = tl.load(
            tl.make_block_ptr(q_base, (clen, 256), (stride_qt, stride_qd), (q_start, 128), (BLOCK_M, 128), (1, 0)),
            boundary_check=(0,),
            padding_option="zero",
        )
        do0 = tl.load(
            tl.make_block_ptr(do_base, (clen, 256), (stride_dot, stride_dod), (q_start, 0), (BLOCK_M, 128), (1, 0)),
            boundary_check=(0,),
            padding_option="zero",
        )
        do1 = tl.load(
            tl.make_block_ptr(do_base, (clen, 256), (stride_dot, stride_dod), (q_start, 128), (BLOCK_M, 128), (1, 0)),
            boundary_check=(0,),
            padding_option="zero",
        )

        offs_m = q_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < clen
        q_page = n_alive + (offs_m // BLK)
        lse_raw = tl.load(lse_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)
        lse_vec = tl.where(lse_raw == float("-inf"), 0.0, lse_raw)
        delta_vec = tl.load(delta_ptr + off_b * stride_lb + off_hq * stride_lh + offs_m.to(tl.int64) * stride_lt, mask=mask_m, other=0.0)

        kt0_bp = tl.make_block_ptr(k_base, (256, n_tot), (stride_kd, stride_kt), (0, 0), (128, BLOCK_N), (0, 1))
        kt1_bp = tl.make_block_ptr(k_base, (256, n_tot), (stride_kd, stride_kt), (128, 0), (128, BLOCK_N), (0, 1))
        vt0_bp = tl.make_block_ptr(v_base, (256, n_tot), (stride_vd, stride_vt), (0, 0), (128, BLOCK_N), (0, 1))
        vt1_bp = tl.make_block_ptr(v_base, (256, n_tot), (stride_vd, stride_vt), (128, 0), (128, BLOCK_N), (0, 1))

        dq0 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        dq1 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
        n_limit = tl.minimum(n_hist + q_start + BLOCK_M, n_tot)
        scale_log2 = scale * RCP_LN2
        lse_log2 = lse_vec * RCP_LN2
        full_n_end = tl.where(
            q_start + BLOCK_M <= clen,
            ((n_hist + (q_start // BLK) * BLK) // BLOCK_N) * BLOCK_N,
            0,
        )

        for n_start in range(0, full_n_end, BLOCK_N):
            kt0 = tl.load(kt0_bp)
            kt1 = tl.load(kt1_bp)
            qk_log2 = tl.dot(q1, kt1, tl.dot(q0, kt0)) * scale_log2
            vt0 = tl.load(vt0_bp)
            vt1 = tl.load(vt1_bp)
            dov = tl.dot(do1, vt1, tl.dot(do0, vt0))
            bias_log2 = _load_chunk_unmasked_bias(
                pages_base,
                n_start,
                offs_m,
                stride_pp,
                stride_pt,
                RCP_LN2,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            probs = tl.math.exp2(qk_log2 + bias_log2 - lse_log2[:, None])
            ds_lp = (probs * (dov - delta_vec[:, None])).to(kt0.dtype)
            dq0 = tl.dot(ds_lp, tl.trans(kt0), dq0)
            dq1 = tl.dot(ds_lp, tl.trans(kt1), dq1)
            kt0_bp = tl.advance(kt0_bp, (0, BLOCK_N))
            kt1_bp = tl.advance(kt1_bp, (0, BLOCK_N))
            vt0_bp = tl.advance(vt0_bp, (0, BLOCK_N))
            vt1_bp = tl.advance(vt1_bp, (0, BLOCK_N))

        for n_start in range(full_n_end, n_limit, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_tot
            p_for_n = offs_n // BLK
            kt0 = tl.load(kt0_bp, boundary_check=(1,), padding_option="zero")
            kt1 = tl.load(kt1_bp, boundary_check=(1,), padding_option="zero")
            qk = tl.dot(q1, kt1, tl.dot(q0, kt0)) * scale
            vt0 = tl.load(vt0_bp, boundary_check=(1,), padding_option="zero")
            vt1 = tl.load(vt1_bp, boundary_check=(1,), padding_option="zero")
            dov = tl.dot(do1, vt1, tl.dot(do0, vt0))
            causal_mn = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= (n_hist + offs_m[:, None]))
            prev_mn = causal_mn & (p_for_n[None, :] < q_page[:, None]) & (p_for_n[None, :] < p_tot)
            raw_bias = _load_chunk_masked_bias(
                pages_base,
                n_start,
                offs_m,
                mask_m,
                p_tot,
                stride_pp,
                stride_pt,
                BLK,
                BLOCK_M,
                BLOCK_N,
                PAGES_PER_TILE,
            )
            dead_mn = prev_mn & (raw_bias <= -1e30)
            valid_mn = causal_mn & (~dead_mn)
            safe_bias = tl.where(prev_mn & (~dead_mn), raw_bias, 0.0)
            probs = tl.where(valid_mn, tl.exp(qk + safe_bias - lse_vec[:, None]), 0.0)
            ds_lp = (probs * (dov - delta_vec[:, None])).to(kt0.dtype)
            dq0 = tl.dot(ds_lp, tl.trans(kt0), dq0)
            dq1 = tl.dot(ds_lp, tl.trans(kt1), dq1)
            kt0_bp = tl.advance(kt0_bp, (0, BLOCK_N))
            kt1_bp = tl.advance(kt1_bp, (0, BLOCK_N))
            vt0_bp = tl.advance(vt0_bp, (0, BLOCK_N))
            vt1_bp = tl.advance(vt1_bp, (0, BLOCK_N))

        dq_base = dq_ptr + off_b * stride_dqb + off_hq * stride_dqh
        tl.store(
            tl.make_block_ptr(dq_base, (clen, 256), (stride_dqt, stride_dqd), (q_start, 0), (BLOCK_M, 128), (1, 0)),
            (dq0 * scale).to(q0.dtype),
            boundary_check=(0,),
        )
        tl.store(
            tl.make_block_ptr(dq_base, (clen, 256), (stride_dqt, stride_dqd), (q_start, 128), (BLOCK_M, 128), (1, 0)),
            (dq1 * scale).to(q0.dtype),
            boundary_check=(0,),
        )


def _has_working_block_ptr() -> bool:
    if not HAS_TRITON:
        return False
    try:
        from packaging.version import Version

        return Version(triton.__version__.split("+")[0]) < Version("3.9.0")
    except Exception:
        return False


def _device_max_smem(device: torch.device | None = None) -> int:
    if not torch.cuda.is_available():
        return 166912
    props = torch.cuda.get_device_properties(device if device is not None else torch.cuda.current_device())
    return int(
        getattr(
            props,
            "shared_memory_per_block_optin",
            getattr(props, "shared_memory_per_multiprocessor", 101376),
        )
    )


def _select_flash_tile_config(
    head_dim: int, blk: int, use_ieee: bool, device: torch.device | None = None
) -> tuple[int, int, int, int, int, int]:
    """Selects zero-register-spill (fwd_m, fwd_n, bwd_m, bwd_n, warps, stages) across datacenter (164KB) & workstation/Blackwell (99KB) GPUs."""
    low_smem = _device_max_smem(device) < 140000
    if use_ieee:
        if head_dim >= 256 and low_smem:
            bm = max(16, blk)
            bn = max(16, blk)
            return bm, bn, bm, bn, 4, 1
        bm = max(32, blk)
        bn = max(32, blk)
        warps = 8 if head_dim >= 128 else 4
        return bm, bn, bm, bn, warps, 1
    if head_dim >= 256:
        if low_smem:
            return max(64, blk), max(32, blk), max(32, blk), max(32, blk), 8, 1
        # HEAD_DIM=256 (Qwen3.5-9B): BLOCK_N=32 keeps (dk_acc + dv_acc + k + v) well below 255 regs/thread at 8 warps!
        return max(64, blk), max(32, blk), max(32, blk), max(32, blk), 8, 2
    if head_dim >= 128:
        return max(64, blk), max(64, blk), max(64, blk), max(32, blk), 8, 1 if low_smem else 2
    return max(64, blk), max(64, blk), max(64, blk), max(64, blk), 4, 2


class _FusedChunkPageLogMass(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        w_all: torch.Tensor,
        u_c: torch.Tensor,
        b_c: torch.Tensor,
        g_all: torch.Tensor,
        kappa: torch.Tensor,
        alive_lm: torch.Tensor,
        n_alive: int,
        blk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_f = w_all.detach().float().contiguous()
        u_f = u_c.detach().float().contiguous()
        b_f = b_c.detach().float().contiguous()
        g_f = g_all.detach().float().contiguous()
        k_f = kappa.detach().float().reshape(-1).contiguous()
        bsz, h_kv, p_tot, _ = w_f.shape
        clen = u_f.size(2)
        if n_alive > 0:
            init_f = alive_lm.detach().float().contiguous()
        else:
            init_f = w_f.new_empty((bsz, h_kv, 1))

        with torch.amp.autocast(device_type=w_f.device.type, enabled=False):
            sim_c = torch.matmul(w_f, u_f.transpose(-1, -2)).contiguous()
        pages = torch.empty((bsz, h_kv, p_tot, clen), device=w_f.device, dtype=torch.float32)
        end_lm = torch.empty((bsz, h_kv, p_tot), device=w_f.device, dtype=torch.float32)
        block_t = 512 if clen >= 512 else 256
        _chunk_page_mass_fwd_kernel[(p_tot, bsz * h_kv)](
            sim_c,
            b_f,
            g_f,
            k_f,
            init_f,
            pages,
            end_lm,
            *sim_c.stride(),
            *b_f.stride(),
            *g_f.stride(),
            *init_f.stride(),
            *pages.stride(),
            *end_lm.stride(),
            clen,
            int(n_alive),
            H_KV=h_kv,
            BLK=int(blk),
            BLOCK_T=block_t,
            num_warps=4,
        )
        del sim_c
        ctx.save_for_backward(w_f, u_f, b_f, g_f, k_f)
        ctx.n_alive = int(n_alive)
        ctx.blk = int(blk)
        ctx.kappa_shape = kappa.shape
        ctx.alive_lm_shape = alive_lm.shape
        ctx.w_dtype = w_all.dtype
        ctx.u_dtype = u_c.dtype
        ctx.b_dtype = b_c.dtype
        ctx.g_dtype = g_all.dtype
        ctx.init_dtype = alive_lm.dtype
        return pages, end_lm

    @staticmethod
    def backward(ctx, d_pages: torch.Tensor | None, d_end: torch.Tensor | None):
        if not any(ctx.needs_input_grad[:6]):
            return (None,) * 8
        w_f, u_f, b_f, g_f, k_f = ctx.saved_tensors
        bsz, h_kv, p_tot, _ = w_f.shape
        clen = u_f.size(2)
        n_alive = ctx.n_alive

        with torch.amp.autocast(device_type=w_f.device.type, enabled=False):
            sim_c = torch.matmul(w_f, u_f.transpose(-1, -2)).contiguous()
        has_dp = d_pages is not None
        has_de = d_end is not None
        dp_c = d_pages.float().contiguous() if has_dp else sim_c
        de_c = d_end.float().contiguous() if has_de else g_f

        d_sim = torch.empty_like(sim_c, dtype=torch.float32)
        d_beta = torch.zeros_like(b_f, dtype=torch.float32)
        d_g = torch.empty_like(g_f, dtype=torch.float32)
        calc_dm = bool(ctx.needs_input_grad[4])
        d_m = torch.zeros_like(k_f, dtype=torch.float32)
        calc_dinit = bool(ctx.needs_input_grad[5]) and n_alive > 0
        d_init = torch.empty((bsz, h_kv, max(1, n_alive)), device=w_f.device, dtype=torch.float32)

        block_t = 512 if clen >= 512 else 256
        _chunk_page_mass_bwd_kernel[(p_tot, bsz * h_kv)](
            sim_c,
            b_f,
            g_f,
            k_f,
            dp_c,
            de_c,
            d_sim,
            d_beta,
            d_g,
            d_m,
            d_init,
            *sim_c.stride(),
            *b_f.stride(),
            *g_f.stride(),
            *dp_c.stride(),
            *de_c.stride(),
            *d_init.stride(),
            clen,
            n_alive,
            HAS_DPAGES=has_dp,
            HAS_DEND=has_de,
            CALC_DMARGIN=calc_dm,
            CALC_DINIT=calc_dinit,
            H_KV=h_kv,
            BLK=ctx.blk,
            BLOCK_T=block_t,
            num_warps=4,
        )
        del sim_c
        with torch.amp.autocast(device_type=w_f.device.type, enabled=False):
            d_w = torch.matmul(d_sim, u_f).to(dtype=ctx.w_dtype) if ctx.needs_input_grad[0] else None
            d_u = torch.matmul(d_sim.transpose(-1, -2), w_f).to(dtype=ctx.u_dtype) if ctx.needs_input_grad[1] else None
        del d_sim
        if ctx.needs_input_grad[5]:
            d_alive_out = (
                d_init.to(dtype=ctx.init_dtype)
                if n_alive > 0
                else torch.zeros(ctx.alive_lm_shape, device=w_f.device, dtype=ctx.init_dtype)
            )
        else:
            d_alive_out = None
        return (
            d_w,
            d_u,
            d_beta.to(dtype=ctx.b_dtype) if ctx.needs_input_grad[2] else None,
            d_g.to(dtype=ctx.g_dtype) if ctx.needs_input_grad[3] else None,
            d_m.view(ctx.kappa_shape) if calc_dm else None,
            d_alive_out,
            None,
            None,
        )


class _TritonChunkPageFlashAttn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        v_act: torch.Tensor,
        ell_pages: torch.Tensor,
        n_alive: int,
        blk: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, h_q, clen, head_dim = q_rot.shape
        h_kv = k_rot.size(1)
        grp = h_q // h_kv
        n_tot = k_rot.size(2)
        p_tot = ell_pages.size(2)
        n_hist = int(n_alive) * int(blk)

        q_c = q_rot.detach() if q_rot.stride(-1) == 1 else q_rot.detach().contiguous()
        k_c = k_rot.detach().to(dtype=q_c.dtype)
        if k_c.stride(-1) != 1:
            k_c = k_c.contiguous()
        v_c = v_act.detach().to(dtype=q_c.dtype)
        if v_c.stride(-1) != 1:
            v_c = v_c.contiguous()
        p_c = ell_pages.detach().float()
        if not p_c.is_contiguous():
            p_c = p_c.contiguous()

        out = torch.empty_like(q_c)
        lse = torch.empty((bsz, h_q, clen), device=q_c.device, dtype=torch.float32)

        use_ieee = q_c.dtype == torch.float32
        if head_dim == 256 and not use_ieee and _has_working_block_ptr():
            fwd_m = max(64, int(blk))
            fwd_n = max(64, int(blk))
            _chunk_page_attn_fwd_split256_kernel[(triton.cdiv(clen, fwd_m), bsz * h_q)](
                q_c,
                k_c,
                v_c,
                p_c,
                out,
                lse,
                *q_c.stride(),
                *k_c.stride(),
                *v_c.stride(),
                *p_c.stride(),
                *out.stride(),
                *lse.stride(),
                clen,
                n_tot,
                n_hist,
                p_tot,
                int(n_alive),
                float(scale),
                H_Q=h_q,
                GQA_GROUP=grp,
                BLK=int(blk),
                BLOCK_M=fwd_m,
                BLOCK_N=fwd_n,
                PAGES_PER_TILE=fwd_n // int(blk),
                num_warps=8,
                num_stages=2,
            )
        else:
            fwd_m, fwd_n, _, _, warps, stages = _select_flash_tile_config(head_dim, int(blk), use_ieee, q_c.device)
            ppt_fwd = fwd_n // int(blk)
            _chunk_page_attn_fwd_kernel[(triton.cdiv(clen, fwd_m), bsz * h_q)](
                q_c,
                k_c,
                v_c,
                p_c,
                out,
                lse,
                *q_c.stride(),
                *k_c.stride(),
                *v_c.stride(),
                *p_c.stride(),
                *out.stride(),
                *lse.stride(),
                clen,
                n_tot,
                n_hist,
                p_tot,
                int(n_alive),
                float(scale),
                H_Q=h_q,
                GQA_GROUP=grp,
                HEAD_DIM=head_dim,
                BLK=int(blk),
                BLOCK_M=fwd_m,
                BLOCK_N=fwd_n,
                PAGES_PER_TILE=ppt_fwd,
                USE_IEEE=use_ieee,
                num_warps=warps,
                num_stages=stages,
            )
        ctx.save_for_backward(out.detach(), q_c, k_c, v_c, lse, p_c)
        ctx.n_alive = int(n_alive)
        ctx.blk = int(blk)
        ctx.scale = float(scale)
        ctx.k_dtype = k_rot.dtype
        ctx.v_dtype = v_act.dtype
        ctx.p_dtype = ell_pages.dtype
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, _grad_lse: torch.Tensor | None):
        if grad_out is None or not any(ctx.needs_input_grad[:4]):
            return (None,) * 7
        out, q_c, k_c, v_c, lse, p_c = ctx.saved_tensors
        bsz, h_q, clen, head_dim = q_c.shape
        h_kv = k_c.size(1)
        grp = h_q // h_kv
        n_tot = k_c.size(2)
        p_tot = p_c.size(2)
        blk = ctx.blk
        n_alive = ctx.n_alive
        n_hist = n_alive * blk
        scale = ctx.scale

        do_in = grad_out.to(dtype=q_c.dtype)
        if do_in.stride(-1) != 1:
            do_in = do_in.contiguous()

        delta_c = torch.empty((bsz, h_q, clen), device=q_c.device, dtype=torch.float32)
        prep_m = 64 if head_dim >= 256 else 128
        _bwd_preprocess_kernel[(triton.cdiv(clen, prep_m), bsz * h_q)](
            out,
            do_in,
            delta_c,
            *out.stride(),
            *do_in.stride(),
            *delta_c.stride(),
            clen,
            H_Q=h_q,
            HEAD_DIM=head_dim,
            BLOCK_M=prep_m,
            num_warps=4,
        )

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        d_pages = torch.zeros((bsz, h_kv, p_tot, clen), device=p_c.device, dtype=torch.float32)

        use_ieee = q_c.dtype == torch.float32
        if head_dim == 256 and not use_ieee and _has_working_block_ptr():
            kv_m = max(32, blk)
            kv_n = max(64, blk)
            _chunk_page_kv_bwd_split256_kernel[(triton.cdiv(n_tot, kv_n), bsz * h_kv)](
                q_c,
                k_c,
                v_c,
                do_in,
                lse,
                delta_c,
                p_c,
                dk,
                dv,
                d_pages,
                *q_c.stride(),
                *k_c.stride(),
                *v_c.stride(),
                *do_in.stride(),
                *dk.stride(),
                *dv.stride(),
                *lse.stride(),
                *p_c.stride(),
                clen,
                n_tot,
                n_hist,
                p_tot,
                n_alive,
                scale,
                H_KV=h_kv,
                GQA_GROUP=grp,
                BLK=blk,
                BLOCK_M=kv_m,
                BLOCK_N=kv_n,
                PAGES_PER_TILE=kv_n // blk,
                num_warps=8,
                num_stages=1,
            )
            qb_m = max(32, blk)
            qb_n = max(64, blk)
            _chunk_page_q_bwd_split256_kernel[(triton.cdiv(clen, qb_m), bsz * h_q)](
                q_c,
                k_c,
                v_c,
                do_in,
                lse,
                delta_c,
                p_c,
                dq,
                *q_c.stride(),
                *k_c.stride(),
                *v_c.stride(),
                *do_in.stride(),
                *dq.stride(),
                *lse.stride(),
                *p_c.stride(),
                clen,
                n_tot,
                n_hist,
                p_tot,
                n_alive,
                scale,
                H_Q=h_q,
                GQA_GROUP=grp,
                BLK=blk,
                BLOCK_M=qb_m,
                BLOCK_N=qb_n,
                PAGES_PER_TILE=qb_n // blk,
                num_warps=8,
                num_stages=2,
            )
        else:
            _, _, bwd_m, bwd_n, warps, stages = _select_flash_tile_config(head_dim, blk, use_ieee, q_c.device)
            ppt_bwd = bwd_n // blk
            _chunk_page_kv_bwd_kernel[(triton.cdiv(n_tot, bwd_n), bsz * h_kv)](
                q_c,
                k_c,
                v_c,
                do_in,
                lse,
                delta_c,
                p_c,
                dk,
                dv,
                d_pages,
                *q_c.stride(),
                *k_c.stride(),
                *v_c.stride(),
                *do_in.stride(),
                *dk.stride(),
                *dv.stride(),
                *lse.stride(),
                *p_c.stride(),
                clen,
                n_tot,
                n_hist,
                p_tot,
                n_alive,
                scale,
                H_KV=h_kv,
                GQA_GROUP=grp,
                HEAD_DIM=head_dim,
                BLK=blk,
                BLOCK_M=bwd_m,
                BLOCK_N=bwd_n,
                PAGES_PER_TILE=ppt_bwd,
                USE_IEEE=use_ieee,
                num_warps=warps,
                num_stages=stages,
            )
            _chunk_page_q_bwd_kernel[(triton.cdiv(clen, bwd_m), bsz * h_q)](
                q_c,
                k_c,
                v_c,
                do_in,
                lse,
                delta_c,
                p_c,
                dq,
                *q_c.stride(),
                *k_c.stride(),
                *v_c.stride(),
                *do_in.stride(),
                *dq.stride(),
                *lse.stride(),
                *p_c.stride(),
                clen,
                n_tot,
                n_hist,
                p_tot,
                n_alive,
                scale,
                H_Q=h_q,
                GQA_GROUP=grp,
                HEAD_DIM=head_dim,
                BLK=blk,
                BLOCK_M=bwd_m,
                BLOCK_N=bwd_n,
                PAGES_PER_TILE=ppt_bwd,
                USE_IEEE=use_ieee,
                num_warps=warps,
                num_stages=stages,
            )

        return (
            dq if ctx.needs_input_grad[0] else None,
            dk.to(dtype=ctx.k_dtype) if ctx.needs_input_grad[1] else None,
            dv.to(dtype=ctx.v_dtype) if ctx.needs_input_grad[2] else None,
            d_pages.to(dtype=ctx.p_dtype) if ctx.needs_input_grad[3] else None,
            None,
            None,
            None,
        )


@torch._dynamo.disable
def fused_chunk_spherical_cap_log_mass(
    w_all: torch.Tensor,
    u_c: torch.Tensor,
    b_c: torch.Tensor,
    g_all: torch.Tensor,
    kappa: torch.Tensor,
    alive_lm: torch.Tensor,
    n_alive: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton spherical-cap damage + prefix scan over [history_pages + intra_chunk_pages].

    Returns:
      ell_pages: [B, H_kv, P_tot, clen] (float32)
      end_lm:    [B, H_kv, P_tot]       (float32)
    """
    return _FusedChunkPageLogMass.apply(w_all, u_c, b_c, g_all, kappa, alive_lm, int(n_alive), int(block_size))


@torch._dynamo.disable
def triton_chunk_page_flash_attn(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_act: torch.Tensor,
    ell_pages: torch.Tensor,
    n_alive: int,
    block_size: int,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GQA + Page-Bias Triton FlashAttention (supports HEAD_DIM in {32, 64, 128, 256}).

    Eliminates all GQA `repeat_kv(K/V)` copies and 64x `repeat_interleave + repeat_kv` dense bias materialization.
    Returns (out: [B, H_q, clen, D], lse: [B, H_q, clen] float32).
    """
    sc = (1.0 / math.sqrt(q_rot.size(-1))) if scale is None else float(scale)
    return _TritonChunkPageFlashAttn.apply(q_rot, k_rot, v_act, ell_pages, int(n_alive), int(block_size), sc)


def can_use_triton_chunk_flash(q: torch.Tensor, block_size: int) -> bool:
    return (
        HAS_TRITON
        and q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and q.size(-1) in (32, 64, 128, 256)
        and block_size in (1, 8, 16, 32)
        and (32 % block_size == 0)
    )


def compute_spherical_cap_step_damage_pytorch(
    u_hat: torch.Tensor,
    w_hat: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    kappa: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable FP32 spherical-cap step damage [B, H_kv, T, P].

    Any cosine similarity <= kappa evaluates to IEEE exact 0.0, preventing chronic long-horizon leakage.
    """
    with torch.amp.autocast(device_type=u_hat.device.type, enabled=False):
        sim = torch.matmul(u_hat.float(), w_hat.float().transpose(-1, -2))
        kap = kappa.float().view(1, -1, 1, 1)
        hinge = torch.relu(sim - kap) / (1.0 - kap).clamp_min(1e-4)
        return (hinge * hinge) * beta.float().unsqueeze(-1) * gamma.float().unsqueeze(-2)


def compute_spherical_cap_step_damage(
    u_hat: torch.Tensor,
    w_hat: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    kappa: torch.Tensor,
    prefer_triton: bool = True,
) -> torch.Tensor:
    bsz, h_kv, t_len, d_e = u_hat.shape
    p_len = w_hat.size(2)
    if p_len == 0 or t_len == 0:
        return u_hat.new_zeros((bsz, h_kv, t_len, p_len), dtype=torch.float32)

    can_use_triton = (
        prefer_triton
        and HAS_TRITON
        and not torch.is_grad_enabled()
        and u_hat.is_cuda
        and bsz == 1
        and d_e in (16, 32, 64, 128)
        and t_len >= 16
        and p_len >= 16
    )
    if can_use_triton:
        out = torch.empty((1, h_kv, t_len, p_len), device=u_hat.device, dtype=torch.float32)
        u_c = u_hat.contiguous().float()
        w_c = w_hat.contiguous().float()
        b_c = beta.contiguous().float()
        g_c = gamma.contiguous().float()
        k_c = kappa.contiguous().view(h_kv).float()
        block_t = 32
        block_p = 32
        grid = (h_kv, triton.cdiv(t_len, block_t), triton.cdiv(p_len, block_p))
        _spherical_cap_damage_fwd_kernel[grid](
            u_c,
            w_c,
            b_c,
            g_c,
            k_c,
            out,
            *u_c.stride(),
            *w_c.stride(),
            *b_c.stride(),
            *g_c.stride(),
            *out.stride(),
            t_len,
            p_len,
            D_ERASE=d_e,
            BLOCK_T=block_t,
            BLOCK_P=block_p,
        )
        return out

    return compute_spherical_cap_step_damage_pytorch(u_hat, w_hat, beta, gamma, kappa)


def online_softmax_tile_step(
    m_acc: torch.Tensor,
    l_acc: torch.Tensor,
    o_acc: torch.Tensor,
    scores_tile: torch.Tensor,
    v_tile: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tile_max = scores_tile.amax(dim=-1, keepdim=True)
    m_new = torch.maximum(m_acc, tile_max)
    m_safe = torch.where(m_new == float("-inf"), 0.0, m_new)
    m_prev_safe = torch.where(m_acc == float("-inf"), m_safe, m_acc)
    alpha = torch.exp(m_prev_safe - m_safe)
    probs_unnorm = torch.where(scores_tile > float("-inf"), torch.exp(scores_tile - m_safe), 0.0)
    l_new = l_acc * alpha + probs_unnorm.sum(dim=-1, keepdim=True)
    o_new = o_acc * alpha + torch.matmul(probs_unnorm, v_tile).float()
    return m_new, l_new, o_new


if HAS_TRITON:

    @triton.jit
    def _triton_fmax_combine(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def _paged_step_damage_1tok_kernel(
        U_ptr,
        Beta_ptr,
        Kappa_ptr,
        Slot_ptr,
        W_blocks_ptr,
        G_blocks_ptr,
        LM_blocks_ptr,
        Out_lm_start_ptr,
        Out_dmg_ptr,
        Out_ell_ptr,
        stride_uh,
        stride_ud,
        stride_bh,
        stride_kh,
        stride_s,
        stride_ws,
        stride_wh,
        stride_wd,
        stride_gs,
        stride_gh,
        stride_lms,
        stride_lmh,
        P_len,
        H_KV: tl.constexpr,
        D_ERASE: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        h_idx = tl.program_id(1).to(tl.int64)
        offs_p = (pid_p * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
        mask_p = offs_p < P_len
        offs_d = tl.arange(0, D_ERASE).to(tl.int64)

        slots = tl.load(Slot_ptr + offs_p * stride_s, mask=mask_p, other=0).to(tl.int64)
        u_vec = tl.load(U_ptr + h_idx * stride_uh + offs_d * stride_ud).to(tl.float32)
        w_tile = tl.load(
            W_blocks_ptr + slots[:, None] * stride_ws + h_idx * stride_wh + offs_d[None, :] * stride_wd,
            mask=mask_p[:, None],
            other=0.0,
        ).to(tl.float32)
        sim = tl.sum(w_tile * u_vec[None, :], axis=1)
        kap = tl.load(Kappa_ptr + h_idx * stride_kh).to(tl.float32)
        denom = tl.maximum(1.0 - kap, 1e-4)
        hinge = tl.maximum(sim - kap, 0.0) / denom
        beta_v = tl.load(Beta_ptr + h_idx * stride_bh).to(tl.float32)
        gamma_v = tl.load(G_blocks_ptr + slots * stride_gs + h_idx * stride_gh, mask=mask_p, other=0.0).to(tl.float32)
        dmg = (hinge * hinge) * beta_v * gamma_v
        lm_start = tl.load(LM_blocks_ptr + slots * stride_lms + h_idx * stride_lmh, mask=mask_p, other=0.0).to(tl.float32)
        ell = lm_start - dmg

        tl.store(Out_lm_start_ptr + offs_p * H_KV + h_idx, lm_start, mask=mask_p)
        tl.store(Out_dmg_ptr + h_idx * P_len + offs_p, dmg, mask=mask_p)
        tl.store(Out_ell_ptr + h_idx * P_len + offs_p, ell, mask=mask_p)

    @triton.jit
    def _streaming_positions_kernel(
        LM_ptr,
        Pos_blocks_ptr,
        Pos_tail_ptr,
        Pos_query_ptr,
        stride_lmp,
        stride_lmh,
        n_act,
        n_act_tok_f32,
        tail_len,
        tail_len_f32,
        chunk_len,
        BLK: tl.constexpr,
        BLOCK_P: tl.constexpr,
        INTRA_UNIT: tl.constexpr,
    ):
        h = tl.program_id(0).to(tl.int64)
        running_sum = tl.zeros((), dtype=tl.float32)
        running_max_shift = tl.full((), float("-inf"), dtype=tl.float32)
        offs_b = tl.arange(0, BLK).to(tl.float32)
        offs_bi = tl.arange(0, BLK).to(tl.int64)
        n_act_tok = (h * 0 + n_act) * BLK

        for p0 in range(0, n_act, BLOCK_P):
            offs_p = p0 + tl.arange(0, BLOCK_P)
            mask_p = offs_p < n_act
            offs_pi = offs_p.to(tl.int64)
            lm = tl.load(LM_ptr + offs_pi * stride_lmp + h * stride_lmh, mask=mask_p, other=-1e30).to(tl.float32)
            m = tl.where(mask_p, tl.exp(lm), 0.0)
            span = m * float(BLK)
            inc_sum = tl.cumsum(span, axis=0)
            page_start = running_sum + inc_sum - span
            running_sum = running_sum + tl.sum(span, axis=0)

            if INTRA_UNIT:
                p_idx = offs_p.to(tl.float32) * float(BLK)
                shift = tl.where(mask_p, page_start - p_idx, float("-inf"))
                tile_cmax = tl.associative_scan(shift, 0, _triton_fmax_combine)
                cmax = tl.maximum(running_max_shift, tile_cmax)
                running_max_shift = tl.maximum(running_max_shift, tl.max(shift, axis=0))
                mono_start = cmax + p_idx
                pos_tile = mono_start[:, None] + offs_b[None, :]
            else:
                pos_tile = page_start[:, None] + m[:, None] * offs_b[None, :]

            tl.store(
                Pos_blocks_ptr + h * n_act_tok + offs_pi[:, None] * BLK + offs_bi[None, :],
                pos_tile,
                mask=mask_p[:, None],
            )

        if INTRA_UNIT:
            total_hist_span = tl.maximum(running_sum, running_max_shift + n_act_tok_f32)
        else:
            total_hist_span = running_sum

        for t0 in range(0, tail_len, BLOCK_P):
            offs_t = t0 + tl.arange(0, BLOCK_P)
            mask_t = offs_t < tail_len
            tl.store(
                Pos_tail_ptr + h * tail_len + offs_t.to(tl.int64),
                total_hist_span + offs_t.to(tl.float32),
                mask=mask_t,
            )

        q_base = total_hist_span + tail_len_f32
        for q0 in range(0, chunk_len, BLOCK_P):
            offs_q = q0 + tl.arange(0, BLOCK_P)
            mask_q = offs_q < chunk_len
            tl.store(
                Pos_query_ptr + h * chunk_len + offs_q.to(tl.int64),
                q_base + offs_q.to(tl.float32),
                mask=mask_q,
            )

    @triton.jit
    def _gather_partial_rope_kv_kernel(
        K_ptr,
        V_ptr,
        Slot_ptr,
        Pos_ptr,
        InvFreq_ptr,
        K_out_ptr,
        V_out_ptr,
        stride_ks,
        stride_kh,
        stride_kb,
        stride_kd,
        stride_vs,
        stride_vh,
        stride_vb,
        stride_vd,
        stride_s,
        stride_ph,
        stride_pn,
        n_tok,
        BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        Q_DIM: tl.constexpr,
        ROT_HALF: tl.constexpr,
    ):
        p_idx = tl.program_id(0).to(tl.int64)
        h_kv = tl.program_id(1).to(tl.int64)
        slot = tl.load(Slot_ptr + p_idx * stride_s).to(tl.int64)

        offs_b = tl.arange(0, BLK).to(tl.int64)
        tok_offs = p_idx * BLK + offs_b
        offs_rh = tl.arange(0, ROT_HALF).to(tl.int64)
        offs_qd = tl.arange(0, Q_DIM).to(tl.int64)

        pos = tl.load(Pos_ptr + h_kv * stride_ph + tok_offs * stride_pn).to(tl.float32)
        inv_f = tl.load(InvFreq_ptr + offs_rh).to(tl.float32)
        ang = pos[:, None] * inv_f[None, :]
        cs = tl.cos(ang)
        sn = tl.sin(ang)

        k_base = K_ptr + slot * stride_ks + h_kv * stride_kh + offs_b[:, None] * stride_kb
        v_base = V_ptr + slot * stride_vs + h_kv * stride_vh + offs_b[:, None] * stride_vb
        out_base = (h_kv * n_tok) * HEAD_DIM + tok_offs[:, None] * HEAD_DIM

        k1 = tl.load(k_base + offs_rh[None, :] * stride_kd).to(tl.float32)
        k2 = tl.load(k_base + (ROT_HALF + offs_rh)[None, :] * stride_kd).to(tl.float32)
        kr1 = (k1 * cs - k2 * sn).to(K_out_ptr.dtype.element_ty)
        kr2 = (k2 * cs + k1 * sn).to(K_out_ptr.dtype.element_ty)
        tl.store(K_out_ptr + out_base + offs_rh[None, :], kr1)
        tl.store(K_out_ptr + out_base + (ROT_HALF + offs_rh)[None, :], kr2)

        for q_idx in tl.static_range(1, 4):
            d_cols = q_idx * Q_DIM + offs_qd
            kp = tl.load(k_base + d_cols[None, :] * stride_kd).to(K_out_ptr.dtype.element_ty)
            tl.store(K_out_ptr + out_base + d_cols[None, :], kp)

        for q_idx in tl.static_range(0, 4):
            d_cols = q_idx * Q_DIM + offs_qd
            vp = tl.load(v_base + d_cols[None, :] * stride_vd).to(V_out_ptr.dtype.element_ty)
            tl.store(V_out_ptr + out_base + d_cols[None, :], vp)

    @triton.jit
    def _paged_ckv_flash_decode_split_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Slot_ptr,
        Pos_ptr,
        Ell_ptr,
        InvFreq_ptr,
        Split_M_ptr,
        Split_L_ptr,
        Split_O_ptr,
        stride_ks,
        stride_kh,
        stride_kb,
        stride_kd,
        stride_vs,
        stride_vh,
        stride_vb,
        stride_vd,
        stride_s,
        stride_ph,
        stride_pn,
        stride_eh,
        stride_ep,
        n_pages,
        pages_per_split,
        scale,
        NUM_SPLITS: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        Q_DIM: tl.constexpr,
        ROT_HALF: tl.constexpr,
    ):
        s_idx = tl.program_id(0)
        h_kv = tl.program_id(1).to(tl.int64)

        p_start = s_idx * pages_per_split
        p_end = tl.minimum(n_pages, p_start + pages_per_split)

        offs_m = tl.arange(0, 16).to(tl.int64)
        mask_g = offs_m < GQA_GROUP
        offs_b = tl.arange(0, BLK).to(tl.int64)
        offs_rh = tl.arange(0, ROT_HALF).to(tl.int64)
        offs_qd = tl.arange(0, Q_DIM).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

        q_heads = h_kv * GQA_GROUP + offs_m
        q_row_base = Q_ptr + q_heads[:, None] * HEAD_DIM
        k_dt = K_ptr.dtype.element_ty
        v_dt = V_ptr.dtype.element_ty

        q_q0 = tl.load(q_row_base + offs_qd[None, :], mask=mask_g[:, None], other=0.0).to(k_dt)
        q_q1 = tl.load(q_row_base + (Q_DIM + offs_qd)[None, :], mask=mask_g[:, None], other=0.0).to(k_dt)
        q_q2 = tl.load(q_row_base + (2 * Q_DIM + offs_qd)[None, :], mask=mask_g[:, None], other=0.0).to(k_dt)
        q_q3 = tl.load(q_row_base + (3 * Q_DIM + offs_qd)[None, :], mask=mask_g[:, None], other=0.0).to(k_dt)

        inv_f = tl.load(InvFreq_ptr + offs_rh).to(tl.float32)

        m_i = tl.full([16], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([16], dtype=tl.float32)
        o_acc = tl.zeros([16, HEAD_DIM], dtype=tl.float32)

        for p in range(p_start, p_end):
            p_i64 = tl.zeros((), dtype=tl.int64) + p
            slot = tl.load(Slot_ptr + p_i64 * stride_s).to(tl.int64)
            ell = tl.load(Ell_ptr + h_kv * stride_eh + p_i64 * stride_ep).to(tl.float32)

            tok_offs = p_i64 * BLK + offs_b
            pos = tl.load(Pos_ptr + h_kv * stride_ph + tok_offs * stride_pn).to(tl.float32)
            ang = pos[:, None] * inv_f[None, :]
            cs = tl.cos(ang)
            sn = tl.sin(ang)

            k_base = K_ptr + slot * stride_ks + h_kv * stride_kh + offs_b[:, None] * stride_kb
            k1 = tl.load(k_base + offs_rh[None, :] * stride_kd).to(tl.float32)
            k2 = tl.load(k_base + (ROT_HALF + offs_rh)[None, :] * stride_kd).to(tl.float32)
            kr1 = (k1 * cs - k2 * sn).to(k_dt)
            kr2 = (k2 * cs + k1 * sn).to(k_dt)
            k_q0 = tl.reshape(tl.permute(tl.join(kr1, kr2), (0, 2, 1)), [BLK, Q_DIM])

            k_q1 = tl.load(k_base + (Q_DIM + offs_qd)[None, :] * stride_kd)
            k_q2 = tl.load(k_base + (2 * Q_DIM + offs_qd)[None, :] * stride_kd)
            k_q3 = tl.load(k_base + (3 * Q_DIM + offs_qd)[None, :] * stride_kd)

            raw = (
                tl.dot(q_q0, tl.trans(k_q0), input_precision="ieee")
                + tl.dot(q_q1, tl.trans(k_q1), input_precision="ieee")
                + tl.dot(q_q2, tl.trans(k_q2), input_precision="ieee")
                + tl.dot(q_q3, tl.trans(k_q3), input_precision="ieee")
            )
            scores = raw * scale + ell

            p_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, p_max)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_safe))
            probs = tl.where(scores > float("-inf"), tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(probs, axis=1)
            m_i = m_new

            v_base = V_ptr + slot * stride_vs + h_kv * stride_vh + offs_b[:, None] * stride_vb
            v_full = tl.load(v_base + offs_d[None, :] * stride_vd)
            o_acc = o_acc * alpha[:, None] + tl.dot(probs.to(v_dt), v_full, input_precision="ieee")

        s_i64 = s_idx.to(tl.int64)
        meta_idx = q_heads * NUM_SPLITS + s_i64
        tl.store(Split_M_ptr + meta_idx, m_i, mask=mask_g)
        tl.store(Split_L_ptr + meta_idx, l_i, mask=mask_g)
        tl.store(Split_O_ptr + meta_idx[:, None] * HEAD_DIM + offs_d[None, :], o_acc, mask=mask_g[:, None])

    @triton.jit
    def _paged_ckv_flash_decode_reduce_kernel(
        Split_M_ptr,
        Split_L_ptr,
        Split_O_ptr,
        Out_M_ptr,
        Out_L_ptr,
        Out_O_ptr,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_hq = tl.program_id(0).to(tl.int64)
        offs_s = tl.arange(0, NUM_SPLITS).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

        sm = tl.load(Split_M_ptr + pid_hq * NUM_SPLITS + offs_s).to(tl.float32)
        sl = tl.load(Split_L_ptr + pid_hq * NUM_SPLITS + offs_s).to(tl.float32)
        m_max = tl.max(sm, axis=0)
        m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
        scales = tl.where(sm > float("-inf"), tl.exp(sm - m_safe), 0.0)
        l_sum = tl.sum(sl * scales, axis=0)

        so = tl.load(Split_O_ptr + (pid_hq * NUM_SPLITS + offs_s[:, None]) * HEAD_DIM + offs_d[None, :]).to(tl.float32)
        o_sum = tl.sum(scales[:, None] * so, axis=0)

        tl.store(Out_M_ptr + pid_hq, m_max)
        tl.store(Out_L_ptr + pid_hq, l_sum)
        tl.store(Out_O_ptr + pid_hq * HEAD_DIM + offs_d, o_sum)

    @triton.jit
    def _causal_conv1d_silu_step_kernel(
        X_ptr,
        State_ptr,
        W_ptr,
        B_ptr,
        Out_ptr,
        conv_dim,
        is_first,
        HAS_BIAS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        offs_d = (pid * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
        mask = offs_d < conv_dim
        row_off = pid_b * conv_dim

        x_raw = tl.load(X_ptr + row_off + offs_d, mask=mask, other=0.0)
        x_f = x_raw.to(tl.float32)

        st_base = State_ptr + (row_off + offs_d) * 3
        if is_first != 0:
            s0 = tl.zeros([BLOCK_D], dtype=tl.float32)
            s1 = tl.zeros([BLOCK_D], dtype=tl.float32)
            s2 = tl.zeros([BLOCK_D], dtype=tl.float32)
            z_raw = tl.zeros([BLOCK_D], dtype=X_ptr.dtype.element_ty)
            tl.store(st_base + 0, z_raw, mask=mask)
            tl.store(st_base + 1, z_raw, mask=mask)
            tl.store(st_base + 2, x_raw, mask=mask)
        else:
            s0_raw = tl.load(st_base + 0, mask=mask, other=0.0)
            s1_raw = tl.load(st_base + 1, mask=mask, other=0.0)
            s2_raw = tl.load(st_base + 2, mask=mask, other=0.0)
            s0 = s0_raw.to(tl.float32)
            s1 = s1_raw.to(tl.float32)
            s2 = s2_raw.to(tl.float32)
            tl.store(st_base + 0, s1_raw, mask=mask)
            tl.store(st_base + 1, s2_raw, mask=mask)
            tl.store(st_base + 2, x_raw, mask=mask)

        w_base = W_ptr + offs_d * 4
        w0 = tl.load(w_base + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3, mask=mask, other=0.0).to(tl.float32)

        acc = s0 * w0 + s1 * w1 + s2 * w2 + x_f * w3
        if HAS_BIAS:
            b_v = tl.load(B_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
            acc = acc + b_v

        acc_dt = acc.to(X_ptr.dtype.element_ty).to(tl.float32)
        out = (acc_dt * tl.sigmoid(acc_dt)).to(X_ptr.dtype.element_ty)
        tl.store(Out_ptr + row_off + offs_d, out, mask=mask)


def can_use_triton_paged_step_damage_1tok(
    u_hat: torch.Tensor,
    chunk_len: int,
    n_hist_pages: int,
) -> bool:
    return (
        HAS_TRITON
        and u_hat.is_cuda
        and not torch.is_grad_enabled()
        and chunk_len == 1
        and n_hist_pages > 0
        and u_hat.size(0) == 1
        and u_hat.size(-1) in (16, 32, 64, 128)
    )


@torch._dynamo.disable
def triton_paged_step_damage_1tok(
    u_hat: torch.Tensor,
    beta: torch.Tensor,
    kappa: torch.Tensor,
    slot_t: torch.Tensor,
    w_blocks: torch.Tensor,
    gamma_blocks: torch.Tensor,
    log_mass_blocks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy 1-token paged spherical-cap damage + survival log-mass read for CUDA decode."""
    _, h_kv, _, d_e = u_hat.shape
    p_len = int(slot_t.numel())
    dev = u_hat.device

    u_2d = u_hat.view(h_kv, d_e)
    b_1d = beta.view(h_kv)
    k_1d = kappa.view(h_kv)

    out_lm_start = torch.empty((p_len, h_kv), device=dev, dtype=torch.float32)
    out_dmg = torch.empty((1, h_kv, 1, p_len), device=dev, dtype=torch.float32)
    out_ell = torch.empty((1, h_kv, 1, p_len), device=dev, dtype=torch.float32)

    block_p = 64
    grid = (triton.cdiv(p_len, block_p), h_kv)
    _paged_step_damage_1tok_kernel[grid](
        u_2d,
        b_1d,
        k_1d,
        slot_t,
        w_blocks,
        gamma_blocks,
        log_mass_blocks,
        out_lm_start,
        out_dmg,
        out_ell,
        u_2d.stride(0),
        u_2d.stride(1),
        b_1d.stride(0),
        k_1d.stride(0),
        slot_t.stride(0),
        *w_blocks.stride(),
        *gamma_blocks.stride(),
        *log_mass_blocks.stride(),
        p_len,
        H_KV=h_kv,
        D_ERASE=d_e,
        BLOCK_P=block_p,
        num_warps=4,
    )
    return out_lm_start, out_dmg, out_ell


def can_use_triton_streaming_positions(
    clock_mode: str,
    active_log_mass: torch.Tensor,
    block_size: int,
    batch_size: int,
    n_act: int,
) -> bool:
    return (
        HAS_TRITON
        and active_log_mass.is_cuda
        and not torch.is_grad_enabled()
        and not active_log_mass.requires_grad
        and batch_size == 1
        and n_act > 0
        and active_log_mass.ndim == 2
        and clock_mode in ("intra_unit_survival_rope", "survival_rope", "soft_mass_rope")
        and block_size in (8, 16, 32)
    )


@torch._dynamo.disable
def triton_compute_streaming_positions(
    clock_mode: str,
    active_log_mass: torch.Tensor,
    block_size: int,
    tail_len: int,
    chunk_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-kernel CUDA streaming Partial Survival-Time RoPE position generator."""
    n_act, h_kv = active_log_mass.shape
    dev = active_log_mass.device
    pos_blocks = torch.empty((1, h_kv, n_act * block_size), device=dev, dtype=torch.float32)
    pos_tail = torch.empty((1, h_kv, tail_len), device=dev, dtype=torch.float32)
    pos_query = torch.empty((1, h_kv, chunk_len), device=dev, dtype=torch.float32)

    _streaming_positions_kernel[(h_kv,)](
        active_log_mass,
        pos_blocks,
        pos_tail,
        pos_query,
        active_log_mass.stride(0),
        active_log_mass.stride(1),
        int(n_act),
        float(n_act * block_size),
        int(tail_len),
        float(tail_len),
        int(chunk_len),
        BLK=int(block_size),
        BLOCK_P=512,
        INTRA_UNIT=(clock_mode != "soft_mass_rope"),
        num_warps=4,
    )
    return pos_blocks, pos_tail, pos_query


def can_use_triton_kv_gather(
    q: torch.Tensor,
    kv_dtype: str,
    head_dim: int,
    rotary_dim: int,
    block_size: int,
    attention_scaling: float,
) -> bool:
    return (
        HAS_TRITON
        and q.is_cuda
        and not torch.is_grad_enabled()
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and kv_dtype in ("bf16", "fp16", "fp32")
        and head_dim in (32, 64, 128, 256)
        and rotary_dim == head_dim // 4
        and block_size in (8, 16, 32)
        and attention_scaling == 1.0
    )


@torch._dynamo.disable
def triton_gather_partial_rope_kv(
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    slot_t: torch.Tensor,
    pos_tile: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    rotary_dim: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused paged KV gather + layout transpose + Partial Survival-Time RoPE for CUDA chunked prefill."""
    p_tile = int(slot_t.numel())
    _, h_kv, blk, head_dim = k_blocks.shape
    n_tok = p_tile * blk
    dev = k_blocks.device
    k_out = torch.empty((1, h_kv, n_tok, head_dim), dtype=out_dtype, device=dev)
    v_out = torch.empty((1, h_kv, n_tok, head_dim), dtype=out_dtype, device=dev)
    if p_tile == 0:
        return k_out, v_out

    q_dim = head_dim // 4
    rot_half = rotary_dim // 2
    _gather_partial_rope_kv_kernel[(p_tile, h_kv)](
        k_blocks,
        v_blocks,
        slot_t,
        pos_tile,
        inv_freq_f32,
        k_out,
        v_out,
        *k_blocks.stride(),
        *v_blocks.stride(),
        slot_t.stride(0),
        pos_tile.stride(1),
        pos_tile.stride(2),
        n_tok,
        BLK=blk,
        HEAD_DIM=head_dim,
        Q_DIM=q_dim,
        ROT_HALF=rot_half,
        num_warps=4,
    )
    return k_out, v_out


def can_use_triton_paged_flash_decode(
    q: torch.Tensor,
    kv_dtype: str,
    chunk_len: int,
    n_hist_pages: int,
    head_dim: int,
    rotary_dim: int,
    num_kv_groups: int,
    block_size: int,
    attention_scaling: float,
) -> bool:
    return (
        chunk_len == 1
        and n_hist_pages > 0
        and head_dim in (64, 128, 256)
        and block_size in (16, 32)
        and 1 <= num_kv_groups <= 16
        and can_use_triton_kv_gather(q, kv_dtype, head_dim, rotary_dim, block_size, attention_scaling)
    )


@torch._dynamo.disable
def triton_paged_ckv_flash_decode(
    q_rot: torch.Tensor,
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    slot_t: torch.Tensor,
    pos_blocks: torch.Tensor,
    hist_ell_traj: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    scaling: float,
    num_kv_heads: int,
    num_kv_groups: int,
    block_size: int,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy Split-KV CUDA Triton Flash-Decode with on-the-fly Partial Survival-Time RoPE & page log-mass bias."""
    n_pages = int(slot_t.numel())
    head_dim = q_rot.size(-1)
    h_q = num_kv_heads * num_kv_groups
    dev = q_rot.device

    if n_pages >= 512:
        num_splits = 64
    elif n_pages >= 128:
        num_splits = 32
    elif n_pages >= 32:
        num_splits = 16
    elif n_pages >= 8:
        num_splits = 4
    else:
        num_splits = 1

    pages_per_split = (n_pages + num_splits - 1) // num_splits
    q_c = q_rot if q_rot.is_contiguous() else q_rot.contiguous()
    ell_2d = hist_ell_traj.view(num_kv_heads, n_pages)
    q_dim = head_dim // 4
    rot_half = rotary_dim // 2

    if num_splits == 1:
        m_acc = torch.empty((1, h_q, 1, 1), dtype=torch.float32, device=dev)
        l_acc = torch.empty((1, h_q, 1, 1), dtype=torch.float32, device=dev)
        o_acc = torch.empty((1, h_q, 1, head_dim), dtype=torch.float32, device=dev)
        _paged_ckv_flash_decode_split_kernel[(1, num_kv_heads)](
            q_c,
            k_blocks,
            v_blocks,
            slot_t,
            pos_blocks,
            ell_2d,
            inv_freq_f32,
            m_acc,
            l_acc,
            o_acc,
            *k_blocks.stride(),
            *v_blocks.stride(),
            slot_t.stride(0),
            pos_blocks.stride(1),
            pos_blocks.stride(2),
            ell_2d.stride(0),
            ell_2d.stride(1),
            n_pages,
            pages_per_split,
            float(scaling),
            NUM_SPLITS=1,
            GQA_GROUP=num_kv_groups,
            BLK=block_size,
            HEAD_DIM=head_dim,
            Q_DIM=q_dim,
            ROT_HALF=rot_half,
            num_warps=4,
        )
        return m_acc, l_acc, o_acc

    split_m = torch.empty((h_q, num_splits), dtype=torch.float32, device=dev)
    split_l = torch.empty((h_q, num_splits), dtype=torch.float32, device=dev)
    split_o = torch.empty((h_q, num_splits, head_dim), dtype=torch.float32, device=dev)

    _paged_ckv_flash_decode_split_kernel[(num_splits, num_kv_heads)](
        q_c,
        k_blocks,
        v_blocks,
        slot_t,
        pos_blocks,
        ell_2d,
        inv_freq_f32,
        split_m,
        split_l,
        split_o,
        *k_blocks.stride(),
        *v_blocks.stride(),
        slot_t.stride(0),
        pos_blocks.stride(1),
        pos_blocks.stride(2),
        ell_2d.stride(0),
        ell_2d.stride(1),
        n_pages,
        pages_per_split,
        float(scaling),
        NUM_SPLITS=num_splits,
        GQA_GROUP=num_kv_groups,
        BLK=block_size,
        HEAD_DIM=head_dim,
        Q_DIM=q_dim,
        ROT_HALF=rot_half,
        num_warps=4,
    )

    m_acc = torch.empty((1, h_q, 1, 1), dtype=torch.float32, device=dev)
    l_acc = torch.empty((1, h_q, 1, 1), dtype=torch.float32, device=dev)
    o_acc = torch.empty((1, h_q, 1, head_dim), dtype=torch.float32, device=dev)

    _paged_ckv_flash_decode_reduce_kernel[(h_q,)](
        split_m,
        split_l,
        split_o,
        m_acc,
        l_acc,
        o_acc,
        NUM_SPLITS=num_splits,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return m_acc, l_acc, o_acc


def can_use_triton_causal_conv1d_step(
    qkv_1d: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
) -> bool:
    return (
        HAS_TRITON
        and qkv_1d.is_cuda
        and not torch.is_grad_enabled()
        and qkv_1d.ndim == 3
        and qkv_1d.size(0) >= 1
        and qkv_1d.size(1) == 1
        and qkv_1d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and conv_state.shape == (qkv_1d.size(0), qkv_1d.size(-1), 3)
        and conv_state.dtype == qkv_1d.dtype
        and conv_state.is_contiguous()
        and conv_w.shape == (qkv_1d.size(-1), 1, 4)
        and conv_w.dtype == qkv_1d.dtype
        and conv_w.is_contiguous()
    )


@torch._dynamo.disable
def triton_causal_conv1d_silu_step(
    qkv_1d: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    seen_tokens: int,
) -> torch.Tensor:
    """Fused in-place 4-tap depthwise causal conv1d + SiLU for 1-token GDN decode (batch_size >= 1)."""
    bsz = int(qkv_1d.size(0))
    conv_dim = int(qkv_1d.size(-1))
    x_c = qkv_1d if qkv_1d.is_contiguous() else qkv_1d.contiguous()
    out = torch.empty_like(x_c)
    has_bias = conv_b is not None
    b_arg = conv_b.contiguous() if (conv_b is not None and not conv_b.is_contiguous()) else (conv_b if conv_b is not None else x_c)
    block_d = 256
    _causal_conv1d_silu_step_kernel[(triton.cdiv(conv_dim, block_d), bsz)](
        x_c,
        conv_state,
        conv_w,
        b_arg,
        out,
        conv_dim,
        1 if seen_tokens == 0 else 0,
        HAS_BIAS=has_bias,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_1plw_fwd_kernel(
        X_ptr,
        W_ptr,
        Out_ptr,
        stride_xr,
        stride_or,
        dim,
        dim_f32,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < dim
        x_f = tl.load(X_ptr + row * stride_xr + offs, mask=mask, other=0.0).to(tl.float32)
        w_f = 1.0 + tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x_f * x_f, axis=0) / dim_f32 + eps)
        out = (x_f * rstd * w_f).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + row * stride_or + offs, out, mask=mask)

    @triton.jit
    def _add_rmsnorm_1plw_fwd_kernel(
        R_ptr,
        D_ptr,
        W_ptr,
        H_out_ptr,
        Norm_out_ptr,
        dim,
        dim_f32,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < dim
        base = row * dim + offs
        dt = H_out_ptr.dtype.element_ty
        r_v = tl.load(R_ptr + base, mask=mask, other=0.0).to(tl.float32)
        d_v = tl.load(D_ptr + base, mask=mask, other=0.0).to(tl.float32)
        h_dt = (r_v + d_v).to(dt)
        tl.store(H_out_ptr + base, h_dt, mask=mask)
        x_f = h_dt.to(tl.float32)
        w_f = 1.0 + tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x_f * x_f, axis=0) / dim_f32 + eps)
        norm_dt = (x_f * rstd * w_f).to(dt)
        tl.store(Norm_out_ptr + base, norm_dt, mask=mask)

    @triton.jit
    def _silu_and_mul_fwd_kernel(
        GU_ptr,
        Out_ptr,
        inter_dim,
        BLOCK_D: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        row = tl.program_id(1).to(tl.int64)
        offs = (pid_d * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
        mask = offs < inter_dim
        dt = Out_ptr.dtype.element_ty
        in_base = row * (2 * inter_dim)
        g_raw = tl.load(GU_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
        u_raw = tl.load(GU_ptr + in_base + inter_dim + offs, mask=mask, other=0.0)
        silu_g = (g_raw * tl.sigmoid(g_raw)).to(dt)
        out = (silu_g.to(tl.float32) * u_raw.to(tl.float32)).to(dt)
        tl.store(Out_ptr + row * inter_dim + offs, out, mask=mask)

    @triton.jit
    def _qk_rmsnorm_1plw_transpose_kernel(
        Q_in_ptr,
        K_in_ptr,
        QW_ptr,
        KW_ptr,
        Q_out_ptr,
        K_out_ptr,
        sq_b,
        sq_t,
        sq_h,
        sq_d,
        sk_b,
        sk_t,
        sk_h,
        sk_d,
        t_len,
        eps,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_h = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        b_idx = pid_bt // t_len
        t_idx = pid_bt % t_len
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        dim_f32 = float(HEAD_DIM)

        if pid_h < H_Q:
            x_f = tl.load(
                Q_in_ptr + b_idx * sq_b + t_idx * sq_t + pid_h * sq_h + offs_d * sq_d
            ).to(tl.float32)
            w_f = 1.0 + tl.load(QW_ptr + offs_d).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x_f * x_f, axis=0) / dim_f32 + eps)
            y = (x_f * rstd * w_f).to(Q_out_ptr.dtype.element_ty)
            out_off = ((b_idx * H_Q + pid_h) * t_len + t_idx) * HEAD_DIM
            tl.store(Q_out_ptr + out_off + offs_d, y)
        else:
            hk = pid_h - H_Q
            x_f = tl.load(
                K_in_ptr + b_idx * sk_b + t_idx * sk_t + hk * sk_h + offs_d * sk_d
            ).to(tl.float32)
            w_f = 1.0 + tl.load(KW_ptr + offs_d).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x_f * x_f, axis=0) / dim_f32 + eps)
            y = (x_f * rstd * w_f).to(K_out_ptr.dtype.element_ty)
            out_off = ((b_idx * H_KV + hk) * t_len + t_idx) * HEAD_DIM
            tl.store(K_out_ptr + out_off + offs_d, y)

    @triton.jit
    def _gdn_conv1d_silu_gates_step_kernel(
        Proj_ptr,
        State_ptr,
        W_ptr,
        B_ptr,
        NegA_ptr,
        DT_bias_ptr,
        Out_qkv_ptr,
        Out_beta_ptr,
        Out_g_ptr,
        total_dim,
        conv_dim,
        val_dim,
        num_v_heads,
        n_conv_blocks,
        is_first,
        HAS_BIAS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        in_row_off = pid_b * total_dim
        dt = Proj_ptr.dtype.element_ty

        if pid < n_conv_blocks:
            offs_d = (pid * BLOCK_D + tl.arange(0, BLOCK_D)).to(tl.int64)
            mask = offs_d < conv_dim
            x_raw = tl.load(Proj_ptr + in_row_off + offs_d, mask=mask, other=0.0)
            x_f = x_raw.to(tl.float32)

            st_base = State_ptr + (pid_b * conv_dim + offs_d) * 3
            if is_first != 0:
                s0 = tl.zeros([BLOCK_D], dtype=tl.float32)
                s1 = tl.zeros([BLOCK_D], dtype=tl.float32)
                s2 = tl.zeros([BLOCK_D], dtype=tl.float32)
                z_raw = tl.zeros([BLOCK_D], dtype=dt)
                tl.store(st_base + 0, z_raw, mask=mask)
                tl.store(st_base + 1, z_raw, mask=mask)
                tl.store(st_base + 2, x_raw, mask=mask)
            else:
                s0_raw = tl.load(st_base + 0, mask=mask, other=0.0)
                s1_raw = tl.load(st_base + 1, mask=mask, other=0.0)
                s2_raw = tl.load(st_base + 2, mask=mask, other=0.0)
                s0 = s0_raw.to(tl.float32)
                s1 = s1_raw.to(tl.float32)
                s2 = s2_raw.to(tl.float32)
                tl.store(st_base + 0, s1_raw, mask=mask)
                tl.store(st_base + 1, s2_raw, mask=mask)
                tl.store(st_base + 2, x_raw, mask=mask)

            w_base = W_ptr + offs_d * 4
            w0 = tl.load(w_base + 0, mask=mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_base + 1, mask=mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_base + 2, mask=mask, other=0.0).to(tl.float32)
            w3 = tl.load(w_base + 3, mask=mask, other=0.0).to(tl.float32)

            acc = s0 * w0 + s1 * w1 + s2 * w2 + x_f * w3
            if HAS_BIAS:
                b_v = tl.load(B_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
                acc = acc + b_v
            acc_dt = acc.to(dt).to(tl.float32)
            out_qkv = (acc_dt * tl.sigmoid(acc_dt)).to(dt)
            tl.store(Out_qkv_ptr + pid_b * conv_dim + offs_d, out_qkv, mask=mask)
        else:
            offs_h = tl.arange(0, BLOCK_H).to(tl.int64)
            mask_h = offs_h < num_v_heads
            b_off = in_row_off + conv_dim + val_dim
            b_raw = tl.load(Proj_ptr + b_off + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            beta_dt = tl.sigmoid(b_raw).to(dt)
            tl.store(Out_beta_ptr + pid_b * num_v_heads + offs_h, beta_dt, mask=mask_h)

            a_raw = tl.load(Proj_ptr + b_off + num_v_heads + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            dt_b = tl.load(DT_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            neg_a = tl.load(NegA_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            xa = a_raw + dt_b
            sp_a = tl.where(xa > 20.0, xa, tl.log(1.0 + tl.exp(xa)))
            tl.store(Out_g_ptr + pid_b * num_v_heads + offs_h, neg_a * sp_a, mask=mask_h)

    @triton.jit
    def _sidecar_post_fwd_kernel(
        Lin_ptr,
        WQB_ptr,
        WKB_ptr,
        EB_ptr,
        WB_ptr,
        SB_ptr,
        LES_ptr,
        TEB_ptr,
        TSB_ptr,
        EndMask_ptr,
        InMask_ptr,
        Out_U_ptr,
        Out_W_ptr,
        Out_Beta_ptr,
        Out_Gamma_ptr,
        t_len,
        total_dim,
        gamma_floor,
        beta_multiplier,
        H_KV: tl.constexpr,
        D_E: tl.constexpr,
        HAS_WQB: tl.constexpr,
        HAS_WKB: tl.constexpr,
        HAS_SALIENCE: tl.constexpr,
        USE_CARRIER: tl.constexpr,
        HAS_END_MASK: tl.constexpr,
        HAS_IN_MASK: tl.constexpr,
    ):
        h = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        b_idx = bt // t_len
        t_idx = bt % t_len
        offs_d = tl.arange(0, D_E).to(tl.int64)
        proj_dim = H_KV * D_E

        lin_base = Lin_ptr + bt * total_dim
        hd_off = h * D_E + offs_d
        raw_u = tl.load(lin_base + hd_off).to(tl.float32)
        raw_w = tl.load(lin_base + proj_dim + hd_off).to(tl.float32)
        if HAS_WQB:
            raw_u = raw_u + tl.load(WQB_ptr + hd_off).to(tl.float32)
        if HAS_WKB:
            raw_w = raw_w + tl.load(WKB_ptr + hd_off).to(tl.float32)

        b_val = tl.load(lin_base + 2 * proj_dim + h).to(tl.float32)
        g_val = tl.load(lin_base + 2 * proj_dim + H_KV + h).to(tl.float32)

        sal = 0.0
        if HAS_SALIENCE:
            s_val = tl.load(lin_base + 2 * proj_dim + 2 * H_KV + h).to(tl.float32) + tl.load(SB_ptr + h).to(tl.float32)
            sal = tl.where(s_val > 20.0, s_val, tl.log(1.0 + tl.exp(s_val)))

        em = 0.0
        if HAS_END_MASK:
            em = tl.where(tl.load(EndMask_ptr + bt).to(tl.int32) != 0, 1.0, 0.0)
        tm = 0.0
        if HAS_IN_MASK:
            tm = tl.where(tl.load(InMask_ptr + bt).to(tl.int32) != 0, 1.0, 0.0)

        eb = tl.load(EB_ptr + h).to(tl.float32)
        wb = tl.load(WB_ptr + h).to(tl.float32)
        scale = tl.minimum(tl.exp(tl.load(LES_ptr + h).to(tl.float32)), 50.0)
        te_bonus = tl.load(TEB_ptr + h).to(tl.float32)
        ts_boost = tl.load(TSB_ptr + h).to(tl.float32)
        sp_te = tl.where(te_bonus > 20.0, te_bonus, tl.log(1.0 + tl.exp(te_bonus)))
        sp_ts = tl.where(ts_boost > 20.0, ts_boost, tl.log(1.0 + tl.exp(ts_boost)))

        if USE_CARRIER:
            is_c = offs_d > 0
            u_c = tl.where(is_c, raw_u, 0.0)
            u_cn = tl.sqrt(tl.sum(u_c * u_c, axis=0))
            u_perp = tl.where(u_cn > 1e-12, u_c / tl.maximum(u_cn, 1e-12), 0.0)
            u_hat = tl.where(is_c, (1.0 - em) * u_perp, em)

            w_c = tl.where(is_c, raw_w, 0.0)
            w_cn = tl.sqrt(tl.sum(w_c * w_c, axis=0))
            w_perp = tl.where(w_cn > 1e-12, w_c / tl.maximum(w_cn, 1e-12), 0.0)
            if HAS_IN_MASK:
                span_alpha = tl.sigmoid(0.62 + ts_boost)
                w0 = tm * span_alpha
                w_rest_scale = 1.0 - tm + tm * tl.sqrt(tl.maximum(1.0 - span_alpha * span_alpha, 1e-8))
                w_dir = tl.where(is_c, w_rest_scale * w_perp, w0)
            else:
                w_dir = tl.where(is_c, w_perp, 0.0)

            if HAS_SALIENCE:
                out_w = sal * w_dir
            else:
                w_mag = tl.maximum(tl.sqrt(tl.sum(raw_w * raw_w, axis=0)), 1e-6)
                out_w = w_mag * w_dir

            beta_logit = b_val + eb
            sp_b = tl.where(beta_logit > 20.0, beta_logit, tl.log(1.0 + tl.exp(beta_logit)))
            base_beta = (scale * sp_b) * beta_multiplier
            if HAS_END_MASK:
                end_beta = (16.0 + scale * sp_te) * beta_multiplier
                beta_out = base_beta * (1.0 - em) + em * end_beta
            else:
                beta_out = base_beta

            gamma_logit = g_val + wb + tm * (1.0 + sp_ts)
        else:
            u_cn = tl.sqrt(tl.sum(raw_u * raw_u, axis=0))
            u_hat = tl.where(u_cn > 1e-12, raw_u / tl.maximum(u_cn, 1e-12), 0.0)
            if HAS_SALIENCE:
                w_cn = tl.sqrt(tl.sum(raw_w * raw_w, axis=0))
                w_dir = tl.where(w_cn > 1e-12, raw_w / tl.maximum(w_cn, 1e-12), 0.0)
                out_w = sal * w_dir
            else:
                out_w = raw_w

            beta_logit = b_val + eb + em * sp_te
            sp_b = tl.where(beta_logit > 20.0, beta_logit, tl.log(1.0 + tl.exp(beta_logit)))
            beta_out = (scale * sp_b) * beta_multiplier
            gamma_logit = g_val + wb + tm * sp_ts

        sig_g = tl.sigmoid(gamma_logit)
        if gamma_floor <= 0.0:
            gamma_out = sig_g
        else:
            gamma_out = tl.minimum(tl.maximum((sig_g - gamma_floor) / (1.0 - gamma_floor), 0.0), 1.0)

        bht_idx = (b_idx * H_KV + h) * t_len + t_idx
        vec_off = bht_idx * D_E + offs_d
        tl.store(Out_U_ptr + vec_off, u_hat)
        tl.store(Out_W_ptr + vec_off, out_w)
        tl.store(Out_Beta_ptr + bht_idx, beta_out)
        tl.store(Out_Gamma_ptr + bht_idx, gamma_out)

    @triton.jit
    def _paged_step_damage_inplace_1tok_kernel(
        U_ptr,
        Beta_ptr,
        Kappa_ptr,
        Slot_ptr,
        W_blocks_ptr,
        G_blocks_ptr,
        LM_blocks_ptr,
        Out_lm_start_ptr,
        Out_ell_ptr,
        stride_uh,
        stride_ud,
        stride_bh,
        stride_kh,
        stride_s,
        stride_ws,
        stride_wh,
        stride_wd,
        stride_gs,
        stride_gh,
        stride_lms,
        stride_lmh,
        P_len,
        H_KV: tl.constexpr,
        D_ERASE: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        h_idx = tl.program_id(1).to(tl.int64)
        offs_p = (pid_p * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
        mask_p = offs_p < P_len
        offs_d = tl.arange(0, D_ERASE).to(tl.int64)

        slots = tl.load(Slot_ptr + offs_p * stride_s, mask=mask_p, other=0).to(tl.int64)
        u_vec = tl.load(U_ptr + h_idx * stride_uh + offs_d * stride_ud).to(tl.float32)
        w_tile = tl.load(
            W_blocks_ptr + slots[:, None] * stride_ws + h_idx * stride_wh + offs_d[None, :] * stride_wd,
            mask=mask_p[:, None],
            other=0.0,
        ).to(tl.float32)
        sim = tl.sum(w_tile * u_vec[None, :], axis=1)
        kap = tl.load(Kappa_ptr + h_idx * stride_kh).to(tl.float32)
        denom = tl.maximum(1.0 - kap, 1e-4)
        hinge = tl.maximum(sim - kap, 0.0) / denom
        beta_v = tl.load(Beta_ptr + h_idx * stride_bh).to(tl.float32)
        gamma_v = tl.load(G_blocks_ptr + slots * stride_gs + h_idx * stride_gh, mask=mask_p, other=0.0).to(tl.float32)
        dmg = (hinge * hinge) * beta_v * gamma_v
        lm_ptrs = LM_blocks_ptr + slots * stride_lms + h_idx * stride_lmh
        lm_start = tl.load(lm_ptrs, mask=mask_p, other=0.0).to(tl.float32)
        ell = lm_start - dmg

        tl.store(Out_lm_start_ptr + offs_p * H_KV + h_idx, lm_start, mask=mask_p)
        tl.store(Out_ell_ptr + h_idx * P_len + offs_p, ell, mask=mask_p)
        tl.store(lm_ptrs, ell, mask=mask_p)

    @triton.jit
    def _streaming_positions_qrope_tail_1tok_kernel(
        LM_ptr,
        Pos_blocks_ptr,
        Q_in_ptr,
        K_new_ptr,
        V_new_ptr,
        W_new_ptr,
        G_new_ptr,
        Tail_K_ptr,
        Tail_V_ptr,
        Tail_W_ptr,
        Tail_G_ptr,
        InvFreq_ptr,
        Q_rot_ptr,
        K_tail_rot_ptr,
        stride_lmp,
        stride_lmh,
        n_act,
        n_act_tok_f32,
        tail_len,
        tail_len_f32,
        comb_len,
        GQA_GROUP: tl.constexpr,
        BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROT_HALF: tl.constexpr,
        D_E: tl.constexpr,
        BLOCK_P: tl.constexpr,
        INTRA_UNIT: tl.constexpr,
    ):
        h = tl.program_id(0).to(tl.int64)
        running_sum = tl.zeros((), dtype=tl.float32)
        running_max_shift = tl.full((), float("-inf"), dtype=tl.float32)
        offs_b = tl.arange(0, BLK).to(tl.float32)
        offs_bi = tl.arange(0, BLK).to(tl.int64)
        n_act_tok = (h * 0 + n_act) * BLK

        for p0 in range(0, n_act, BLOCK_P):
            offs_p = p0 + tl.arange(0, BLOCK_P)
            mask_p = offs_p < n_act
            offs_pi = offs_p.to(tl.int64)
            lm = tl.load(LM_ptr + offs_pi * stride_lmp + h * stride_lmh, mask=mask_p, other=-1e30).to(tl.float32)
            m = tl.where(mask_p, tl.exp(lm), 0.0)
            span = m * float(BLK)
            inc_sum = tl.cumsum(span, axis=0)
            page_start = running_sum + inc_sum - span
            running_sum = running_sum + tl.sum(span, axis=0)

            if INTRA_UNIT:
                p_idx = offs_p.to(tl.float32) * float(BLK)
                shift = tl.where(mask_p, page_start - p_idx, float("-inf"))
                tile_cmax = tl.associative_scan(shift, 0, _triton_fmax_combine)
                cmax = tl.maximum(running_max_shift, tile_cmax)
                running_max_shift = tl.maximum(running_max_shift, tl.max(shift, axis=0))
                mono_start = cmax + p_idx
                pos_tile = mono_start[:, None] + offs_b[None, :]
            else:
                pos_tile = page_start[:, None] + m[:, None] * offs_b[None, :]

            tl.store(
                Pos_blocks_ptr + h * n_act_tok + offs_pi[:, None] * BLK + offs_bi[None, :],
                pos_tile,
                mask=mask_p[:, None],
            )

        if n_act > 0 and INTRA_UNIT:
            total_hist_span = tl.maximum(running_sum, running_max_shift + n_act_tok_f32)
        else:
            total_hist_span = running_sum

        # 1. Append new 1-token K, V, W_raw, Gamma into tail buffers at `tail_len`
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        offs_de = tl.arange(0, D_E).to(tl.int64)
        t_slot = tl.zeros((), dtype=tl.int64) + tail_len
        tk_dt = Tail_K_ptr.dtype.element_ty

        kn_vec = tl.load(K_new_ptr + h * HEAD_DIM + offs_d).to(tk_dt)
        vn_vec = tl.load(V_new_ptr + h * HEAD_DIM + offs_d).to(tk_dt)
        wn_vec = tl.load(W_new_ptr + h * D_E + offs_de).to(tl.float32)
        gn_val = tl.load(G_new_ptr + h).to(tl.float32)

        tl.store(Tail_K_ptr + (h * BLK + t_slot) * HEAD_DIM + offs_d, kn_vec)
        tl.store(Tail_V_ptr + (h * BLK + t_slot) * HEAD_DIM + offs_d, vn_vec)
        tl.store(Tail_W_ptr + (h * BLK + t_slot) * D_E + offs_de, wn_vec)
        tl.store(Tail_G_ptr + h * BLK + t_slot, gn_val)

        # 2. Partial-RoPE on Q heads belonging to KV head h at `q_pos = total_hist_span + tail_len`
        offs_rh = tl.arange(0, ROT_HALF).to(tl.int64)
        inv_f = tl.load(InvFreq_ptr + offs_rh).to(tl.float32)
        q_pos = total_hist_span + tail_len_f32
        q_ang = q_pos * inv_f
        q_cs = tl.cos(q_ang)
        q_sn = tl.sin(q_ang)
        q_dt = Q_rot_ptr.dtype.element_ty
        mask_pass = offs_d >= (2 * ROT_HALF)

        for g in tl.static_range(0, GQA_GROUP):
            qh = h * GQA_GROUP + g
            q_base = Q_in_ptr + qh * HEAD_DIM
            qr_base = Q_rot_ptr + qh * HEAD_DIM
            q_pass = tl.load(q_base + offs_d, mask=mask_pass, other=0.0)
            q1 = tl.load(q_base + offs_rh).to(tl.float32)
            q2 = tl.load(q_base + ROT_HALF + offs_rh).to(tl.float32)
            tl.store(qr_base + offs_d, q_pass.to(q_dt), mask=mask_pass)
            tl.store(qr_base + offs_rh, (q1 * q_cs - q2 * q_sn).to(q_dt))
            tl.store(qr_base + ROT_HALF + offs_rh, (q2 * q_cs + q1 * q_sn).to(q_dt))

        # 3. Partial-RoPE on all `comb_len = tail_len + 1` tail keys (using kn_vec directly for t == tail_len)
        mask_t = offs_bi < comb_len
        is_new_row = offs_bi == t_slot
        tk_row_base = Tail_K_ptr + (h * BLK + offs_bi[:, None]) * HEAD_DIM
        k_tail_pass = tl.load(
            tk_row_base + offs_d[None, :],
            mask=mask_t[:, None] & (~is_new_row[:, None]) & mask_pass[None, :],
            other=0.0,
        )
        k_tail_pass = tl.where(is_new_row[:, None], kn_vec[None, :], k_tail_pass)

        k1_old = tl.load(tk_row_base + offs_rh[None, :], mask=mask_t[:, None] & (~is_new_row[:, None]), other=0.0).to(tl.float32)
        k2_old = tl.load(tk_row_base + (ROT_HALF + offs_rh)[None, :], mask=mask_t[:, None] & (~is_new_row[:, None]), other=0.0).to(tl.float32)
        kn1 = tl.load(K_new_ptr + h * HEAD_DIM + offs_rh).to(tl.float32)
        kn2 = tl.load(K_new_ptr + h * HEAD_DIM + ROT_HALF + offs_rh).to(tl.float32)
        kt1 = tl.where(is_new_row[:, None], kn1[None, :], k1_old)
        kt2 = tl.where(is_new_row[:, None], kn2[None, :], k2_old)

        t_pos = total_hist_span + offs_b
        t_ang = t_pos[:, None] * inv_f[None, :]
        t_cs = tl.cos(t_ang)
        t_sn = tl.sin(t_ang)
        ktr_base = K_tail_rot_ptr + (h * BLK + offs_bi[:, None]) * HEAD_DIM
        tl.store(ktr_base + offs_d[None, :], k_tail_pass.to(q_dt), mask=mask_t[:, None] & mask_pass[None, :])
        tl.store(ktr_base + offs_rh[None, :], (kt1 * t_cs - kt2 * t_sn).to(q_dt), mask=mask_t[:, None])
        tl.store(ktr_base + (ROT_HALF + offs_rh)[None, :], (kt2 * t_cs + kt1 * t_sn).to(q_dt), mask=mask_t[:, None])

    @triton.jit
    def _paged_ckv_flash_decode_tail_gate_reduce_kernel(
        Split_M_ptr,
        Split_L_ptr,
        Split_O_ptr,
        Q_rot_ptr,
        K_tail_rot_ptr,
        Tail_V_ptr,
        Gate_ptr,
        Out_ptr,
        comb_len,
        scale,
        NUM_SPLITS: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_HIST: tl.constexpr,
    ):
        pid_hq = tl.program_id(0).to(tl.int64)
        h_kv = pid_hq // GQA_GROUP
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

        if HAS_HIST:
            offs_s = tl.arange(0, NUM_SPLITS).to(tl.int64)
            sm = tl.load(Split_M_ptr + pid_hq * NUM_SPLITS + offs_s).to(tl.float32)
            sl = tl.load(Split_L_ptr + pid_hq * NUM_SPLITS + offs_s).to(tl.float32)
            m_acc = tl.max(sm, axis=0)
            m_safe0 = tl.where(m_acc == float("-inf"), 0.0, m_acc)
            scales = tl.where(sm > float("-inf"), tl.exp(sm - m_safe0), 0.0)
            l_acc = tl.sum(sl * scales, axis=0)
            so = tl.load(
                Split_O_ptr + (pid_hq * NUM_SPLITS + offs_s[:, None]) * HEAD_DIM + offs_d[None, :]
            ).to(tl.float32)
            o_acc = tl.sum(scales[:, None] * so, axis=0)
        else:
            m_acc = tl.full((), float("-inf"), dtype=tl.float32)
            l_acc = tl.zeros((), dtype=tl.float32)
            o_acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        offs_t = tl.arange(0, BLK).to(tl.int64)
        mask_t = offs_t < comb_len
        q_vec = tl.load(Q_rot_ptr + pid_hq * HEAD_DIM + offs_d).to(tl.float32)
        kt = tl.load(
            K_tail_rot_ptr + (h_kv * BLK + offs_t[:, None]) * HEAD_DIM + offs_d[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)
        t_scores = tl.where(mask_t, tl.sum(kt * q_vec[None, :], axis=1) * scale, float("-inf"))

        t_max = tl.max(t_scores, axis=0)
        m_new = tl.maximum(m_acc, t_max)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_safe))
        probs = tl.where(t_scores > float("-inf"), tl.exp(t_scores - m_safe), 0.0)
        l_tot = l_acc * alpha + tl.sum(probs, axis=0)

        vt = tl.load(
            Tail_V_ptr + (h_kv * BLK + offs_t[:, None]) * HEAD_DIM + offs_d[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)
        o_tot = o_acc * alpha + tl.sum(probs[:, None] * vt, axis=0)

        out_dt = Out_ptr.dtype.element_ty
        attn_dt = (o_tot / tl.maximum(l_tot, 1e-12)).to(out_dt)
        gate_f = tl.load(Gate_ptr + pid_hq * HEAD_DIM + offs_d).to(tl.float32)
        sig_dt = tl.sigmoid(gate_f).to(out_dt)
        gated = (attn_dt.to(tl.float32) * sig_dt.to(tl.float32)).to(out_dt)
        tl.store(Out_ptr + pid_hq * HEAD_DIM + offs_d, gated)

    @triton.jit
    def _aggregate_single_tail_page_kernel(
        Tail_W_ptr,
        Tail_G_ptr,
        Out_W_ptr,
        Out_G_ptr,
        BLK: tl.constexpr,
        D_E: tl.constexpr,
    ):
        h = tl.program_id(0).to(tl.int64)
        offs_b = tl.arange(0, BLK).to(tl.int64)
        offs_d = tl.arange(0, D_E).to(tl.int64)
        w_tile = tl.load(Tail_W_ptr + (h * BLK + offs_b[:, None]) * D_E + offs_d[None, :]).to(tl.float32)
        w_sum = tl.sum(w_tile, axis=0)
        w_norm = tl.maximum(tl.sqrt(tl.sum(w_sum * w_sum, axis=0)), 1e-6)
        w_hat = w_sum / w_norm
        g_vec = tl.load(Tail_G_ptr + h * BLK + offs_b).to(tl.float32)
        g_mean = tl.sum(g_vec, axis=0) / float(BLK)
        tl.store(Out_W_ptr + h * D_E + offs_d, w_hat)
        tl.store(Out_G_ptr + h, g_mean)


def can_use_triton_rmsnorm(x: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and x.is_cuda
        and not torch.is_grad_enabled()
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.ndim >= 2
        and 1 <= x.size(-1) <= 8192
    )


@torch._dynamo.disable
def triton_rmsnorm_1plw(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dim = int(x.size(-1))
    x_2d = x.reshape(-1, dim)
    if not x_2d.is_contiguous() and x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    n_rows = int(x_2d.size(0))
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    out_2d = out.reshape(n_rows, dim)
    block_d = triton.next_power_of_2(dim)
    warps = 8 if block_d >= 2048 else 4
    _rmsnorm_1plw_fwd_kernel[(n_rows,)](
        x_2d,
        weight,
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        dim,
        float(dim),
        float(eps),
        BLOCK_D=block_d,
        num_warps=warps,
    )
    return out


@torch._dynamo.disable
def triton_fused_add_rmsnorm_1plw(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dim = int(residual.size(-1))
    r_c = residual if residual.is_contiguous() else residual.contiguous()
    d_c = delta if delta.is_contiguous() else delta.contiguous()
    n_rows = int(r_c.numel() // dim)
    h_out = torch.empty_like(r_c)
    norm_out = torch.empty_like(r_c)
    block_d = triton.next_power_of_2(dim)
    warps = 8 if block_d >= 2048 else 4
    _add_rmsnorm_1plw_fwd_kernel[(n_rows,)](
        r_c,
        d_c,
        weight,
        h_out,
        norm_out,
        dim,
        float(dim),
        float(eps),
        BLOCK_D=block_d,
        num_warps=warps,
    )
    return h_out, norm_out


@torch._dynamo.disable
def triton_silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    gu_c = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    inter_dim = int(gu_c.size(-1) // 2)
    out_shape = (*gu_c.shape[:-1], inter_dim)
    n_rows = int(gu_c.numel() // (2 * inter_dim))
    out = torch.empty(out_shape, dtype=gu_c.dtype, device=gu_c.device)
    block_d = 256
    _silu_and_mul_fwd_kernel[(triton.cdiv(inter_dim, block_d), n_rows)](
        gu_c,
        out,
        inter_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def can_use_triton_qk_rmsnorm(q_raw: torch.Tensor, k_raw: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and q_raw.is_cuda
        and not torch.is_grad_enabled()
        and q_raw.ndim == 4
        and k_raw.ndim == 4
        and q_raw.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and k_raw.dtype == q_raw.dtype
        and q_raw.size(-1) in (32, 64, 128, 256)
        and k_raw.size(-1) == q_raw.size(-1)
    )


@torch._dynamo.disable
def triton_qk_rmsnorm_1plw_transpose(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_len, h_q, head_dim = q_raw.shape
    h_kv = int(k_raw.size(2))
    q_out = torch.empty((bsz, h_q, t_len, head_dim), dtype=q_raw.dtype, device=q_raw.device)
    k_out = torch.empty((bsz, h_kv, t_len, head_dim), dtype=k_raw.dtype, device=k_raw.device)
    _qk_rmsnorm_1plw_transpose_kernel[(h_q + h_kv, bsz * t_len)](
        q_raw,
        k_raw,
        q_weight,
        k_weight,
        q_out,
        k_out,
        *q_raw.stride(),
        *k_raw.stride(),
        t_len,
        float(eps),
        H_Q=h_q,
        H_KV=h_kv,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return q_out, k_out


def can_use_triton_gdn_fused_step(
    proj_all: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_dim: int,
    num_v_heads: int,
) -> bool:
    return (
        HAS_TRITON
        and proj_all.is_cuda
        and not torch.is_grad_enabled()
        and proj_all.ndim == 3
        and proj_all.size(0) >= 1
        and proj_all.size(1) == 1
        and proj_all.is_contiguous()
        and proj_all.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and conv_state.shape == (proj_all.size(0), conv_dim, 3)
        and conv_state.dtype == proj_all.dtype
        and conv_state.is_contiguous()
        and conv_w.shape == (conv_dim, 1, 4)
        and conv_w.dtype == proj_all.dtype
        and conv_w.is_contiguous()
        and 1 <= num_v_heads <= 256
    )


@torch._dynamo.disable
def triton_gdn_conv1d_silu_gates_step(
    proj_all: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    neg_a_exp: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_dim: int,
    val_dim: int,
    num_v_heads: int,
    seen_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = int(proj_all.size(0))
    total_dim = int(proj_all.size(-1))
    dev = proj_all.device
    out_qkv = torch.empty((bsz, 1, conv_dim), dtype=proj_all.dtype, device=dev)
    out_beta = torch.empty((bsz, 1, num_v_heads), dtype=proj_all.dtype, device=dev)
    out_g = torch.empty((bsz, 1, num_v_heads), dtype=torch.float32, device=dev)
    has_bias = conv_b is not None
    b_arg = conv_b.contiguous() if (conv_b is not None and not conv_b.is_contiguous()) else (conv_b if conv_b is not None else proj_all)
    block_d = 256
    block_h = max(16, triton.next_power_of_2(num_v_heads))
    n_conv_blocks = triton.cdiv(conv_dim, block_d)
    _gdn_conv1d_silu_gates_step_kernel[(n_conv_blocks + 1, bsz)](
        proj_all,
        conv_state,
        conv_w,
        b_arg,
        neg_a_exp,
        dt_bias,
        out_qkv,
        out_beta,
        out_g,
        total_dim,
        conv_dim,
        val_dim,
        num_v_heads,
        n_conv_blocks,
        1 if seen_tokens == 0 else 0,
        HAS_BIAS=has_bias,
        BLOCK_D=block_d,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out_qkv, out_beta, out_g


def can_use_triton_sidecar_post(lin_out: torch.Tensor, erase_dim: int) -> bool:
    return (
        HAS_TRITON
        and lin_out.is_cuda
        and not torch.is_grad_enabled()
        and lin_out.ndim == 3
        and lin_out.size(0) >= 1
        and lin_out.size(1) >= 1
        and lin_out.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and erase_dim in (16, 32, 64, 128)
    )


@torch._dynamo.disable
def triton_sidecar_post_fwd(
    lin_out: torch.Tensor,
    wq_b: torch.Tensor | None,
    wk_b: torch.Tensor | None,
    erase_bias: torch.Tensor,
    write_bias: torch.Tensor,
    salience_bias: torch.Tensor | None,
    log_erase_scale: torch.Tensor,
    think_end_beta_bonus: torch.Tensor,
    think_span_gamma_boost: torch.Tensor,
    think_end_mask: torch.Tensor | None,
    in_think_mask: torch.Tensor | None,
    *,
    num_kv_heads: int,
    erase_dim: int,
    has_salience: bool,
    use_think_carrier: bool,
    gamma_floor: float,
    beta_multiplier: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_len, total_dim = lin_out.shape
    dev = lin_out.device
    lin_c = lin_out if lin_out.is_contiguous() else lin_out.contiguous()
    out_u = torch.empty((bsz, num_kv_heads, t_len, erase_dim), dtype=torch.float32, device=dev)
    out_w = torch.empty((bsz, num_kv_heads, t_len, erase_dim), dtype=torch.float32, device=dev)
    out_beta = torch.empty((bsz, num_kv_heads, t_len), dtype=torch.float32, device=dev)
    out_gamma = torch.empty((bsz, num_kv_heads, t_len), dtype=torch.float32, device=dev)

    has_wqb = wq_b is not None
    has_wkb = wk_b is not None
    has_end = think_end_mask is not None
    has_in = in_think_mask is not None
    dummy_f = erase_bias
    end_c = think_end_mask.contiguous() if think_end_mask is not None else dummy_f
    in_c = in_think_mask.contiguous() if in_think_mask is not None else dummy_f

    _sidecar_post_fwd_kernel[(num_kv_heads, bsz * t_len)](
        lin_c,
        wq_b if wq_b is not None else dummy_f,
        wk_b if wk_b is not None else dummy_f,
        erase_bias.view(-1),
        write_bias.view(-1),
        salience_bias.view(-1) if salience_bias is not None else dummy_f,
        log_erase_scale.view(-1),
        think_end_beta_bonus.view(-1),
        think_span_gamma_boost.view(-1),
        end_c,
        in_c,
        out_u,
        out_w,
        out_beta,
        out_gamma,
        t_len,
        total_dim,
        float(gamma_floor),
        float(beta_multiplier),
        H_KV=num_kv_heads,
        D_E=erase_dim,
        HAS_WQB=has_wqb,
        HAS_WKB=has_wkb,
        HAS_SALIENCE=bool(has_salience and salience_bias is not None),
        USE_CARRIER=bool(use_think_carrier and erase_dim >= 4),
        HAS_END_MASK=has_end,
        HAS_IN_MASK=has_in,
        num_warps=4,
    )
    return out_u, out_w, out_beta, out_gamma


def can_use_triton_fused_1tok_decode(
    q: torch.Tensor,
    kv_dtype: str,
    clock_mode: str,
    chunk_len: int,
    head_dim: int,
    rotary_dim: int,
    num_kv_groups: int,
    block_size: int,
    erase_dim: int,
    attention_scaling: float,
    gate_flat: torch.Tensor | None,
) -> bool:
    return (
        HAS_TRITON
        and q.is_cuda
        and not torch.is_grad_enabled()
        and gate_flat is not None
        and chunk_len == 1
        and q.size(0) == 1
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and kv_dtype in ("bf16", "fp16", "fp32")
        and clock_mode in ("intra_unit_survival_rope", "survival_rope", "soft_mass_rope")
        and head_dim in (64, 128, 256)
        and rotary_dim == head_dim // 4
        and block_size in (16, 32)
        and erase_dim in (16, 32, 64, 128)
        and 1 <= num_kv_groups <= 16
        and attention_scaling == 1.0
    )


@torch._dynamo.disable
def triton_paged_step_damage_inplace_1tok(
    u_hat: torch.Tensor,
    beta: torch.Tensor,
    kappa: torch.Tensor,
    slot_t: torch.Tensor,
    w_blocks: torch.Tensor,
    gamma_blocks: torch.Tensor,
    log_mass_blocks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy 1-token paged spherical-cap damage with in-place `log_mass_blocks` update."""
    _, h_kv, _, d_e = u_hat.shape
    p_len = int(slot_t.numel())
    dev = u_hat.device

    u_2d = u_hat.view(h_kv, d_e)
    b_1d = beta.view(h_kv)
    k_1d = kappa.view(h_kv)

    out_lm_start = torch.empty((p_len, h_kv), device=dev, dtype=torch.float32)
    out_ell = torch.empty((1, h_kv, 1, p_len), device=dev, dtype=torch.float32)

    block_p = 64
    grid = (triton.cdiv(p_len, block_p), h_kv)
    _paged_step_damage_inplace_1tok_kernel[grid](
        u_2d,
        b_1d,
        k_1d,
        slot_t,
        w_blocks,
        gamma_blocks,
        log_mass_blocks,
        out_lm_start,
        out_ell,
        u_2d.stride(0),
        u_2d.stride(1),
        b_1d.stride(0),
        k_1d.stride(0),
        slot_t.stride(0),
        *w_blocks.stride(),
        *gamma_blocks.stride(),
        *log_mass_blocks.stride(),
        p_len,
        H_KV=h_kv,
        D_ERASE=d_e,
        BLOCK_P=block_p,
        num_warps=4,
    )
    return out_lm_start, out_ell


@torch._dynamo.disable
def triton_fused_1tok_ckv_decode(
    *,
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    u_hat: torch.Tensor,
    w_raw: torch.Tensor,
    beta: torch.Tensor,
    gamma_tok: torch.Tensor,
    kappa: torch.Tensor,
    gate_flat: torch.Tensor,
    slot_t: torch.Tensor,
    k_blocks: torch.Tensor,
    v_blocks: torch.Tensor,
    w_blocks: torch.Tensor,
    gamma_blocks: torch.Tensor,
    log_mass_blocks: torch.Tensor,
    tail_k: torch.Tensor,
    tail_v: torch.Tensor,
    tail_w_raw: torch.Tensor,
    tail_gamma: torch.Tensor,
    tail_len: int,
    inv_freq_f32: torch.Tensor,
    clock_mode: str,
    scaling: float,
    num_kv_heads: int,
    num_kv_groups: int,
    block_size: int,
    rotary_dim: int,
    out_dtype: torch.dtype,
    skip_erasure: bool = False,
) -> torch.Tensor:
    """End-to-end fused 1-token CUDA decode:
    1) In-place paged spherical-cap damage (when n_pages > 0)
    2) Streaming survival positions + in-place tail append + Q & tail-K Partial-RoPE
    3) Split-KV Paged Flash-Decode + tail online-softmax merge + output sigmoid gate -> [1, 1, H_q * D]
    """
    n_pages = int(slot_t.numel())
    head_dim = int(q.size(-1))
    d_e = int(w_raw.size(-1))
    h_q = num_kv_heads * num_kv_groups
    comb_len = tail_len + 1
    dev = q.device

    if n_pages > 0 and not skip_erasure:
        lm_start, hist_ell = triton_paged_step_damage_inplace_1tok(
            u_hat=u_hat,
            beta=beta,
            kappa=kappa,
            slot_t=slot_t,
            w_blocks=w_blocks,
            gamma_blocks=gamma_blocks,
            log_mass_blocks=log_mass_blocks,
        )
    elif n_pages > 0:
        lm_start = torch.zeros((n_pages, num_kv_heads), device=dev, dtype=torch.float32)
        hist_ell = torch.zeros((1, num_kv_heads, 1, n_pages), device=dev, dtype=torch.float32)
    else:
        lm_start = torch.empty((0, num_kv_heads), device=dev, dtype=torch.float32)
        hist_ell = lm_start

    pos_blocks = torch.empty((1, num_kv_heads, n_pages * block_size), device=dev, dtype=torch.float32)
    q_c = q if q.is_contiguous() else q.contiguous()
    kn_c = k_new if k_new.is_contiguous() else k_new.contiguous()
    vn_c = v_new if v_new.is_contiguous() else v_new.contiguous()
    wn_c = w_raw if w_raw.is_contiguous() else w_raw.contiguous()
    gn_c = gamma_tok if gamma_tok.is_contiguous() else gamma_tok.contiguous()

    q_rot = torch.empty((1, h_q, 1, head_dim), dtype=q.dtype, device=dev)
    k_tail_rot = torch.empty((num_kv_heads, block_size, head_dim), dtype=q.dtype, device=dev)

    _streaming_positions_qrope_tail_1tok_kernel[(num_kv_heads,)](
        lm_start,
        pos_blocks,
        q_c,
        kn_c,
        vn_c,
        wn_c,
        gn_c,
        tail_k,
        tail_v,
        tail_w_raw,
        tail_gamma,
        inv_freq_f32,
        q_rot,
        k_tail_rot,
        lm_start.stride(0) if n_pages > 0 else num_kv_heads,
        lm_start.stride(1) if n_pages > 0 else 1,
        n_pages,
        float(n_pages * block_size),
        int(tail_len),
        float(tail_len),
        int(comb_len),
        GQA_GROUP=num_kv_groups,
        BLK=block_size,
        HEAD_DIM=head_dim,
        ROT_HALF=rotary_dim // 2,
        D_E=d_e,
        BLOCK_P=512,
        INTRA_UNIT=(clock_mode != "soft_mass_rope"),
        num_warps=4,
    )

    gate_c = gate_flat if gate_flat.is_contiguous() else gate_flat.contiguous()
    gated_out = torch.empty((1, 1, h_q * head_dim), dtype=out_dtype, device=dev)

    if n_pages > 0:
        if n_pages >= 512:
            num_splits = 64
        elif n_pages >= 128:
            num_splits = 32
        elif n_pages >= 32:
            num_splits = 16
        elif n_pages >= 8:
            num_splits = 4
        else:
            num_splits = 1

        pages_per_split = (n_pages + num_splits - 1) // num_splits
        ell_2d = hist_ell.view(num_kv_heads, n_pages)
        split_m = torch.empty((h_q, num_splits), dtype=torch.float32, device=dev)
        split_l = torch.empty((h_q, num_splits), dtype=torch.float32, device=dev)
        split_o = torch.empty((h_q, num_splits, head_dim), dtype=torch.float32, device=dev)

        _paged_ckv_flash_decode_split_kernel[(num_splits, num_kv_heads)](
            q_rot,
            k_blocks,
            v_blocks,
            slot_t,
            pos_blocks,
            ell_2d,
            inv_freq_f32,
            split_m,
            split_l,
            split_o,
            *k_blocks.stride(),
            *v_blocks.stride(),
            slot_t.stride(0),
            pos_blocks.stride(1),
            pos_blocks.stride(2),
            ell_2d.stride(0),
            ell_2d.stride(1),
            n_pages,
            pages_per_split,
            float(scaling),
            NUM_SPLITS=num_splits,
            GQA_GROUP=num_kv_groups,
            BLK=block_size,
            HEAD_DIM=head_dim,
            Q_DIM=head_dim // 4,
            ROT_HALF=rotary_dim // 2,
            num_warps=4,
        )
        _paged_ckv_flash_decode_tail_gate_reduce_kernel[(h_q,)](
            split_m,
            split_l,
            split_o,
            q_rot,
            k_tail_rot,
            tail_v,
            gate_c,
            gated_out,
            comb_len,
            float(scaling),
            NUM_SPLITS=num_splits,
            GQA_GROUP=num_kv_groups,
            BLK=block_size,
            HEAD_DIM=head_dim,
            HAS_HIST=True,
            num_warps=4,
        )
    else:
        dummy_f = pos_blocks
        _paged_ckv_flash_decode_tail_gate_reduce_kernel[(h_q,)](
            dummy_f,
            dummy_f,
            dummy_f,
            q_rot,
            k_tail_rot,
            tail_v,
            gate_c,
            gated_out,
            comb_len,
            float(scaling),
            NUM_SPLITS=1,
            GQA_GROUP=num_kv_groups,
            BLK=block_size,
            HEAD_DIM=head_dim,
            HAS_HIST=False,
            num_warps=4,
        )

    return gated_out


@torch._dynamo.disable
def triton_aggregate_single_tail_page(
    tail_w_raw: torch.Tensor,
    tail_gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_kv, blk, d_e = tail_w_raw.shape
    dev = tail_w_raw.device
    out_w = torch.empty((h_kv, d_e), dtype=torch.float32, device=dev)
    out_g = torch.empty((h_kv,), dtype=torch.float32, device=dev)
    _aggregate_single_tail_page_kernel[(h_kv,)](
        tail_w_raw,
        tail_gamma,
        out_w,
        out_g,
        BLK=blk,
        D_E=d_e,
        num_warps=2,
    )
    return out_w, out_g
