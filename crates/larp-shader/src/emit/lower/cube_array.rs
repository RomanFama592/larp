//! Cube image sites that view a `TextureCubeArray`: ported from Darner's
//! `emit/lower/cube_array.rs` (the analysis only; its tests use Darner's test helpers).

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::resource::{Address, Resources, Role, Site, Source};

/// Cube image sites (`dim` 3) that view a `TextureCubeArray` rather than a
/// `TextureCube`. GFX10 MIMG has no array bit for cubes: the compiler encodes
/// the face operand as `8 * slice + face`, and only `TextureCubeArray` reads
/// channel 2 (the face count) of `image_get_resinfo`. Any cube site sharing a
/// descriptor with an array site takes the array kind as well.
pub(super) fn cube_arrays(p: &Program, res: &Resources) -> HashSet<Site> {
    let mut defs = HashMap::new();
    let mut phis = HashMap::new();
    let mut live = HashSet::new();
    for b in &p.blocks {
        for phi in &b.phis {
            phis.insert(phi.value, phi.args.as_slice());
        }
        for inst in &b.insts {
            for &(_, r) in &inst.reads {
                live.insert(r);
            }
            for &(_, w) in &inst.writes {
                defs.insert(w, inst);
            }
        }
    }
    let mut work: Vec<Value> = live.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(args) = phis.get(&v) {
            for &a in *args {
                if phis.contains_key(&a) && live.insert(a) {
                    work.push(a);
                }
            }
        }
    }

    struct Ctx<'a> {
        defs: HashMap<Value, &'a Inst>,
        phis: HashMap<Value, &'a [Value]>,
    }
    impl Ctx<'_> {
        fn reg_val(inst: &Inst, op: &Operand) -> Option<Value> {
            match *op {
                Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
                _ => None,
            }
        }

        fn op_bits(&self, inst: &Inst, op: &Operand, depth: u8) -> Option<u32> {
            match *op {
                Operand::Literal(x) => Some(x),
                Operand::Const(c) => crate::resource::inline(c),
                Operand::Scalar { code: NULL, .. } => Some(0),
                _ => self.val_bits(Self::reg_val(inst, op)?, depth),
            }
        }

        fn val_bits(&self, v: Value, depth: u8) -> Option<u32> {
            if depth >= 16 {
                return None;
            }
            if let Some(args) = self.phis.get(&v) {
                let mut it = args
                    .iter()
                    .copied()
                    .filter(|&a| a != v)
                    .map(|a| self.val_bits(a, depth + 1));
                let first = it.next()??;
                return it.all(|x| x == Some(first)).then_some(first);
            }
            let inst = *self.defs.get(&v)?;
            match (&inst.fields, inst.name()) {
                (Fields::Sop { imm: Some(imm), .. }, "s_movk_i32") => {
                    Some(i32::from(*imm as i16) as u32)
                }
                (Fields::Sop { src, .. }, "s_mov_b32") => {
                    self.op_bits(inst, src.first()?, depth + 1)
                }
                (Fields::Valu(vf), "v_mov_b32")
                    if vf.sdwa.is_none() && vf.dpp.is_none() && !vf.clamp && vf.omod == 0 =>
                {
                    let mut x = self.op_bits(inst, vf.src.first()?, depth + 1)?;
                    if vf.abs & 1 != 0 {
                        x &= 0x7FFF_FFFF;
                    }
                    if vf.neg & 1 != 0 {
                        x ^= 0x8000_0000;
                    }
                    Some(x)
                }
                _ => None,
            }
        }

        fn fsrc_const(&self, inst: &Inst, k: usize) -> Option<f32> {
            let Fields::Valu(vf) = &inst.fields else {
                return None;
            };
            if vf.sdwa.is_some() || vf.dpp.is_some() {
                return None;
            }
            let mut x = self.op_bits(inst, vf.src.get(k)?, 0)?;
            if vf.abs >> k & 1 != 0 {
                x &= 0x7FFF_FFFF;
            }
            if vf.neg >> k & 1 != 0 {
                x ^= 0x8000_0000;
            }
            Some(f32::from_bits(x))
        }

        fn hsrc_const(&self, inst: &Inst, k: usize) -> Option<u32> {
            let Fields::Valu(vf) = &inst.fields else {
                return None;
            };
            if vf.sdwa.is_some() || vf.dpp.is_some() {
                return None;
            }
            let op = vf.src.get(k)?;
            let mut h = match *op {
                Operand::Const(c @ 240..=248) => [
                    0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
                ][usize::from(c - 240)],
                _ => {
                    let x = self.op_bits(inst, op, 0)?;
                    let sh = if vf.opsel >> k & 1 != 0 { 16 } else { 0 };
                    (x >> sh) & 0xFFFF
                }
            };
            if vf.abs >> k & 1 != 0 {
                h &= 0x7FFF;
            }
            if vf.neg >> k & 1 != 0 {
                h ^= 0x8000;
            }
            Some(h)
        }

        fn is_array_face(
            &self,
            v: Value,
            half: Option<bool>,
            seen: &mut HashSet<(Value, Option<bool>)>,
        ) -> bool {
            if !seen.insert((v, half)) {
                return false;
            }
            if let Some(w) = self.val_bits(v, 0) {
                return match half {
                    None => {
                        let f = f32::from_bits(w);
                        f.is_finite() && f >= 8.0
                    }
                    Some(hi) => {
                        let h = (w >> if hi { 16 } else { 0 }) & 0xFFFF;
                        (0x4800..=0x7BFF).contains(&h)
                    }
                };
            }
            if let Some(args) = self.phis.get(&v) {
                return args.iter().any(|&a| self.is_array_face(a, half, seen));
            }
            let Some(inst) = self.defs.get(&v) else {
                return false;
            };
            let Fields::Valu(vf) = &inst.fields else {
                return false;
            };
            if vf.sdwa.is_some() || vf.dpp.is_some() {
                return false;
            }
            let name = inst.name();
            let src_face = |k: usize, h: Option<bool>, seen: &mut HashSet<_>| {
                vf.src
                    .get(k)
                    .and_then(|o| Self::reg_val(inst, o))
                    .is_some_and(|x| self.is_array_face(x, h, seen))
            };
            if name == "v_mov_b32" && !vf.clamp && vf.omod == 0 && vf.abs == 0 && vf.neg == 0 {
                return src_face(0, half, seen);
            }
            if name == "v_cndmask_b32" && vf.abs == 0 && vf.neg == 0 {
                return src_face(0, half, seen) || src_face(1, half, seen);
            }
            if let Some(hi) = half {
                let dst_hi = vf.opsel >> 3 & 1 != 0;
                return match name {
                    "v_cvt_f16_f32" if dst_hi == hi => src_face(0, None, seen),
                    "v_cvt_pkrtz_f16_f32" => src_face(usize::from(hi), None, seen),
                    "v_pack_b32_f16" if vf.abs == 0 && vf.neg == 0 => {
                        let k = usize::from(hi);
                        src_face(k, Some(vf.opsel >> k & 1 != 0), seen)
                    }
                    "v_fma_f16" | "v_mad_f16" | "v_fmac_f16" | "v_mac_f16" | "v_fmamk_f16"
                    | "v_fmaak_f16" | "v_mul_f16"
                        if dst_hi == hi && !vf.clamp =>
                    {
                        [0, 1]
                            .into_iter()
                            .any(|k| self.hsrc_const(inst, k) == Some(0x4800))
                    }
                    "v_add_f16" if dst_hi == hi && !vf.clamp => [0, 1].into_iter().any(|k| {
                        self.hsrc_const(inst, k)
                            .is_some_and(|h| (0x4800..=0x7BFF).contains(&h))
                            || src_face(k, Some(vf.opsel >> k & 1 != 0), seen)
                    }),
                    _ => false,
                };
            }
            let scale = [1.0f32, 2.0, 4.0, 0.5][usize::from(vf.omod & 3)];
            match name {
                "v_cvt_f32_f16" if !vf.clamp && vf.omod == 0 && vf.abs == 0 && vf.neg == 0 => {
                    src_face(0, Some(vf.opsel & 1 != 0), seen)
                }
                "v_mul_f32" | "v_mul_legacy_f32" if !vf.clamp => [0, 1]
                    .into_iter()
                    .any(|k| self.fsrc_const(inst, k).is_some_and(|x| x * scale == 8.0)),
                "v_add_f32" if !vf.clamp && vf.omod == 0 => [0, 1].into_iter().any(|k| {
                    self.fsrc_const(inst, k)
                        .is_some_and(|f| f.is_finite() && f >= 8.0)
                        || (vf.abs >> k & 1 == 0 && vf.neg >> k & 1 == 0 && src_face(k, None, seen))
                }),
                "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_fmac_f32" | "v_mad_f32"
                | "v_madak_f32" | "v_madmk_f32" | "v_mac_f32" | "v_mad_legacy_f32"
                | "v_mac_legacy_f32"
                    if !vf.clamp =>
                {
                    let addend = if matches!(name, "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32")
                    {
                        vf.dst.as_ref().and_then(|d| Self::reg_val(inst, d))
                    } else if vf.abs & 4 == 0 && vf.neg & 4 == 0 {
                        vf.src.get(2).and_then(|o| Self::reg_val(inst, o))
                    } else {
                        None
                    };
                    [0, 1]
                        .into_iter()
                        .any(|k| self.fsrc_const(inst, k).is_some_and(|x| x * scale == 8.0))
                        || (vf.omod == 0
                            && addend.is_some_and(|a| self.is_array_face(a, None, seen)))
                }
                "v_fma_mix_f32" if !vf.clamp && vf.omod == 0 => [0, 1].into_iter().any(|k| {
                    let Some(op) = vf.src.get(k) else {
                        return false;
                    };
                    let Some(w) = self.op_bits(inst, op, 0) else {
                        return false;
                    };
                    let neg = vf.neg >> k & 1 != 0;
                    let abs = vf.neg_hi >> k & 1 != 0;
                    if vf.opsel_hi >> k & 1 != 0 {
                        let sh = if vf.opsel >> k & 1 != 0 { 16 } else { 0 };
                        let mut h = (w >> sh) & 0xFFFF;
                        if abs {
                            h &= 0x7FFF;
                        }
                        if neg {
                            h ^= 0x8000;
                        }
                        h == 0x4800
                    } else {
                        let mut x = w;
                        if abs {
                            x &= 0x7FFF_FFFF;
                        }
                        if neg {
                            x ^= 0x8000_0000;
                        }
                        f32::from_bits(x) == 8.0
                    }
                }),
                _ => false,
            }
        }
    }

    let ctx = Ctx { defs, phis };
    let scalar: HashMap<Site, Address> = res.scalar.iter().copied().collect();
    let descs: HashMap<Site, &Source> = res
        .descriptors
        .iter()
        .filter(|d| d.role == Role::Resource)
        .map(|d| (d.site, &d.source))
        .collect();
    let mut sites: Vec<(Site, Option<&Source>, bool)> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let Fields::Image {
                data,
                addr,
                dmask,
                dim: 3,
                a16,
                ..
            } = &inst.fields
            else {
                continue;
            };
            let site = (b, i);
            let name = inst.name();
            let mut direct = false;
            if name.starts_with("image_sample") || name.starts_with("image_gather") {
                let (mut whole, mut has_derivs) = (0usize, false);
                if let Some(rest) = name
                    .strip_prefix("image_sample")
                    .or_else(|| name.strip_prefix("image_gather4"))
                {
                    for token in rest.split('_') {
                        match token {
                            "o" | "b" | "c" => whole += 1,
                            "d" | "cd" => has_derivs = true,
                            _ => {}
                        }
                    }
                }
                let mut regs = Vec::new();
                for a in addr {
                    if let Operand::Vector { reg, dwords } = *a {
                        regs.extend((0..dwords).map(|k| reg + k));
                    }
                }
                let deriv_regs = if has_derivs {
                    if *a16 { 1 } else { 2 }
                } else {
                    0
                };
                let coord_base = whole + 2 * deriv_regs;
                let (idx, half) = if *a16 {
                    // `image` indexes `regs` via `addr_packed(coord_base, 2)`.
                    (coord_base + 1, Some(false))
                } else {
                    (coord_base + 2, None)
                };
                if let Some(&r) = regs.get(idx)
                    && let Some(fv) = inst.read(Reg::V(r))
                {
                    direct = ctx.is_array_face(fv, half, &mut HashSet::new());
                }
            } else if name == "image_get_resinfo" {
                let m = if *dmask == 0 { 1 } else { *dmask };
                if m & 4 != 0
                    && let Operand::Vector { reg, .. } = *data
                {
                    let k = (m & 3).count_ones() as u8;
                    direct = inst
                        .write(Reg::V(reg + k))
                        .is_some_and(|v| live.contains(&v));
                }
            }
            sites.push((site, descs.get(&site).copied(), direct));
        }
    }

    let leaf_addr = |s: &Source| match s {
        Source::Loaded { load, first } => scalar.get(load).map(|a| {
            (
                false,
                Address {
                    offset: a.offset.wrapping_add(4 * u32::from(*first)),
                    ..*a
                },
            )
        }),
        Source::Fetched { load, first } => scalar.get(load).map(|a| {
            (
                true,
                Address {
                    offset: a.offset.wrapping_add(4 * u32::from(*first)),
                    ..*a
                },
            )
        }),
        _ => None,
    };
    let same = |a: &Source, b: &Source| {
        a.leaves().into_iter().any(|la| {
            b.leaves()
                .into_iter()
                .any(|lb| la == lb || leaf_addr(la).is_some() && leaf_addr(la) == leaf_addr(lb))
        })
    };
    let mut out = HashSet::new();
    for &(site, src, direct) in &sites {
        if direct
            || src.is_some_and(|s| {
                sites
                    .iter()
                    .any(|&(_, os, od)| od && os.is_some_and(|o| same(s, o)))
            })
        {
            out.insert(site);
        }
    }
    out
}


#[cfg(test)]
mod tests {
    use super::cube_arrays;
    use crate::gfx10::Fields;
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SRV table at user data 0 (with a raw UAV 16 dwords in), sampler table at user data 1.
    fn tables() -> (Vec<RootParam>, Vec<UsedResource>) {
        let root = |user_data, slot| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot,
        };
        let range = |kind, table_offset_dwords, dwords, user_data, slot| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data,
            slot,
        };
        (
            vec![root(0, 0), root(1, 1)],
            vec![
                range(ResourceType::Srv, 0, 8, 0, 0),
                range(ResourceType::Sampler, 0, 4, 1, 1),
                range(ResourceType::Uav, 16, 4, 0, 0),
            ],
        )
    }

    /// Whether each cube image site of the compute program `body` (after a prologue loading
    /// an SRV to s[8:15], a sampler to s[16:19] and a raw UAV to s[20:23], with v1 = v2 = 1.5;
    /// then storing v4) is taken for an array, in program order; the program also lowers,
    /// and validates where the validator is installed.
    fn arrays_of(body: &[u32]) -> Vec<bool> {
        let head = [
            0xBE84_0300u32, // s_mov_b32 s4, s0
            0xBE85_0380,    // s_mov_b32 s5, 0
            0xBE86_0301,    // s_mov_b32 s6, s1
            0xBE87_0380,    // s_mov_b32 s7, 0
            0xF40C_0202,
            0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0
            0xF408_0403,
            0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0
            0xF408_0502,
            0xFA00_0040, // s_load_dwordx4 s[20:23], s[4:5], 64
            0x7E02_02FF,
            0x3FC0_0000, // v_mov_b32 v1, 1.5
            0x7E04_02FF,
            0x3FC0_0000, // v_mov_b32 v2, 1.5
        ];
        let tail = [
            0xE070_0000u32,
            0x8005_0400, // buffer_store_dword v4, off, s[20:23], 0
            S_ENDPGM,
        ];
        let words: Vec<u32> = head.iter().chain(body).chain(&tail).copied().collect();
        let (layout, used) = tables();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))
            .expect("resource::track");
        let found = cube_arrays(&p, &res);
        let mut out = Vec::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if matches!(inst.fields, Fields::Image { dim: 3, .. }) {
                    out.push(found.contains(&(b, i)));
                }
            }
        }
        let stage_io = io::raise(&p, &native).expect("io::raise");
        let mut l = super::super::lower(&super::super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &stage_io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut l.dxil).expect("DXIL validation failed");
        }
        out
    }

    #[test]
    fn a_constant_face_of_eight_or_more_is_an_array() {
        let found = arrays_of(&[
            0x7E06_02FF,
            0x4120_0000, // v_mov_b32 v3, 10.0 (slice 1, face 2)
            0xF09C_0118,
            0x0082_0401, // image_sample_lz v4, v[1:3], s[8:15], s[16:19] dmask:1 dim:CUBE
        ]);
        assert_eq!(found, [true]);
    }

    #[test]
    fn a_face_of_eight_times_a_slice_plus_a_face_is_an_array() {
        // v_fmac_f32 by 8.0, the comparison reference first (image_sample_c_lz).
        let found = arrays_of(&[
            0x7E08_02F2, // v_mov_b32 v4, 1.0
            0x5608_00FF,
            0x4100_0000, // v_fmac_f32 v4, 8.0, v0
            0x7E06_02FF,
            0x3FC0_0000, // v_mov_b32 v3, 1.5 (ref = v1, s = v2, t = v3, face = v4)
            0xF0BC_0118,
            0x0082_0401, // image_sample_c_lz v4, v[1:4], s[8:15], s[16:19] dmask:1 dim:CUBE
        ]);
        assert_eq!(found, [true]);
    }

    #[test]
    fn a_face_count_query_makes_every_site_of_its_descriptor_an_array() {
        // An SGPR 8.0 multiplier, then the face count (resinfo channel 2) of a second load of
        // the same table slot.
        let found = arrays_of(&[
            0xBE98_03FF,
            0x4100_0000, // s_mov_b32 s24, 8.0
            0x7E06_0282, // v_mov_b32 v3, 2
            0xD54B_0003,
            0x04CE_3000, // v_fma_f32 v3, v0, s24, v3
            0xF09C_0118,
            0x0082_0401, // image_sample_lz v4, v[1:3], s[8:15], s[16:19] dmask:1 dim:CUBE
            0xF40C_0702,
            0xFA00_0000, // s_load_dwordx8 s[28:35], s[4:5], 0
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xF038_0418,
            0x0007_0605, // image_get_resinfo v6, v5, s[28:35] dmask:4 dim:CUBE
            0x1008_0C04, // v_add_f32 v4, v4, v6
        ]);
        assert_eq!(found, [true, true]);
    }

    #[test]
    fn a_plain_cube_stays_a_cube() {
        let found = arrays_of(&[
            0x7E06_02F4, // v_mov_b32 v3, 2.0 (face 2)
            0xF09C_0118,
            0x0082_0401, // image_sample_lz v4, v[1:3], s[8:15], s[16:19] dmask:1 dim:CUBE
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xF038_0318,
            0x0002_0605, // image_get_resinfo v6, v5, s[8:15] dmask:3 dim:CUBE
            0x1008_0C04, // v_add_f32 v4, v4, v6
        ]);
        assert_eq!(found, [false, false]);
    }
}
