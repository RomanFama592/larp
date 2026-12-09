//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures).

pub mod hooks;
pub mod mips;
pub mod prompts;
pub mod settings;
pub mod sgd5;
pub mod subrender;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// The executable's link timestamp (file header), which a copy patched
    /// by VIper keeps ([`identify_viper`]).
    pub timestamp: u32,
    /// Checked offsets for the button prompt hook.
    pub key_prompts: prompts::HookOffsets,
}

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    timestamp: 0x6af7_83d4,
    key_prompts: prompts::HookOffsets {
        movie_address_builder: prompts::PointerOffset(0x62f_3388),
        string_assign: prompts::CodeOffset(0xeb_ba60),
        class_lookup: prompts::CodeOffset(0x58f_2b90),
        // push rsi; push rdi; push rbx; sub rsp, 0x60
        class_lookup_entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60],
    },
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

/// The name of the section VIper's patcher (`viper-patch`) adds after the
/// title's own: the mods' images, their link blocks, the rebuilt relocation
/// and exception tables, and the hook trampolines.
pub const VIPER_SECTION: &str = ".viper";

/// Looks up the build a copy patched by VIper was made from: VIper keeps
/// the title's code and data where they were and its link timestamp, and
/// adds its own section last (it changes the entry point, the data
/// directories, the checksum and one hooked prologue). `sections` are the
/// copy's section names in order. `None` for anything else, the original
/// executable included (use [`identify`] for it).
pub fn identify_viper<'a>(
    timestamp: u32,
    sections: impl IntoIterator<Item = &'a str>,
) -> Option<&'static KnownBuild> {
    let last = sections.into_iter().last()?;
    if last != VIPER_SECTION {
        return None;
    }
    KNOWN_BUILDS.iter().find(|b| b.timestamp == timestamp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_viper_copy_is_the_build_with_its_timestamp() {
        let retail = [".text", ".rdata", ".data", ".pdata", ".reloc", ".xbld"];
        let copy = [
            ".text", ".rdata", ".data", ".pdata", ".reloc", ".xbld", ".viper",
        ];
        let build = identify_viper(0x6af7_83d4, copy).expect("the retail build");
        assert_eq!(build.label, "Xbox Series master");
        // The original itself, another timestamp, or `.viper` not last.
        assert!(identify_viper(0x6af7_83d4, retail).is_none());
        assert!(identify_viper(0x6af7_83d5, copy).is_none());
        assert!(identify_viper(0x6af7_83d4, [".text", ".viper", ".reloc"]).is_none());
        assert!(identify_viper(0x6af7_83d4, std::iter::empty()).is_none());
    }
}
