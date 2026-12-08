//! The haptics lab: records what the title sends the pad's actuators while
//! it plays, and plays it back on the pad later without the title
//! (`larp haptics-test`), through the same path as in play: the ring, the
//! USB player or the Bluetooth stream, the gain and [`super::haptics::Dynamics`],
//! the pad readers' rumble and trigger effects.
//!
//! Recording (`LARP_HAPTICS_RECORD`, a folder, or `1` for `haptics` in
//! `LARP_DATA_DIR`): each stretch of haptic sound or rumble, from its start
//! until a second of quiet, becomes a clip in a folder named after the run's
//! start: `HHMMSS-NNN.wav` (the `PadHaptics` submix as the mixer made it,
//! before the gain: stereo, 48 kHz, 32-bit float) and `HHMMSS-NNN.txt` (the
//! rumble speeds and trigger effects over the clip, one change a line:
//! `<ms> rumble <low> <high>` and `<ms> triggers <left> <right>`, each
//! effect as 22 hex digits). The time in the name is the PC's clock, so a
//! clip can be told apart by when it happened, and renamed.
//!
//! Playing back: the clips (`.wav`, with their `.txt` beside them when
//! there is one), a few calibration signals of our own, and imitations of
//! the kinds of vibration the title plays (shots, a crash, a gallop, rain:
//! made here, since the title's own sounds sit in its encrypted archives),
//! chosen from a numbered list.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::playstation::{Trigger, Triggers};

/// The mixer's rate and frame, as [`super::haptics`] takes them.
const RATE: u32 = 48_000;
const FRAME: usize = 256;
/// A frame louder than this (-80 dBFS) counts as sound.
const ACTIVE: f32 = 1e-4;
/// Quiet that ends a clip.
const QUIET: Duration = Duration::from_millis(1_000);
/// Kept after the last sound, so the end is not cut short.
const TAIL: Duration = Duration::from_millis(250);
/// The longest clip; a longer stretch goes on in the next one.
const LONGEST: Duration = Duration::from_secs(60);
/// A gap between two frames from the mixer longer than this is silence
/// (the mixer skips the group while it has nothing to play).
const GAP: Duration = Duration::from_millis(30);

/// One change during a clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Event {
    Rumble(u16, u16),
    Triggers(Triggers),
}

/// A clip: its sound (stereo, 48 kHz, before the gain) and its changes, in
/// milliseconds from its start.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Clip {
    pub audio: Vec<[f32; 2]>,
    pub events: Vec<(u32, Event)>,
}

impl Clip {
    /// How long it plays: its sound, or its last change if that comes later.
    fn length(&self) -> Duration {
        let sound = Duration::from_secs_f64(self.audio.len() as f64 / f64::from(RATE));
        let last = self.events.last().map_or(0, |e| e.0);
        sound.max(Duration::from_millis(u64::from(last)))
    }
}

fn hex(t: &Trigger) -> String {
    t.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<Trigger> {
    if s.len() != 22 || !s.is_ascii() {
        return None;
    }
    let mut t = [0u8; 11];
    for (i, b) in t.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(t)
}

/// A clip's changes as its `.txt` holds them.
pub(super) fn events_text(events: &[(u32, Event)]) -> String {
    let mut out = String::from(
        "# larp haptics clip: changes in ms from the start\r\n# <ms> rumble <low 0-65535> <high 0-65535>\r\n# <ms> triggers <left> <right> (DualSense effects, 11 bytes in hex)\r\n",
    );
    for (ms, event) in events {
        match event {
            Event::Rumble(low, high) => out.push_str(&format!("{ms} rumble {low} {high}\r\n")),
            Event::Triggers(t) => {
                out.push_str(&format!("{ms} triggers {} {}\r\n", hex(&t.left), hex(&t.right)));
            }
        }
    }
    out
}

/// The changes in a clip's `.txt`; lines it does not understand are left out.
pub(super) fn parse_events(text: &str) -> Vec<(u32, Event)> {
    let mut events: Vec<(u32, Event)> = text
        .lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let ms = words.next()?.parse::<u32>().ok()?;
            let event = match words.next()? {
                "rumble" => Event::Rumble(words.next()?.parse().ok()?, words.next()?.parse().ok()?),
                "triggers" => Event::Triggers(Triggers {
                    left: unhex(words.next()?)?,
                    right: unhex(words.next()?)?,
                }),
                _ => return None,
            };
            Some((ms, event))
        })
        .collect();
    events.sort_by_key(|e| e.0);
    events
}

/// A WAV file of `audio`: stereo, 48 kHz, 32-bit float.
pub(super) fn wav_bytes(audio: &[[f32; 2]]) -> Vec<u8> {
    let data = (audio.len() * 8) as u32;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&(RATE * 8).to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for [l, r] in audio {
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&r.to_le_bytes());
    }
    out
}

/// The sound of a WAV file: 48 kHz, mono or stereo, 16-bit PCM or 32-bit
/// float (mono goes to both sides).
pub(super) fn parse_wav(bytes: &[u8]) -> Result<Vec<[f32; 2]>, String> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("no es un WAV".into());
    }
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let mut at = 12;
    let mut format = None;
    while at + 8 <= bytes.len() {
        let size = u32_at(at + 4) as usize;
        let body = at + 8;
        let end = body.saturating_add(size).min(bytes.len());
        match &bytes[at..at + 4] {
            b"fmt " if size >= 16 && body + 16 <= bytes.len() => {
                format = Some((u16_at(body), u16_at(body + 2), u32_at(body + 4), u16_at(body + 14)));
            }
            b"data" => {
                let Some((tag, channels, rate, bits)) = format else {
                    return Err("el WAV no dice su formato antes de los datos".into());
                };
                if rate != RATE {
                    return Err(format!("el WAV es de {rate} Hz; hace falta 48000"));
                }
                if channels != 1 && channels != 2 {
                    return Err(format!("el WAV tiene {channels} canales; hace falta 1 o 2"));
                }
                let data = &bytes[body..end];
                let channels = usize::from(channels);
                let samples: Vec<f32> = match (tag, bits) {
                    (3, 32) => data
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect(),
                    (1, 16) => data
                        .chunks_exact(2)
                        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
                        .collect(),
                    _ => return Err(format!("formato de WAV {tag} de {bits} bits no soportado")),
                };
                return Ok(samples
                    .chunks_exact(channels)
                    .map(|f| [f[0], f[channels - 1]])
                    .collect());
            }
            _ => {}
        }
        at = body + size + (size & 1);
    }
    Err("el WAV no tiene datos".into())
}

// ---------------------------------------------------------------- recording

/// What reaches the recorder's thread.
enum Message {
    Frame(Box<[[f32; 2]; FRAME]>, Instant),
    /// Write the clip being made and answer.
    Flush(std::sync::mpsc::SyncSender<()>),
}

static RECORDER: std::sync::OnceLock<std::sync::mpsc::SyncSender<Message>> = std::sync::OnceLock::new();

/// Where `LARP_HAPTICS_RECORD` asks the clips to go, if it does.
fn record_dir() -> Option<PathBuf> {
    let raw = std::env::var("LARP_HAPTICS_RECORD").ok()?;
    let raw = raw.trim();
    if raw.is_empty() || raw == "0" {
        return None;
    }
    if raw == "1" {
        let data = std::env::var_os("LARP_DATA_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
        return Some(data.join("haptics"));
    }
    Some(PathBuf::from(raw))
}

/// The PC's local time, as `(date, time)` for names: `yyyymmdd`, `hhmmss`.
#[cfg(windows)]
fn local_stamp() -> (String, String) {
    use windows_sys::Win32::Foundation::SYSTEMTIME;
    let mut t: SYSTEMTIME = unsafe { std::mem::zeroed() };
    // SAFETY: fills the struct it is given.
    unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t) };
    (
        format!("{:04}{:02}{:02}", t.wYear, t.wMonth, t.wDay),
        format!("{:02}{:02}{:02}", t.wHour, t.wMinute, t.wSecond),
    )
}

#[cfg(not(windows))]
fn local_stamp() -> (String, String) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    ("run".into(), format!("{:06}", secs % 86_400))
}

/// Starts the recorder when `LARP_HAPTICS_RECORD` asks for it.
pub(super) fn start_recorder_from_env() {
    let Some(root) = record_dir() else {
        return;
    };
    let (date, time) = local_stamp();
    let dir = root.join(format!("{date}-{time}"));
    if let Err(error) = std::fs::create_dir_all(&dir) {
        tracing::warn!(dir = %dir.display(), %error, "haptics: the recording folder could not be made");
        return;
    }
    let (send, receive) = std::sync::mpsc::sync_channel(1_024);
    if RECORDER.set(send).is_err() {
        return;
    }
    let shown = dir.display().to_string();
    match std::thread::Builder::new()
        .name("larp-haptics-record".into())
        .spawn(move || record(&dir, &receive))
    {
        Ok(_) => tracing::info!(dir = %shown, "haptics: recording the haptic sounds, rumble and trigger effects (LARP_HAPTICS_RECORD)"),
        Err(error) => tracing::warn!(%error, "haptics: the recorder did not start"),
    }
}

/// The mixer's frame of the `PadHaptics` group, for the recorder (never
/// waits: a frame the recorder has no room for is lost).
pub(super) fn record_frame(left: &[f32], right: &[f32]) {
    let Some(send) = RECORDER.get() else {
        return;
    };
    let mut frame = Box::new([[0f32; 2]; FRAME]);
    for (f, (l, r)) in frame.iter_mut().zip(left.iter().zip(right)) {
        *f = [*l, *r];
    }
    let _ = send.try_send(Message::Frame(frame, Instant::now()));
}

/// Writes the clip being made, waiting for it a moment (at exit).
pub(super) fn flush_recorder() {
    let Some(send) = RECORDER.get() else {
        return;
    };
    let (done, wait) = std::sync::mpsc::sync_channel(1);
    if send.try_send(Message::Flush(done)).is_ok() {
        let _ = wait.recv_timeout(Duration::from_millis(500));
    }
}

/// A clip being recorded.
struct Taking {
    start: Instant,
    clip: Clip,
    last_active: Instant,
    rumble: (u16, u16),
    triggers: Triggers,
}

impl Taking {
    fn ms(&self, at: Instant) -> u32 {
        u32::try_from(at.saturating_duration_since(self.start).as_millis()).unwrap_or(u32::MAX)
    }
}

fn record(dir: &Path, receive: &std::sync::mpsc::Receiver<Message>) {
    let mut taking: Option<Taking> = None;
    let mut saved = 0u32;
    let save = |t: Taking, saved: &mut u32| {
        let mut clip = t.clip;
        let keep = t.last_active.saturating_duration_since(t.start) + TAIL;
        let frames = (keep.as_secs_f64() * f64::from(RATE)) as usize;
        clip.audio.truncate(frames);
        let last_ms = u32::try_from(keep.as_millis()).unwrap_or(u32::MAX);
        clip.events.retain(|e| e.0 <= last_ms);
        *saved += 1;
        let (_, time) = local_stamp();
        let name = format!("{time}-{saved:03}");
        let wav = dir.join(format!("{name}.wav"));
        let written = std::fs::write(&wav, wav_bytes(&clip.audio))
            .and_then(|()| std::fs::write(dir.join(format!("{name}.txt")), events_text(&clip.events)));
        if let Err(error) = written {
            tracing::warn!(file = %wav.display(), %error, "haptics: a clip could not be written");
        }
    };
    loop {
        let message = receive.recv_timeout(Duration::from_millis(5));
        let now = Instant::now();
        let rumble = super::playstation::first_rumble();
        let triggers = super::playstation::raw_triggers();
        let mut flush = None;
        let mut frame = None;
        match message {
            Ok(Message::Frame(f, at)) => frame = Some((f, at)),
            Ok(Message::Flush(done)) => flush = Some(done),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
        let loud = frame
            .as_ref()
            .is_some_and(|(f, _)| f.iter().any(|s| s[0].abs() > ACTIVE || s[1].abs() > ACTIVE));
        let felt = rumble != (0, 0);
        if taking.is_none() && (loud || felt) {
            let start = frame
                .as_ref()
                .map_or(now, |(_, at)| at.checked_sub(Duration::from_secs_f64(FRAME as f64 / f64::from(RATE))).unwrap_or(*at));
            taking = Some(Taking {
                start,
                clip: Clip {
                    audio: Vec::new(),
                    events: vec![(0, Event::Rumble(rumble.0, rumble.1)), (0, Event::Triggers(triggers))],
                },
                last_active: now,
                rumble,
                triggers,
            });
        }
        if let Some(t) = taking.as_mut() {
            if let Some((f, at)) = &frame {
                let made = Duration::from_secs_f64(t.clip.audio.len() as f64 / f64::from(RATE));
                let since = at.saturating_duration_since(t.start);
                if since > made + GAP + Duration::from_secs_f64(FRAME as f64 / f64::from(RATE)) {
                    let to = ((since.as_secs_f64() * f64::from(RATE)) as usize).saturating_sub(FRAME);
                    t.clip.audio.resize(to.max(t.clip.audio.len()), [0.0; 2]);
                }
                t.clip.audio.extend_from_slice(&f[..]);
            }
            if loud || felt {
                t.last_active = now;
            }
            if rumble != t.rumble {
                t.rumble = rumble;
                let ms = t.ms(now);
                t.clip.events.push((ms, Event::Rumble(rumble.0, rumble.1)));
            }
            if triggers != t.triggers {
                t.triggers = triggers;
                let ms = t.ms(now);
                t.clip.events.push((ms, Event::Triggers(triggers)));
            }
            let quiet = now.saturating_duration_since(t.last_active) > QUIET;
            let long = now.saturating_duration_since(t.start) > LONGEST;
            if (quiet || long || flush.is_some())
                && let Some(done) = taking.take()
            {
                save(done, &mut saved);
            }
        }
        if let Some(done) = flush {
            let _ = done.try_send(());
        }
    }
}

// ----------------------------------------------------------------- playback

/// Something the lab can play.
struct Item {
    name: String,
    clip: Result<Clip, String>,
}

fn tone(hz: f32, amplitude: f32, ms: u32) -> Vec<[f32; 2]> {
    let n = (u64::from(ms) * u64::from(RATE) / 1_000) as usize;
    let fade = (RATE as usize / 200).min(n / 2); // 5 ms in and out, no click
    (0..n)
        .map(|i| {
            let edge = (i.min(n - 1 - i) as f32 / fade.max(1) as f32).min(1.0);
            let s = amplitude * edge * (2.0 * std::f32::consts::PI * hz * i as f32 / RATE as f32).sin();
            [s, s]
        })
        .collect()
}

fn silence(ms: u32) -> Vec<[f32; 2]> {
    vec![[0.0; 2]; (u64::from(ms) * u64::from(RATE) / 1_000) as usize]
}

fn db(x: f32) -> f32 {
    10f32.powf(x / 20.0)
}

/// Builds an imitation: haptic sound (thumps, clicks, hums) on a timeline,
/// and the two motors' speeds in 10 ms steps, each the loudest asked there.
struct Imitation {
    audio: Vec<[f32; 2]>,
    motors: Vec<[f32; 2]>,
    noise: u32,
}

/// Where a sound goes: both sides, or mostly one.
const BOTH: [f32; 2] = [1.0, 1.0];
const LEFT: [f32; 2] = [1.0, 0.35];
const RIGHT: [f32; 2] = [0.35, 1.0];

impl Imitation {
    fn new(ms: u32) -> Self {
        Self {
            audio: silence(ms),
            motors: vec![[0.0; 2]; (ms / 10) as usize + 1],
            noise: 0x1234_5678,
        }
    }

    /// Noise in -1..1 (xorshift: the same imitation every time).
    fn noise(&mut self) -> f32 {
        self.noise ^= self.noise << 13;
        self.noise ^= self.noise >> 17;
        self.noise ^= self.noise << 5;
        (self.noise as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn frame(ms: f32) -> usize {
        (ms * RATE as f32 / 1_000.0) as usize
    }

    /// A tone of `hz` from `at` ms that dies away (to a third every `decay`
    /// ms), at `level` dB, starting in 1 ms so it does not click.
    fn thump(&mut self, at: f32, hz: f32, decay: f32, level: f32, side: [f32; 2]) {
        let start = Self::frame(at);
        let n = Self::frame(decay * 5.0);
        for i in 0..n {
            let Some(s) = self.audio.get_mut(start + i) else { break };
            let t = i as f32 / RATE as f32;
            let attack = (t * 1_000.0).min(1.0);
            let v = db(level) * attack * (-t * 1_000.0 / decay).exp() * (2.0 * std::f32::consts::PI * hz * t).sin();
            s[0] += v * side[0];
            s[1] += v * side[1];
        }
    }

    /// A burst of noise from `at` ms that dies away in about `decay` ms,
    /// softened above `bright` Hz.
    fn crack(&mut self, at: f32, decay: f32, bright: f32, level: f32, side: [f32; 2]) {
        let start = Self::frame(at);
        let n = Self::frame(decay * 5.0);
        let k = 1.0 - (-2.0 * std::f32::consts::PI * bright / RATE as f32).exp();
        let mut smooth = 0f32;
        for i in 0..n {
            let raw = self.noise();
            smooth += (raw - smooth) * k;
            let Some(s) = self.audio.get_mut(start + i) else { break };
            let t = i as f32 / RATE as f32;
            let v = db(level) * 2.0 * (-t * 1_000.0 / decay).exp() * smooth;
            s[0] += v * side[0];
            s[1] += v * side[1];
        }
    }

    /// A steady tone of `hz` from `from` to `to` ms, its level swaying
    /// `sway` times a second, at `level` dB, eased in and out.
    fn hum(&mut self, from: f32, to: f32, hz: f32, sway: f32, level: f32) {
        let (start, end) = (Self::frame(from), Self::frame(to).min(self.audio.len()));
        let ease = Self::frame(60.0) as f32;
        for i in start..end {
            let t = (i - start) as f32 / RATE as f32;
            let edge = ((i - start).min(end - 1 - i) as f32 / ease).min(1.0);
            let swing = 0.75 + 0.25 * (2.0 * std::f32::consts::PI * sway * t).sin();
            let v = db(level) * edge * swing * (2.0 * std::f32::consts::PI * hz * t).sin();
            self.audio[i][0] += v;
            self.audio[i][1] += v;
        }
    }

    /// The motors at `low` and `high` (0..1) from `at` ms for `ms` ms,
    /// dying away to nothing over the last `fade` ms.
    fn motors(&mut self, at: u32, ms: u32, fade: u32, low: f32, high: f32) {
        for step in at / 10..(at + ms) / 10 {
            let Some(m) = self.motors.get_mut(step as usize) else { break };
            let left = (at + ms).saturating_sub(step * 10);
            let k = if fade > 0 && left < fade { left as f32 / fade as f32 } else { 1.0 };
            m[0] = m[0].max(low * k);
            m[1] = m[1].max(high * k);
        }
    }

    fn clip(self) -> Clip {
        let mut events = Vec::new();
        let mut last = (0u16, 0u16);
        events.push((0, Event::Rumble(0, 0)));
        for (step, m) in self.motors.iter().enumerate() {
            let now = ((m[0].clamp(0.0, 1.0) * 65_535.0) as u16, (m[1].clamp(0.0, 1.0) * 65_535.0) as u16);
            if now != last {
                events.push((step as u32 * 10, Event::Rumble(now.0, now.1)));
                last = now;
            }
        }
        if last != (0, 0) {
            events.push((self.motors.len() as u32 * 10, Event::Rumble(0, 0)));
        }
        Clip { audio: self.audio, events }
    }
}

/// Imitations of the kinds of vibration the title plays, made here (the
/// title's own sounds are in its encrypted archives): their shape after what
/// such events are in play, their levels after the `PadHaptics` levels a
/// play log showed (loud events near -10 dBFS, light ones -25 to -45, before
/// the gain).
fn imitations() -> Vec<Item> {
    let mut out = Vec::new();
    let mut add = |name: &str, imitation: Imitation| {
        out.push(Item { name: format!("Imitación: {name}"), clip: Ok(imitation.clip()) });
    };

    let mut x = Imitation::new(1_500);
    for at in [0.0, 700.0] {
        x.crack(at, 6.0, 900.0, -10.0, RIGHT);
        x.thump(at, 65.0, 35.0, -12.0, BOTH);
        x.motors(at as u32, 120, 80, 0.35, 0.9);
    }
    add("revólver, dos tiros", x);

    let mut x = Imitation::new(1_800);
    x.crack(0.0, 10.0, 700.0, -8.0, BOTH);
    x.thump(0.0, 48.0, 90.0, -9.0, BOTH);
    x.motors(0, 260, 200, 1.0, 0.8);
    x.crack(900.0, 4.0, 1_200.0, -26.0, RIGHT); // the lever
    x.thump(1_050.0, 110.0, 15.0, -24.0, RIGHT);
    add("rifle: tiro y palanca", x);

    let mut x = Imitation::new(1_400);
    x.crack(0.0, 14.0, 500.0, -7.0, BOTH);
    x.thump(0.0, 40.0, 120.0, -8.0, BOTH);
    x.motors(0, 380, 300, 1.0, 1.0);
    add("escopeta", x);

    let mut x = Imitation::new(1_700);
    for k in 0..12 {
        let at = k as f32 * 110.0;
        x.crack(at, 5.0, 900.0, -13.0, BOTH);
        x.thump(at, 70.0, 25.0, -15.0, BOTH);
    }
    x.motors(0, 1_400, 150, 0.55, 0.85);
    add("ráfaga de ametralladora", x);

    let mut x = Imitation::new(1_400);
    x.thump(0.0, 85.0, 45.0, -12.0, LEFT);
    x.crack(0.0, 8.0, 400.0, -16.0, LEFT);
    x.motors(0, 180, 120, 0.7, 0.4);
    add("puñetazo recibido", x);

    let mut x = Imitation::new(2_200);
    x.crack(0.0, 120.0, 250.0, -6.0, BOTH);
    x.thump(0.0, 45.0, 200.0, -7.0, BOTH);
    x.crack(180.0, 60.0, 600.0, -16.0, RIGHT); // glass and metal
    x.motors(0, 900, 650, 1.0, 0.9);
    add("choque de auto", x);

    let mut x = Imitation::new(3_200);
    x.crack(0.0, 300.0, 150.0, -5.0, BOTH);
    x.thump(0.0, 35.0, 450.0, -6.0, BOTH);
    x.motors(0, 2_400, 1_900, 1.0, 0.7);
    add("explosión cerca", x);

    let mut x = Imitation::new(4_400);
    x.hum(0.0, 4_400.0, 32.0, 2.5, -30.0);
    for k in 0..4 {
        x.hum(600.0 + k as f32 * 900.0, 1_000.0 + k as f32 * 900.0, 55.0, 6.0, -24.0); // revs
    }
    x.motors(0, 4_400, 300, 0.12, 0.0);
    add("motor de auto: ralentí y acelerones", x);

    let mut x = Imitation::new(5_000);
    let mut at = 0.0;
    while at < 4_700.0 {
        // A gallop: three hooves close together, then a pause.
        for (i, gap) in [0.0f32, 70.0, 140.0].into_iter().enumerate() {
            let side = if i % 2 == 0 { LEFT } else { RIGHT };
            x.thump(at + gap, 120.0, 18.0, -20.0 - i as f32 * 2.0, side);
            x.crack(at + gap, 3.0, 600.0, -30.0, side);
        }
        at += 420.0;
    }
    add("caballo al galope", x);

    let mut x = Imitation::new(4_200);
    for k in 0..8 {
        let side = if k % 2 == 0 { LEFT } else { RIGHT };
        x.thump(k as f32 * 520.0, 95.0, 14.0, -32.0, side);
    }
    add("pasos caminando", x);

    let mut x = Imitation::new(6_000);
    let mut at = 0.0f32;
    while at < 5_800.0 {
        let level = -42.0 + (x.noise() + 1.0) * 9.0;
        let side = if x.noise() > 0.0 { LEFT } else { RIGHT };
        x.crack(at, 1.5, 1_400.0, level, side);
        at += 15.0 + (x.noise() + 1.0) * 30.0;
    }
    add("lluvia", x);

    let mut x = Imitation::new(4_000);
    x.hum(0.0, 3_800.0, 160.0, 9.0, -34.0);
    x.motors(0, 3_800, 400, 0.0, 0.18);
    add("trueno lejano y viento", {
        x.thump(1_200.0, 30.0, 700.0, -16.0, BOTH);
        x.motors(1_200, 1_800, 1_400, 0.6, 0.0);
        x
    });

    out
}

/// The calibration signals: what each part of the path does, without the
/// title's sounds.
fn built_in() -> Vec<Item> {
    let mut steps = Vec::new();
    for level in [-42.0, -36.0, -30.0, -24.0, -18.0, -12.0, -6.0, 0.0] {
        steps.extend(tone(150.0, db(level), 400));
        steps.extend(silence(350));
    }
    let sweep = {
        let n = 5 * RATE as usize;
        let mut phase = 0f32;
        (0..n)
            .map(|i| {
                let t = i as f32 / n as f32;
                let hz = 40.0 * (1_000f32 / 40.0).powf(t);
                phase = (phase + hz / RATE as f32).fract();
                let edge = ((i.min(n - 1 - i)) as f32 / 240.0).min(1.0);
                let s = db(-18.0) * edge * (2.0 * std::f32::consts::PI * phase).sin();
                [s, s]
            })
            .collect()
    };
    let motor = |heavy: bool| {
        let mut events = Vec::new();
        for (i, part) in [0.25f32, 0.5, 0.75, 1.0].into_iter().enumerate() {
            let speed = (part * 65_535.0) as u16;
            let (low, high) = if heavy { (speed, 0) } else { (0, speed) };
            events.push((i as u32 * 1_300, Event::Rumble(low, high)));
            events.push((i as u32 * 1_300 + 1_000, Event::Rumble(0, 0)));
        }
        Clip { audio: Vec::new(), events }
    };
    let demo = super::playstation::demo_triggers();
    vec![
        Item {
            name: "Escalera de háptica: 150 Hz de -42 a 0 dB, de a 6 dB (antes de la ganancia, como los sonidos del juego)".into(),
            clip: Ok(Clip { audio: steps, events: Vec::new() }),
        },
        Item {
            name: "Barrido de háptica: de 40 Hz a 1 kHz en 5 s, a -18 dB".into(),
            clip: Ok(Clip { audio: sweep, events: Vec::new() }),
        },
        Item {
            name: "Motor pesado (izquierdo): 25, 50, 75 y 100 %, 1 s cada uno".into(),
            clip: Ok(motor(true)),
        },
        Item {
            name: "Motor liviano (derecho): 25, 50, 75 y 100 %, 1 s cada uno".into(),
            clip: Ok(motor(false)),
        },
        Item {
            name: "Gatillos: el freno del juego en L2 y el rifle en R2, 6 s (apretalos)".into(),
            clip: Ok(Clip {
                audio: Vec::new(),
                events: vec![(0, Event::Triggers(demo)), (6_000, Event::Triggers(Triggers::default()))],
            }),
        },
    ]
}

/// The clips under `paths` (files, or folders searched through), in name order.
fn clips(paths: &[PathBuf]) -> Vec<Item> {
    fn walk(path: &Path, out: &mut Vec<PathBuf>) {
        if path.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    walk(&entry.path(), out);
                }
            }
        } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")) {
            out.push(path.to_path_buf());
        }
    }
    let mut files = Vec::new();
    for path in paths {
        walk(path, &mut files);
    }
    files.sort();
    files
        .into_iter()
        .map(|wav| {
            let name = wav.display().to_string();
            let clip = std::fs::read(&wav)
                .map_err(|e| e.to_string())
                .and_then(|b| parse_wav(&b))
                .map(|audio| Clip {
                    audio,
                    events: std::fs::read_to_string(wav.with_extension("txt"))
                        .map(|t| parse_events(&t))
                        .unwrap_or_default(),
                });
            Item { name, clip }
        })
        .collect()
}

/// Sets what a change asks for on every open pad.
#[cfg(windows)]
fn apply(event: &Event) {
    match *event {
        Event::Rumble(low, high) => super::playstation::rumble_all(low, high),
        Event::Triggers(t) => super::playstation::set_lab_triggers(t),
    }
}

/// Plays `clip` in real time: its sound into the ring a mixer frame at a
/// time (frames of silence are skipped, as the title's mixer skips a quiet
/// group), its changes at their times; then everything off.
#[cfg(windows)]
fn play(clip: &Clip) {
    let length = clip.length() + Duration::from_millis(50);
    let step = Duration::from_secs_f64(FRAME as f64 / f64::from(RATE));
    let start = Instant::now();
    let mut next_event = 0;
    let mut frame = 0usize;
    loop {
        let due = start + step * frame as u32;
        let now = Instant::now();
        if due > now {
            std::thread::sleep(due - now);
        }
        let elapsed = u32::try_from(start.elapsed().as_millis()).unwrap_or(u32::MAX);
        while next_event < clip.events.len() && clip.events[next_event].0 <= elapsed {
            apply(&clip.events[next_event].1);
            next_event += 1;
        }
        let from = frame * FRAME;
        if from < clip.audio.len() {
            let part = &clip.audio[from..(from + FRAME).min(clip.audio.len())];
            if part.iter().any(|s| s[0] != 0.0 || s[1] != 0.0) {
                let mut left = [0f32; FRAME];
                let mut right = [0f32; FRAME];
                for (i, s) in part.iter().enumerate() {
                    left[i] = s[0];
                    right[i] = s[1];
                }
                super::haptics::feed(&left, &right);
            }
        }
        frame += 1;
        if start.elapsed() >= length {
            break;
        }
    }
    apply(&Event::Rumble(0, 0));
    apply(&Event::Triggers(Triggers::default()));
    std::thread::sleep(Duration::from_millis(300));
}

/// The gain to play with: `gain_db`, else `LARP_HAPTICS_GAIN_DB`, else the
/// F10 menu's (`LARP_DATA_DIR`'s settings of the title), else +8 dB.
fn lab_gain(gain_db: Option<f32>) -> (f32, &'static str) {
    if let Some(db) = gain_db {
        return (db, "--gain-db");
    }
    if let Some(db) = std::env::var("LARP_HAPTICS_GAIN_DB").ok().and_then(|v| v.trim().parse().ok()) {
        return (db, "LARP_HAPTICS_GAIN_DB");
    }
    if let Some(data) = std::env::var_os("LARP_DATA_DIR") {
        let settings = PathBuf::from(data).join("7952987A").join("settings.ini");
        if let Some(db) = crate::settings::menu_value(&settings, "haptics_gain").and_then(|v| v.parse().ok()) {
            return (db, "el menú F10");
        }
    }
    (8.0, "el valor por defecto")
}

/// `larp haptics-test`: plays clips and calibration signals on the pad.
#[cfg(windows)]
pub fn run(paths: &[PathBuf], gain_db: Option<f32>) -> Result<(), String> {
    use std::io::{BufRead, Write};
    let (gain, from) = lab_gain(gain_db);
    // Before the pads open: a pad on Bluetooth gets its stream only if the
    // haptics are on when its reader starts.
    super::haptics::start_for_lab(gain);
    println!("Buscando el DualSense (USB o Bluetooth)...");
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut states = Vec::new();
    loop {
        super::playstation::pads_into(&mut states);
        if !states.is_empty() {
            break;
        }
        if Instant::now() > deadline {
            super::haptics::stop();
            return Err("no encontré ningún mando de PlayStation: conectalo (USB o Bluetooth) y probá de nuevo".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    // Let the pad settle (and the USB endpoint be found).
    std::thread::sleep(Duration::from_millis(1_500));
    println!("Ganancia: {gain:+.0} dB ({from}). Compresor: {}.", if super::haptics::dynamics_on() { "prendido" } else { "apagado (LARP_HAPTICS_DYNAMICS=0)" });
    let mut items = built_in();
    let calibration = items.len();
    items.extend(imitations());
    let recorded = clips(paths);
    let had_clips = !recorded.is_empty();
    items.extend(recorded);
    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        println!();
        for (i, item) in items.iter().enumerate() {
            let note = match &item.clip {
                Ok(clip) => format!("{:.1} s", clip.length().as_secs_f32()),
                Err(e) => format!("no se puede: {e}"),
            };
            println!("{:>3}  {}  ({note})", i + 1, item.name);
        }
        if !had_clips {
            println!("     (sin grabaciones: jugá con .\\play-larp.ps1 -GrabarHaptica para tenerlas)");
        }
        print!("Número para probar, varios con espacios (3 5 7), t para todas las imitaciones y grabaciones, q para salir: ");
        let _ = std::io::stdout().flush();
        line.clear();
        if stdin.lock().read_line(&mut line).map_or(true, |n| n == 0) {
            break;
        }
        let answer = line.trim();
        if answer.eq_ignore_ascii_case("q") {
            break;
        }
        let chosen: Vec<usize> = if answer.eq_ignore_ascii_case("t") {
            (calibration..items.len()).collect()
        } else {
            answer
                .split_whitespace()
                .filter_map(|w| w.parse::<usize>().ok())
                .filter(|n| (1..=items.len()).contains(n))
                .map(|n| n - 1)
                .collect()
        };
        if chosen.is_empty() {
            println!("No entendí \"{answer}\".");
            continue;
        }
        for i in chosen {
            let item = &items[i];
            match &item.clip {
                Ok(clip) => {
                    println!("> {}  {}", i + 1, item.name);
                    play(clip);
                }
                Err(e) => println!("> {} no se puede: {e}", i + 1),
            }
        }
    }
    super::playstation::stop_rumble();
    super::haptics::stop();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wav_reads_back_as_written() {
        let audio = vec![[0.5, -0.25], [0.0, 1.0], [-1.0, 0.125]];
        assert_eq!(parse_wav(&wav_bytes(&audio)).unwrap(), audio);
    }

    #[test]
    fn a_16_bit_mono_wav_goes_to_both_sides() {
        let mut bytes = wav_bytes(&[]);
        // Make it PCM, mono, 16 bits, and give it two samples.
        bytes[20..22].copy_from_slice(&1u16.to_le_bytes());
        bytes[22..24].copy_from_slice(&1u16.to_le_bytes());
        bytes[34..36].copy_from_slice(&16u16.to_le_bytes());
        bytes[40..44].copy_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&16_384i16.to_le_bytes());
        bytes.extend_from_slice(&(-32_768i16).to_le_bytes());
        assert_eq!(parse_wav(&bytes).unwrap(), vec![[0.5, 0.5], [-1.0, -1.0]]);
    }

    #[test]
    fn a_wav_at_another_rate_is_refused() {
        let mut bytes = wav_bytes(&[[0.0, 0.0]]);
        bytes[24..28].copy_from_slice(&44_100u32.to_le_bytes());
        assert!(parse_wav(&bytes).unwrap_err().contains("44100"));
        assert!(parse_wav(b"not a wav").is_err());
    }

    #[test]
    fn events_read_back_as_written_and_junk_is_left_out() {
        let mut t = Triggers::default();
        t.left = [0x21, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0xFF];
        let events = vec![(0, Event::Rumble(0, 0)), (120, Event::Triggers(t)), (300, Event::Rumble(65_535, 12))];
        let text = events_text(&events);
        assert_eq!(parse_events(&text), events);
        let extra = format!("{text}oops\r\n5 rumble x y\r\n7 triggers 00 11\r\n");
        assert_eq!(parse_events(&extra), events);
        // Out of order: sorted.
        assert_eq!(
            parse_events("50 rumble 1 2\n10 rumble 3 4\n"),
            vec![(10, Event::Rumble(3, 4)), (50, Event::Rumble(1, 2))]
        );
    }

    #[test]
    fn the_recorder_writes_a_clip_with_its_sound_and_the_gap_in_it() {
        let dir = std::env::temp_dir().join(format!("larp-haptics-record-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (send, receive) = std::sync::mpsc::sync_channel(64);
        let thread = {
            let dir = dir.clone();
            std::thread::spawn(move || record(&dir, &receive))
        };
        let start = Instant::now();
        let step = Duration::from_secs_f64(FRAME as f64 / f64::from(RATE));
        // Two frames of sound, then (after a gap of 100 ms) one more.
        for (i, at) in [start + step, start + step * 2, start + step * 2 + Duration::from_millis(100)]
            .into_iter()
            .enumerate()
        {
            let mut frame = Box::new([[0f32; 2]; FRAME]);
            frame[10] = [0.5, -0.5 - i as f32 * 0.1];
            send.send(Message::Frame(frame, at)).unwrap();
        }
        let (done, wait) = std::sync::mpsc::sync_channel(1);
        send.send(Message::Flush(done)).unwrap();
        wait.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(send);
        thread.join().unwrap();
        let wav = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|e| e == "wav"))
            .expect("a clip");
        let audio = parse_wav(&std::fs::read(&wav).unwrap()).unwrap();
        let loud: Vec<usize> = audio.iter().enumerate().filter(|(_, s)| s[0] != 0.0).map(|(i, _)| i).collect();
        assert_eq!(loud.len(), 3, "the three sounds");
        assert_eq!(loud[1] - loud[0], FRAME, "back to back");
        assert!(loud[2] - loud[1] > FRAME + 4_000, "the gap kept as silence: {loud:?}");
        let events = parse_events(&std::fs::read_to_string(wav.with_extension("txt")).unwrap());
        assert_eq!(events[0], (0, Event::Rumble(0, 0)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_imitations_sound_at_play_levels_and_stop_their_motors() {
        let all = imitations();
        assert_eq!(all.len(), 12);
        for item in &all {
            let clip = item.clip.as_ref().unwrap();
            let peak = clip.audio.iter().map(|s| s[0].abs().max(s[1].abs())).fold(0.0, f32::max);
            assert!(peak > db(-46.0) && peak < db(3.0), "{}: peak {peak}", item.name);
            assert!(clip.events.windows(2).all(|w| w[0].0 <= w[1].0), "{}: changes in order", item.name);
            assert_eq!(clip.events.last().map(|e| e.1), Some(Event::Rumble(0, 0)), "{}: motors stop", item.name);
            assert!(clip.length() < Duration::from_secs(8));
        }
        // The light ones stay light, the loud ones loud.
        let peak_of = |name: &str| {
            let clip = all.iter().find(|i| i.name.contains(name)).unwrap().clip.as_ref().unwrap();
            clip.audio.iter().map(|s| s[0].abs()).fold(0.0, f32::max)
        };
        assert!(peak_of("lluvia") < db(-20.0));
        assert!(peak_of("pasos") < db(-25.0));
        assert!(peak_of("explosión") > db(-10.0));
    }

    #[test]
    fn a_clip_lasts_its_sound_or_its_last_change() {
        let clip = Clip { audio: silence(500), events: vec![(0, Event::Rumble(1, 1)), (900, Event::Rumble(0, 0))] };
        assert_eq!(clip.length(), Duration::from_millis(900));
        let clip = Clip { audio: silence(1_500), events: Vec::new() };
        assert_eq!(clip.length(), Duration::from_millis(1_500));
    }

    #[test]
    fn the_calibration_tones_step_6_db_and_start_and_end_quiet() {
        let t = tone(150.0, 0.5, 400);
        assert_eq!(t.len(), 19_200);
        assert!(t[0][0].abs() < 1e-6 && t[t.len() - 1][0].abs() < 0.01);
        let peak = t.iter().map(|s| s[0].abs()).fold(0.0, f32::max);
        assert!((peak - 0.5).abs() < 0.01);
        let items = built_in();
        assert_eq!(items.len(), 5);
        assert!(items.iter().all(|i| i.clip.as_ref().is_ok_and(|c| c.length() > Duration::ZERO)));
    }
}
