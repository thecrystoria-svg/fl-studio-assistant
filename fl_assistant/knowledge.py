"""Comprehensive, token-efficient Audio Engineering, FL Studio, Physics, DJ, Instrument & Distribution Knowledge Engine."""

from __future__ import annotations

from typing import Any

KNOWLEDGE_BASE: dict[str, dict[str, Any]] = {
    "physics_of_sound_and_air": {
        "title": "Physics of Sound, Air, Waves & Psychoacoustics",
        "summary": "Physical laws of sound propagation in air, phase, room modes, SBIR, Haas effect, and human hearing.",
        "sections": {
            "air_and_waves": [
                "Speed of sound in air: c = 331.3 * sqrt(1 + T_C / 273.15) (~343.2 m/s at 20C). Wavelength lambda = c / f (40 Hz = 8.58 m; 10 kHz = 3.4 cm).",
                "Inverse-square law: in free air, doubling distance drops SPL by 6.02 dB. Indoors, reverberant room buildup takes over past Critical Distance.",
                "Diffraction: low frequencies bend around walls/heads; high frequencies beam directionally and absorb easily.",
            ],
            "phase_and_room_acoustics": [
                "Comb filtering: mixing a delayed copy dt creates cancellation notches at f_k = (2k+1)/(2*dt). Always check mono sum.",
                "SBIR boundary null: sound bouncing off a wall distance d behind speakers/mic cancels at f = c/(4*d). Place porous traps at quarter-wave or leave air gap.",
                "Room modes: parallel walls resonate at f = (c/2)*sqrt((nx/L)^2+(ny/W)^2+(nz/H)^2). Below Schroeder freq (~150-300 Hz), small rooms need corner bass traps + headphone verification.",
                "Haas effect: 5-35 ms delay fuses into wider stereo image; >40-50 ms sounds like distinct echo.",
            ],
            "hearing_and_digital": [
                "Fletcher-Munson / ISO 226: ears are most sensitive at 2-5 kHz and lose bass sensitivity at low volume. Check mixes both quietly and at ~75-80 dB SPL.",
                "Nyquist & bit depth: fs > 2*f_max (44.1/48 kHz covers 20 Hz-20 kHz); 24-bit PCM provides ~146 dB dynamic range.",
            ],
        },
    },
    "fl_studio_architecture": {
        "title": "FL Studio Architecture, Signal Flow & Stock Plugins",
        "summary": "Complete FL Studio routing, recording modes, shortcuts, and stock plugin workflows.",
        "sections": {
            "signal_flow_and_recording": [
                "Flow: Channel Rack -> Mixer Insert (Ctrl+L) -> Submix/Send Buses -> Master (0) -> Audio Interface.",
                "Never leave instruments on Master ('---'). Route each sound to its own Mixer Insert for EQ, compression, and sidechaining.",
                "Playlist Audio Track recording: Right-click Playlist track -> Track Mode -> Audio Track -> pick Mixer Insert -> select MONO mic input ('In 1') -> Arm -> Record + Play.",
                "Edison recording: load Edison on an armed input insert (disconnect track from Master if using hardware Direct Monitor) to loop-record takes cleanly.",
            ],
            "stock_plugins_map": {
                "Fruity Parametric EQ 2": "7-band EQ + spectrum. Band 1 HPF steep 4/8 removes rumble; Band 3-4 cuts 200-400 Hz mud; Band 5-6 boosts/tames 2-5 kHz; Band 7 air shelf.",
                "Fruity Limiter": "Limiter + Compressor + Sidechain. Master CEIL -1.0 dBTP; Sidechain via Mixer 'Sidechain to this track' -> COMP tab -> right-click SIDECHAIN box.",
                "Fruity Compressor": "Clean channel/bus compressor (vocals 3:1-4:1, 10-20 ms attack, 60-120 ms release).",
                "Maximus": "3-band compressor/saturator/stereo tool. Turn LOW band Stereo Separation 100% Merged (Mono) to lock sub-bass.",
                "Fruity Soft Clipper / WaveShaper": "Soft-clip transient peaks and add warm 2nd/3rd harmonics so 808s/drums translate on small speakers.",
                "Fruity Reeverb 2 & Delay 3": "Always set Reverb Low Cut 150-250 Hz, High Cut 5-7 kHz, and Pre-delay 15-35 ms so vocals stay upfront.",
                "Fruity Stereo Shaper & Balance": "Balance for gain automation (keeps faders free); Stereo Shaper for Mid/Side & phase checks.",
                "Patcher, Gross Beat, Edison, NewTone, Pitcher": "Patcher for parallel FX chains; Gross Beat for sidechain/half-time; NewTone/Pitcher for vocal pitch; Edison for de-noising/slicing.",
            },
        },
    },
    "instruments_and_sound_design": {
        "title": "Instruments, Synthesis & Frequency Allocation",
        "summary": "Exact frequency ranges, FL Studio synth/sampler picks, and mixing rules per instrument.",
        "sections": {
            "drums_and_bass": [
                "Kick: punch 55-90 Hz, boxiness cut 250-400 Hz (-3 dB), beater click 2.5-5 kHz. Keep dead center (Mono). Stock: FPC, Drumaxx, BassDrum, 3xOsc.",
                "808 / Sub Bass: fundamental 30-65 Hz, phone-speaker harmonic zone 100-250 Hz (add subtle WaveShaper/Blood Overdrive!), keep <120 Hz mono. Sidechain or frequency-carve vs Kick.",
                "Snare / Clap: body 150-250 Hz, crack 1.5-4 kHz, crispness 6-10 kHz. HPF <100 Hz. Stock: FPC, Slicex.",
                "Hi-Hats & Cymbals: HPF 300-500 Hz; tame harsh 5-8 kHz resonances; pan ±15-35% and vary velocity ±15% for groove.",
            ],
            "vocals_and_melodic": [
                "Lead Vocal: HPF 80-100 Hz, warmth 150-220 Hz, mud cut 250-400 Hz, presence 2.5-5 kHz, sibilance de-ess 5-8 kHz, air 10-14 kHz. Keep lead vocal centered.",
                "Piano & Keys: full range 80 Hz-12 kHz. HPF 90-140 Hz in busy mixes and dip 250-450 Hz so vocals cut through. Stock: FLEX, FL Keys, Sytrus.",
                "Acoustic & Electric Guitar: acoustic body 120-250 Hz, pick clarity 2.5-5 kHz; electric midrange bite 800 Hz-3.5 kHz, HPF <100 Hz, pan doubled rhythm takes L/R 70-100%.",
                "Strings, Brass & Pads: lush pads occupy 200 Hz-4 kHz—carve 250-500 Hz & 2-3 kHz pocket for vocals, pan wide with Stereo Shaper/Chorus. Stock: FLEX, Harmor, Sakura, Sytrus.",
            ],
        },
    },
    "dj_and_live_performance": {
        "title": "DJ Mixing, Transitions, Harmonic Camelot & Live FL Performance",
        "summary": "Beatmatching, phrasing, Camelot harmonic mixing, EQ swaps, anti-redline gain, and FL Performance Mode.",
        "sections": {
            "dj_transitions_and_harmony": [
                "Phrase matching: match 8/16/32-bar song boundaries (intro of Track B starts at outro/break of Track A) so drops hit cleanly.",
                "EQ-Swap Rule: NEVER leave both tracks' Low EQ at 12 o'clock together—swap Bass instantaneously or smoothly over 8-16 bars to avoid low-end mud and phase cancellation.",
                "Harmonic Mixing (Camelot Wheel): stay on same key (8A->8A), move ±1 step (8A->9A/7A), or switch relative minor/major (8A<->8B) for smooth harmonic blends.",
                "Filter & Loop Transitions: use gentle HPF sweep on outgoing track or loop an 8-beat clean percussion intro while bringing incoming track up.",
            ],
            "club_gain_and_fl_performance": [
                "Anti-Redline Rule: keep channel trim peaking in green/yellow (-6 to 0 dBVU), NEVER redline—club system limiters clamp redlining signals harder, making your set sound quieter and distorted.",
                "FL Studio Performance Mode: Playlist Menu -> Performance Mode (Ctrl+P) turns Playlist columns into Ableton-style live clip pads triggerable by MIDI pads.",
                "DJ Set Mastering: normalize/level transitions evenly, apply gentle glue compression (1.5:1), and limit to -1.0 dBTP for clean MP3/WAV playback on CDJs/club PAs.",
            ],
        },
    },
    "complete_plugin_skills": {
        "title": "When, Why & How to Use Every Plugin Type (and Mistakes to Avoid)",
        "summary": "Decision guide for EQ, compression, multiband, saturation, reverb, delay, stereo, and pitch plugins.",
        "sections": {
            "plugin_decision_rules": [
                "Subtractive EQ BEFORE Compression: cut rumble/mud first so the compressor doesn't pump on unwanted bass energy.",
                "Serial Compression > 1 Heavy Compressor: use a fast compressor (1-5 ms attack) catching 3 dB peaks + a slow compressor (15-30 ms attack) leveling 2-3 dB smoothly.",
                "Multiband Compression (Maximus): use ONLY when one frequency range (e.g. heavy bass or harsh vocal sibilance) misbehaves dynamically; otherwise regular EQ + single-band comp sounds more natural.",
                "Saturation / Clipping (WaveShaper / Soft Clipper): use to tame sharp drum spikes transparently and add midrange harmonics for small speakers—don't over-drive into fuzzy static.",
                "Reverb vs Delay for Depth: Delay creates space without washing out lyrics; Reverb pushes elements back. Always HPF reverb returns (>180 Hz) and add 15-35 ms pre-delay.",
                "Stereo Widening (Stereo Shaper / Chorus): widen highs/pads ONLY; widening bass/kick/lead vocal causes mono phase cancellation.",
            ],
        },
    },
    "music_theory_and_composition": {
        "title": "Music Theory, Scales, Chords, Rhythm & Songwriting",
        "summary": "Practical scales, chord progressions, voicings, groove rules, and genre templates.",
        "sections": {
            "theory_essentials": [
                "Scales & Moods: Major = bright/uplifting; Natural Minor = emotional/modern pop & rap; Harmonic Minor (raised 7th) = dark/cinematic trap; Dorian (raised 6th) = soulful R&B/house; Phrygian (flat 2nd) = tense drill/EDM.",
                "Chord Progression Anchor: 4-chord loops work via Tension -> Release (e.g., i-VI-III-VII in minor, I-V-vi-IV in pop). Invert chord notes so top notes move smoothly by step (voice leading).",
                "Groove & Humanization: combine straight kick/snare backbone with swung hats/percs (15-25% swing in House/Boom-Bap), velocity arcs, and syncopated bass rests.",
                "Melody Register Rule: if vocal sits in C4-G5, write counter-melodies either higher with sparse rhythm or lower in C3-B3 so they never fight.",
            ],
        },
    },
    "recording_engineering": {
        "title": "Recording Setup, Drivers, Mic Technique & Gain Staging",
        "summary": "Hardware wiring, ASIO latency settings, phantom power, and clean dry vocal/instrument capture.",
        "sections": {
            "recording_checklist": [
                "Match sample rate everywhere (Windows Sound + Interface + FL F10 Audio -> all 44.1 kHz or all 48 kHz).",
                "Buffer size: 64-128 samples (<10 ms round-trip) when recording live vocals/guitar; 512-2048 samples when mixing.",
                "+48V Phantom Power ONLY for condenser mics (turn on AFTER plugging XLR, off BEFORE unplugging). Dynamic mics usually don't use +48V.",
                "Gain staging: set interface preamp so loudest chorus hits -12 to -6 dBFS peak (never clip 0 dBFS!). Pop shield 5 cm from mic, singer 15-20 cm back, closed-back headphones with speakers muted.",
            ],
        },
    },
    "production_and_arrangement": {
        "title": "Production, Arrangement & Frequency Pocket Carving",
        "summary": "Building clean beats and songs with 3-element focus and zero frequency mud.",
        "sections": {
            "arrangement_rules": [
                "3-Element Focus Rule: listeners track ~3 foreground elements at once (Drums/Groove + Bass/Harmony + Vocal/Lead). Pull back busy instruments during verses.",
                "Frequency Pocket Carving: Sub/808 owns 30-60 Hz, Kick owns 55-90 Hz, Bass warmth 60-180 Hz, Pads/Keys carved around 250-450 Hz & 2-4 kHz so Vocal dominates.",
                "Dynamic Contrast: drop kick/bass for 2-4 beats before chorus/drop, add risers/reverse cymbals, vary drum density every 8 bars.",
            ],
        },
    },
    "mixing_engineering": {
        "title": "Mixing Order of Operations (Balance, EQ, Compression, Space)",
        "summary": "Reliable 6-step mix workflow from rough fader balance to mono-compatible stereo mix.",
        "sections": {
            "mixing_steps": [
                "1. Static Fader Balance: balance Kick, Bass/808, and Vocal/Lead first aiming for ~ -6 dBFS Master peak with NO master limiter yet.",
                "2. Buses & FX Sends: group Drums, Vocals, and Music to buses; use shared Reverb/Delay Aux sends.",
                "3. Subtractive EQ: HPF non-bass tracks (vocals 85-100 Hz, keys/guitars 100-140 Hz, hats 350 Hz); cut 200-400 Hz mud and 2.5-4.5 kHz harshness.",
                "4. Dynamics & Sidechain: level vocals with serial compression + de-ess 5-8 kHz; sidechain Bass/808 gently to Kick.",
                "5. Panning & Depth: center Kick/Snare/808/Lead Vocal; pan guitars/hats/doubles symmetrically; tempo-sync delay & reverb pre-delay.",
                "6. Mono & Quiet Check: check Master at 100% Mono and low volume—fix anything that disappears.",
            ],
        },
    },
    "mastering_engineering": {
        "title": "Mastering Chain, LUFS Loudness & Export Standards",
        "summary": "Final tonal polish, glue, true-peak limiting (-1.0 dBTP), and streaming/club loudness targets.",
        "sections": {
            "master_workflow": [
                "Pre-master check: mix should peak around -6 dBFS with zero clipping and solid tonal balance.",
                "Master Chain: (1) Gentle corrective Parametric EQ 2 (±1-2 dB), (2) Glue Compressor / Maximus (1-2 dB GR + Mono <120 Hz), (3) Subtle harmonic saturation if needed, (4) True-Peak Limiter at -1.0 dBTP ceiling.",
                "Loudness vs Punch: Spotify/YouTube/Apple normalize around -14 to -16 LUFS, while modern commercial releases target -10 to -7.5 LUFS with Crest Factor >= 6 dB.",
                "Export 24-bit WAV (no dither) for masters/distribution; apply Dithering ONLY when down-converting to 16-bit WAV.",
            ],
        },
    },
    "media_translation_and_distribution": {
        "title": "Sounding Consistent Everywhere (Phones, Cars, AirPods, Clubs & Streaming)",
        "summary": "How to guarantee mixes translate identically across all playback systems and media platforms.",
        "sections": {
            "why_systems_differ_and_how_to_translate": [
                "Small-Speaker Law (Phones/Laptops/TV): speakers smaller than 2 inches cannot reproduce <100-120 Hz. Add subtle 2nd/3rd harmonics (WaveShaper/Blood Overdrive) in 100-250 Hz on 808/bass so brains perceive bass via the Missing Fundamental effect.",
                "Midrange Anchor (200 Hz-3 kHz): if snare snap, vocal clarity, and chord balance work in the 200 Hz-3 kHz band, the song translates across AirPods, cars, laptops, and club rigs.",
                "Car & Club Bass Trap: cars exaggerate 50-90 Hz and small rooms create modal booms—compare your low-end against a commercial reference track on studio headphones.",
                "Codec Protection (-1.0 dBTP Ceiling): Spotify Ogg/AAC, YouTube Opus, Apple AAC, and TikTok/MP3 transcodes generate +0.5 to +1.2 dB inter-sample peaks. Keeping True Peak <= -1.0 dBTP prevents ugly digital clipping after upload.",
                "Platform Targets: Spotify/YouTube (-14 LUFS, -1 dBTP), Apple Music (-16 LUFS, -1 dBTP), TikTok/Reels/Shorts (-14 to -9 LUFS, -1 dBTP, strong 150 Hz-4 kHz hook punch), Club/SoundCloud WAV (-9 to -7 LUFS, -1 dBTP, mono <120 Hz), TV/Broadcast EBU R128 (-23 LUFS).",
            ],
        },
    },
    "user_problems_fix_matrix": {
        "title": "Common Studio Problems & Exact Fixes",
        "summary": "Symptom -> root cause -> exact 1-2-3 FL Studio fix for every frequent producer issue.",
        "sections": {
            "symptoms_to_fixes": {
                "Crackling / CPU glitches / Buffer underruns": "Raise ASIO buffer in F10 Audio Settings (512-1024 for mixing), enable Tools -> Macros -> Switch smart disable for all plugins, match Windows & FL sample rates.",
                "No mic audio or recording only in left ear": "Enable Windows Mic Privacy, turn on +48V for condensers, switch Mixer track input to MONO ('In 1', not 'In 1 - In 2'), and arm the Mixer track.",
                "Echo / delay in headphones while singing": "Lower ASIO buffer to 64-128 samples OR mute the FL Mixer vocal insert's send to Master and monitor directly through your audio interface.",
                "Vocals buried or muddy behind beat": "HPF vocal at 90 Hz, cut -3 dB at 250-350 Hz on BOTH vocal and melodic instruments, boost +2 dB around 3-4 kHz on vocal, compress 4-6 dB, and cut reverb lows <200 Hz.",
                "808 / bass disappears on phone speakers": "Add subtle saturation (Fruity WaveShaper / Blood Overdrive) to generate 120-250 Hz harmonics, and ensure sub <120 Hz is 100% Mono in Maximus.",
                "Track sounds quieter than Spotify/YouTube songs": "Your track has stray snare/kick spikes hitting 0 dBFS early. Soft-clip drum transients, tame mud (200-400 Hz), and raise Limiter gain with CEIL at -1.0 dBTP.",
                "Mix sounds awesome in headphones, hollow on speakers": "Over-widened stereo FX causing phase cancellation. Check Master in Mono (Stereo Separation 100% Merged) and dial back Stereo Shaper/Chorus.",
                "Drop / Chorus lacks punch": "Pull pre-chorus volume down -1.5 dB via Fruity Balance automation, tighten kick-to-808 sidechain, and remove unnecessary pads/reverb tail right before bar 1 of the drop.",
            },
        },
    },
}


def list_topics() -> list[dict[str, str]]:
    """Return compact index of all knowledge modules."""
    return [
        {"topic": key, "title": val["title"], "summary": val["summary"]}
        for key, val in KNOWLEDGE_BASE.items()
    ]


def get_topic(topic: str, compact: bool = False) -> dict[str, Any]:
    """Retrieve a knowledge module by key (compact mode trims section formatting for low-token agents)."""
    key = topic.strip().lower()
    if key not in KNOWLEDGE_BASE:
        return {
            "ok": False,
            "code": "TOPIC_NOT_FOUND",
            "message": f"Unknown topic '{topic}'. Available: {', '.join(KNOWLEDGE_BASE.keys())}",
        }
    entry = KNOWLEDGE_BASE[key]
    if compact:
        bullets: list[str] = []
        for sec_val in entry["sections"].values():
            if isinstance(sec_val, list):
                bullets.extend(sec_val)
            elif isinstance(sec_val, dict):
                bullets.extend(f"{k}: {v}" for k, v in sec_val.items())
            else:
                bullets.append(str(sec_val))
        return {"ok": True, "topic": key, "title": entry["title"], "points": bullets[:12]}
    return {"ok": True, "topic": key, **entry}


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "in", "on", "at", "of",
    "for", "and", "or", "with", "my", "me", "i", "you", "we", "how", "what", "why",
    "when", "where", "do", "does", "can", "could", "should", "about", "it", "this",
    "that", "from", "into", "get", "make", "write",
}


def search_knowledge(query: str, limit: int = 5, compact: bool = True) -> dict[str, Any]:
    """Search across all FL Studio, acoustics, instruments, DJ, theory, mixing, mastering, and distribution skills."""
    q = query.strip().lower()
    if not q:
        return {"ok": False, "code": "EMPTY_QUERY", "message": "Provide a non-empty search query."}

    raw_terms = [t.strip(".,?!:;\"'()[]{}") for t in q.split()]
    terms = [t for t in raw_terms if len(t) >= 2 and t not in _STOPWORDS]
    if not terms:
        terms = [t for t in raw_terms if len(t) >= 2]
    if not terms:
        return {"ok": True, "query": query, "count": 0, "results": []}

    matches: list[tuple[int, dict[str, Any]]] = []

    for topic_key, topic_data in KNOWLEDGE_BASE.items():
        for sec_name, sec_content in topic_data["sections"].items():
            entries = (
                sec_content
                if isinstance(sec_content, list)
                else [f"{k}: {v}" for k, v in sec_content.items()]
                if isinstance(sec_content, dict)
                else [str(sec_content)]
            )
            for item in entries:
                hay = f"{topic_key} {topic_data['title']} {sec_name} {item}".lower()
                score = sum(1 for t in terms if t in hay)
                if score > 0:
                    entry = {"topic": topic_key, "guidance": item} if compact else {
                        "score": score,
                        "topic": topic_key,
                        "section": sec_name,
                        "guidance": item,
                    }
                    matches.append((score, entry))

    matches.sort(key=lambda pair: pair[0], reverse=True)
    capped = [m[1] for m in matches[: max(1, min(limit, 20))]]
    return {
        "ok": True,
        "query": query,
        "count": len(matches),
        "results": capped,
    }
