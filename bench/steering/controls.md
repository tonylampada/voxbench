## Control map for this build

The stock port 8897 adapter exposes a voice, language and integer `params.seed` (0–2147483647, default 42). It accepts speed 1 only. For this experiment the isolated container published the native GGML API on loopback 8897 instead. No production adapter changes.

**At startup** load one `steer.gguf` beside the backbone or pass `--steer PATH`. The SGLang launcher calls its JSON equivalent `STEER_BUNDLE` / `--steer-bundle`. Launch with at least two batch slots for CFG. Model, decoders, optional encoders, accent adapters, alignment heads, maximum frames and available direction sets depend on startup assets. Only keep2_plain and the speaker encoder were installed here. The pinned PTQ backbone and the steering fits use different training checkpoints.

**Per request** on `POST /v2/generate`, send e.g. `"controls":{"expressive.expressive":3,"delivery.loud":0.8}`. All 65 IDs accept finite signed doses, zero off, no published hard magnitude cap. The ranges below are the studio sliders reported by this server's `GET /v2/controls`, before any client calibration. A direction without a slider still accepts a raw dose. The server applies no calibration. Names after a group prefix each form a separate dotted ID.

| Embedding directions | Studio range |
|---|---|
| identity.gender, identity.age, pitch.pitch, pitch.pitch_range | −3…3 |
| texture.deep, shrill, husky, raspy, soft, authoritative | 0…6 |
| room.clean | −4…6 |
| accents_en.american, british, scottish, irish, welsh, australian, indian | 0…2 |
| accents_l1.hin, spa, fra, por, deu, vie, pol | 0…2 |
| mandarin.cmn | 0…1.5, paired with mandarin_hidden.cmn at one third |

These move a normalized speaker vector in embedding mode. The following act on generated frames in either speaker mode.

| Hidden directions | Studio range |
|---|---|
| delivery.whisper, delivery.loud | projection −3…4 sends whisper 0…3 on the negative side, loud 0…4 on the positive side |
| delivery.tempo, delivery.conversational | pace −3…3, chatty −5…5 |
| expressive.expressive, disfluency.disfluent | lively −16…16, hesitant −8…20 |
| mood.valence, mood.arousal | −6…6 |
| emphasis_nv_nodur.emphasis | emphasis slider 0…6 sends 4× this dose plus 1× mood.arousal |
| emotions.angry, happy | 0…6 |
| emotions.sad, serene | 0…8 |
| emotions.scared, confused | 0…14 and 0…4 respectively |
| mandarin_hidden.cmn | 0…0.5 through the paired slider |
| delivery.pitch, mood.dominance, mood.loudness, mood.tempo, mood.clarity, mood.articulation | raw only |
| emotions.fearful, disgusted, surprised, adoring, content, cute, desirous, disappointed, distressed, embarrassed, ecstatic, guilty, interested, pained, proud, realizing, relieved | raw only |

**Placement.** Use `control_spans` with start inclusive and end exclusive in Unicode code points within the text, hidden doses only. `control_span_follow=rate` estimates position using positive `control_span_rate` in frames per character (default 1), adjusted for timing. The reading option needs LACI heads (lead 0…8, lag −4…8). None loaded. LACI rollback is off and incompatible with CFG. This exact bundle reports `steer_release=null`, so global doses stay constant. A compatible replacement allows `steer_hold` 0…1 after `steer_onset_seconds` and `steer_ramp_seconds` (each 0…600). Here hold below 1 fails.

**Conditioning.** Send `condition_values` by name or in table order. Values fall into buckets by counting edges ≤ input, saturating at the ends. Explicit integer `condition_buckets` take priority per field. Omission means unknown.

| Field | First to last edge | Bucket IDs | Unknown |
|---|---|---|---|
| loudness | −29.778…−15.967 LUFS | 0…9 | 10 |
| fmax | 8437.5…19945.3 Hz | 0…9 | 10 |
| speaking_rate | 6.546…29.25 UTF-8 bytes/s | 0…29 | 30 |

**Sampling and guidance.** All per request. The sampler has loose schema bounds. These are useful domains from the implementation.

| Field | Default | Effective range |
|---|---|---|
| seed | null | 0…4294967295 |
| temperature | 0.75 | positive, ≤0 greedy |
| topk | 80 | positive integers below vocabulary size, otherwise off |
| top_p | 0.69 | strictly between 0 and 1, otherwise off |
| min_p | 0 | 0…1, 0 off, >1 falls back to greedy |
| repetition_penalty | 2.4 | positive, 1 off |
| repetition_window | 96 | nonnegative integer history length |
| repetition_codebooks | 6 | 0…10 useful, 0 off |
| speaker_cfg_scale | 1 | ≥0, 1 off, requires a speaker prompt |
| controls_cfg_scale | 1 | numeric, no schema bounds, 1 off, needs hidden steering and speaker embedding for effect |

Pick one CFG at a time. Speaker guidance contrasts against no speaker and unknown conditions. Control guidance contrasts against the same speaker without the hidden steering.

**Other request fields that affect the sound or timing**

- `language` (default en_us, here en_us or pt_br), `text_normalization` boolean (on). Literal emotion tags have no special meaning. This checkpoint lacks phoneme, start and pause rows, so no `start_immediately`, pause markers or short-text padding (`short_text` auto/off).
- `speaker_mode` embedding (192 dimensions, cached ID or inline) or reference (default upstream, up to 900 frames of codes, needs precomputed codes or additional encoders). Blend two embedding IDs with `speaker_blend_t` 0…1. Separate `accent` and numeric `accent_strength` (default 1, no stated cap) require installed adapters. None here.
- `silence_prefill_frames` 0…30 at 15 Hz (default 3). `decode_context` boolean off, reference only, `decode_context_frames` default 30, 0 uses default, up to 450. `max_tokens` positive, capped at startup maximum (1500 lab, 9000 adapter) and available context.
- `decoder` from installed list, `headroom_db` 0…24 (here 3), `fade_out_ms` nonnegative (0 off). `stream` true/false, `stream_decode` prefix/whole, `stream_codebooks` 1…10 (default 1), `stream_codebooks_scope` first/all (default first). Prefix defaults at launch use 1 initial frame, doubling to 15, zero holdback. Streaming returns float PCM. Buffered output also supports WAV.

Verified against the running lab's controls and capabilities, the [pinned GGML README](https://github.com/Zyphra/ZONOS3-Mini/blob/77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74/servers/ggml/README.md), [guide](https://github.com/Zyphra/ZONOS3-Mini/blob/77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74/docs/guide.md), [schema](https://github.com/Zyphra/ZONOS3-Mini/blob/77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74/servers/api/openapi.yaml), [sampler](https://github.com/Zyphra/ZONOS3-Mini/blob/77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74/servers/ggml/src/zonos3-sampler.cpp) and [model snapshot](https://huggingface.co/Zyphra/ZONOS3-Mini/tree/2921b8821772b0bd10a04456863d21abf9d2f283/gguf).
