# ZONOS3-Mini · Behind the bakery counter

**Try Lift first.** Compare Matilda's default with Lift at “He laughed”, then play the VoxCPM2 version. Lift widened the pitch span on every voice. Matilda went from 6.9 to 9.2 semitones, close to VoxCPM2 at 9.9. All three matched every word. The tradeoff is a higher register. If the character sounds different, try Anchor, especially on Rafael.

I couldn't audition the audio in this session. These are listening cues and a provisional engagement pick based on signal measurements and transcripts. A human listening judgment is still needed. More pitch variation can reflect a rising register across a paragraph as well as emphasis within a phrase.

## What to listen for

Each setting starts from default unless stated. All ZONOS runs use seed 42 with one embedding per voice.

- **Default** gave the narrowest English female spans among the two engines. Bella's 4.9 semitones versus VoxCPM2's 7.0 makes her a useful first comparison for a level reading.
- **Lift** adds expressive.expressive +3 and delivery.loud +0.8. Listen for extra movement on the baker's reply. The average span gained 2.1 semitones while level rose only 1.4 dB. Callum gained 4.6 semitones and retained his speaker score. Jessica lost 0.048 cosine.
- **Warm** adds emotions.happy +2 and delivery.conversational +2. Check the last line for a voice climbing out of character. Median voiced pitch rose 3.3–7.5 semitones between the first and last eight seconds across all seven. Rafael's whole-take median reached 298 Hz from 122.
- **Brisk** adds delivery.tempo +0.6 to Lift. Listen for shorter pauses around “Nobody talks much.” It saves 2.8 seconds on average versus Lift, with about one semitone less variation. Jessica's pitch span returns almost to default.
- **Bold** stacks expressive.expressive +6, emotions.happy +3.5 and mood.arousal +1.5. Treat this as a stress test. George's median jumped from 120 to 316 Hz. Whisper stopped at “People hold” for Matilda even though the clip runs for 33 seconds. Check the rest for intelligibility. ASR alone cannot establish missing speech.
- **Chat** uses delivery.conversational +2 alone. Compare with Warm to isolate the happy dose. Chat was louder than default but narrowed the average span. Listen for whether conversational timing alone carries the joke.
- **Temperature** raises temperature from 0.75 to 0.95. **Top p** separately raises top_p from 0.69 to 0.9. Both left mean duration and span close to baseline. Compare Ana's phrasing, where temperature also lost three points of word match.
- **Guided** adds controls_cfg_scale 1.4 to Lift. Its span came close to VoxCPM2, but mean pitch went another 35 Hz above Lift. Check whether Ana's ending still fits her opening.
- **Anchor** sets speaker_cfg_scale 1.4 with no steering. Strongest ZONOS speaker match overall. Rafael reached 131 Hz, the same median as his live take, with 12.1 versus 13.0 semitones of variation. Try this first in Portuguese.
- **VoxCPM2** is the live comparison. The same script and private voice IDs went through the live engine's own chunking and reference handling. Listen to how it sets up the reply, then lands the final invitation.

## Method

Five English and two Brazilian Portuguese voices, each reading the same bakery script in its language from bench/longform/render.py. One streamed request per cell, no retakes. The listening page includes the texts. WAVs were scored before encoding. To reduce volume bias, each MP3 gets a single fixed attenuation to −26 dBFS RMS if louder, with quieter files left alone. No compression of dynamics. The table reports original levels.

Resemblyzer cosine compares the whole take with the original private board clip. Whisper word match is 100 × (1 − word error rate) after lowercasing, removing apostrophes and extracting word tokens. Spelling and number formatting can cost points. Praat tracks voiced frames every 10 ms from 65 to 500 Hz. Span is the 90th minus 10th percentile in semitones. Pitch tracking may make octave errors, especially on Bold.

TTFA runs from local HTTP request to the first four PCM bytes, including any service queue and initial silence. ZONOS uses native prefix streaming with preloaded embeddings and Vox uses live port 8883. First defaults for Matilda and Rafael included startup effects (263 and 90 ms). These single observations cannot establish production latency or significance across seeds.
