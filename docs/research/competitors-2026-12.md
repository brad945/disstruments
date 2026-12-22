# Competitive check: Moises Studio and ElevenLabs Music vs Instamake (2026-12-22)

Web-only research by two Claude Code agents, requested by Bradley. Every claim below carries
its source; items the agents could not verify are marked. Instamake here means: upload any real
song -> stems -> fine-grained instrument identification -> key/BPM/chords -> stop anywhere and
continue on one stem by playing it yourself (record, capture MIDI, render with a matching
virtual instrument); producers and working musicians first.

## Moises / Moises Studio (Music AI, Inc.)

**What it does.** Moises Studio (launched 2026-09-02) is a browser-based collaborative
workspace: stem separation into 27-30 categories ("finds the main instruments on its own"),
multitrack audio/MIDI recording with take lanes, stem *generation* (drums, bass, guitar, keys,
strings; 55+ genre presets) conditioned on the project's tempo/key/chords with a
"follow closeness" control and section regeneration, audio-to-MIDI, 200+ instrument presets,
auto-mix, mastering, an agent ("Moi") for comping and FX, export to stems/MIDI/MusicXML/
DAWproject/Ableton. Chords, key and BPM detection live in the consumer app (chords at 3
difficulty levels); in Studio chords appear as arrangement markers. VST plugin (Pro, up to 7
stems, not real-time); Ableton Live 12.3 uses Moises separation; Fender Studio Pro 8.1
(2026-06-09) embeds separation, generation and voice transformation.
Sources: https://moises.ai/newsroom/product-announcements/moises-launches-studio-collaborative-workspace ,
https://moises.ai/products/moises-studio2 , https://moises.ai/features/stem-generation ,
https://moises.ai/features , https://moises.ai/features/stems-vst-plugin ,
https://moises.ai/newsroom/partnerships/moises-fender-studio-launch-integration-studio-pro

**Pricing / targets.** App Store: Premium $5.99/mo or $39.99/yr, Pro $29.99/mo (Pro = Hi-Fi
models, VST, mastering, 180-min uploads, "for producers"). B2B Music AI API: self-serve,
e.g. stems $0.10/min, transcription $0.17/min; modules for separation (incl. guitar parts),
chords/key, beat, lyrics. 80M users (Sept 2026); $40M Series A Jan 2025.
Sources: https://apps.apple.com/US/app/id1515796612 , https://music.ai/pricing/ ,
https://music.ai/modules , https://moises.ai/newsroom/company-milestones/2025-year-in-review ,
https://www.digitalmusicnews.com/2025/01/22/music-ai-raises-40-million-in-series-a-funding/

**Positioning of generation.** "Stems-first": from one recorded riff it generates matching
parts; marketed as "a responsive bandmate", "your part stays in front", "AI should not make
music for you". A reviewer found generated drums/bass "not automatically release-ready".
No feature for a human taking over one stem from a chosen transport point; the play-along case
is mute-and-play. Sources: https://9to5mac.com/2025/08/20/moises-app-can-now-generate-ai-bandmates-based-on-a-single-instrument-recording ,
https://www.makingascene.org/?p=141382

**Instrument identification.** At separation-category granularity only (lead/rhythm,
acoustic/electric guitar, drum parts). No Rhodes-vs-Wurlitzer or clean-vs-distorted found.
Source: https://extensions.moises.ai/compute/instruments

## ElevenLabs (Eleven Music)

**What it does.** Text-to-music 3 s-10 min (v2.5, 2026-09-11); composition plans of up to 30
chunks mixing generated chunks with slices of a stored song; **inpainting API** (2025-12-22)
to replace/extend/shorten sections; stem separation 2/4/6 stems (API takes any uploaded file);
Audio Reference for style; Finetunes on up to 50 of the user's own tracks (Creator+, API July
2026). Uploads are "inspected for copyright infringement" and rejected (half cost charged).
Sources: https://elevenlabs.io/docs/overview/capabilities/music ,
https://elevenlabs.io/docs/eleven-api/guides/how-to/music/inpainting.md ,
https://elevenlabs.io/blog/eleven-music-new-tools-for-exploring-editing-and-producing-music-with-ai ,
https://elevenlabs.io/docs/api-reference/music/upload.md ,
https://elevenlabs.io/docs/api-reference/music/separate-stems.md ,
https://elevenlabs.io/docs/eleven-creative/products/music/finetunes

**Pricing / targets.** ~900 credits per minute; Free $0 to Business $990/mo; Music API
paid-only; full film/TV rights Enterprise only. Targets creators, brands, developers; the
ElevenMusic consumer app (2026-04-29) targets indie artists and fans.
Sources: https://elevenlabs.io/pricing , https://elevenlabs.io/eleven-music-model-specific-terms ,
https://elevenlabs.io/blog/introducing-elevenmusic

**Licensing posture.** Merlin (masters) and Kobalt (compositions) opt-in deals for the
training catalogue; Believe (Apr 2026); UMG multi-year deal (2026-09-10) for a *separate*
fan co-creation platform. Users must warrant rights to any input; prompts naming artists or
songs are banned; nothing lets a user upload an arbitrary commercial song.
Sources: https://www.businesswire.com/news/home/20250805333301/en ,
https://www.musicbusinessworldwide.com/kobalts-ai-suno-most-favored-nation-clause/ ,
https://www.unite.ai/universal-music-group-elevenlabs-enter-multi-year-ai-music-agreement/

**Analysis features.** None: no key/BPM/chords/instrument-tag endpoint. Musician-facing
direction: Mozart AI customer story (a "generative audio workstation" on the API, VST
planned); FL Studio partnership is exploratory, no plugin.
Sources: https://elevenlabs.io/blog/mozart-ai , https://elevenlabs.io/blog/fl-studio

## Reading against Instamake

- **Where they conflict.** Every pipeline stage Instamake needs exists at Moises in some form
  (upload -> stems -> key/chords -> record over stems -> MIDI -> presets -> export), with 80M
  users and DAW partners. ElevenLabs ships the literal "stop here and let AI continue" via
  inpainting, and third parties are building DAWs on it.
- **Where they do not.** (a) Fine-grained timbre identification with calibrated confidence
  does not exist at either; Moises labels at separation-class level, ElevenLabs not at all.
  (b) Neither offers a seamless *human* takeover of one stem at a transport point with a
  matched instrument rendering; Moises generates parallel accompaniment, ElevenLabs generates
  the continuation. (c) ElevenLabs' copyright screening closes the "upload any real song"
  path entirely; Instamake's posture (stems served only to the uploader, no training on
  uploads) is a legal position ElevenLabs deliberately avoided.
- **Honest caveat.** (b) is a UX layer Moises could add in a sprint. (a) is the only part
  that is hard to copy and should carry the pitch. The UMG-ElevenLabs platform could later
  offer licensed stems of major-label tracks, which competes on catalogue access.
- **To Instamake's advantage.** Music AI's self-serve API (~$0.10/min separation, chords/key/
  beat modules) could replace in-house Demucs and let the build focus on identification and
  the improvisation UX, at the cost of depending on a direct competitor. ElevenLabs inpainting
  is usable only as an optional "reference continuation" on user-owned or generated material.
