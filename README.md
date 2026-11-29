# StoryLowSo Shorts

Faceless, low-poly 3D animated YouTube Shorts about dogs, rendered entirely in code
(numpy + Pillow software renderer, Kokoro text-to-speech, synthesized and sampled music).

- `videos/` – finished 1080x1920 MP4s, which the uploader pulls from here.
- `episodes/<date-slug>/` – full source of each Short (`script.py`, `tts.py`, `movie.py`, renderer, characters, music).
- `setup.sh` – installs dependencies and downloads the voice model and piano samples.
- `posted.md` – what was posted and when.
- `CLAUDE.md` – the production and posting playbook.

Credits: piano samples from the Salamander Grand Piano by Alexander Holm (CC BY 3.0).
Voices: Kokoro TTS (Apache 2.0).
