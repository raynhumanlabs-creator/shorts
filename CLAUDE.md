# StoryLowSo Shorts: production and posting playbook

This repo makes and posts YouTube Shorts for the channel **StoryLowSo** (@storylowso).
Every Short is generated entirely in code: a low-poly 3D software renderer (numpy + Pillow,
painter's algorithm), Kokoro TTS voices, and synthesized or sampled music. Nothing is filmed and no real person appears.

## Setup (fresh session)
```bash
bash setup.sh          # pip deps, ffmpeg, Kokoro model (~350 MB from GitHub), Salamander piano samples
```
Rendering uses 4 worker processes; a ~40 s Short takes about 2–4 minutes to render.

## Making a new Short
1. Read `posted.md` and pick a **new** dog topic. Don't repeat a format posted in the last 7 days.
   Proven formats: "What if your dog could…", "In this town…", "What your dog does when you leave",
   POV / dog's perspective, dog explains a weird habit, dog vs. object (vacuum, vet, bath, mailman).
   Every Short needs a funny setup and an emotional or sweet twist at the end.
   **Never use the same main character and the same set as the previous Short.** Two near-identical Shorts in a row
   flopped (the vacuum Short got 12 views right after "when you leave" took off). Alternate breeds (the corgi, the
   golden retriever and other `dog()` models in `chars.py`) and sets (living room, street and yard, beach, bus stop, school).
2. Copy the newest episode folder as a starting point for the **engine**, not the look (currently `episodes/2026-11-29-why-your-dog-hates-the-vacuum/`,
   which has the most advanced engine: corgi with sad and sly eyebrows, blinking, depth of field, sampled piano,
   seamless loop, a closet set, and a renderer that handles cameras looking up past the horizon).
   Name the folder `episodes/YYYY-MM-DD-slug/`.
3. Write `script.py` (scene, speaker, text, speed), then run `python3 tts.py` and check total speech is about 25–32 s.
4. Write the scenes in `movie.py` (sets, choreography, cameras, timeline gaps, sound-effect markers, music markers).
5. Preview: `python3 movie.py preview 0.2,2,5,...` gives `p_*.png`. Put them on one contact sheet and **look at it**.
6. Run the **review** below, fix everything it finds, preview again.
7. Render: `python3 movie.py /tmp/out.mp4`, then pull frames from the real MP4 (start, middle, last frame) and check them.

## Review: look at it as a hypercritical 16-year-old
Fix every "yes" before posting:
- **Hook:** is the first second boring? There must be motion, a sound and on-screen hook text at frame 1.
- **Length:** over 40 s? Cut it. Target 30–40 s, with a new shot every 2–4 s.
- **Framing:** is any character cut off or out of frame? The portrait frame is narrow, so keep subjects near the centre.
- **Physics:** any sliding feet, floating, clipping through walls or furniture, snapping turns or popping poses?
  Gait phase must come from distance travelled, everything needs a shadow, and turns and pose changes must be eased.
- **Dead faces:** characters must blink, the talking dog's head bobs with the voice, and ears and tails have motion.
- **AI tells:** is the voice monotone? Split sentences, vary speed, add pauses and breaths, use contractions.
  Does the music sound like a ringtone? Use the sampled piano and real-sounding drums.
- **Text:** do captions cover the subject, or clash with hook text or time cards? Is anything unreadable?
- **Render glitches:** long thin meshes mis-sort in the painter's algorithm, so split them into segments.
- **Loop:** does the last frame flow into the first? A seamless loop gets rewatches.
- **Story:** does the script actually make sense? Would a teenager share it?

## Posting (Composio YouTube toolkit)
1. Copy the MP4 to `videos/YYYY-MM-DD-slug.mp4`, commit and `git push origin main`. The repo is public.
2. In the Composio remote workbench, download
   `https://raw.githubusercontent.com/raynhumanlabs-creator/shorts/main/videos/<file>`,
   stage it with `upload_local_file(path)` and take the returned `s3key`.
3. Upload with `YOUTUBE_MULTIPART_UPLOAD_VIDEO`, setting `categoryId` "15" (Pets & Animals), `privacyStatus` "public"
   (or "private" for a scheduled post, then `send_later` at the slot time sets it public with `YOUTUBE_UPDATE_VIDEO`),
   and a title under 70 characters that ends with `#shorts`. Call it **once**: a re-run creates a duplicate video.
   The description must end with:
   `Piano: Salamander Grand Piano by Alexander Holm (CC BY 3.0). Voices: Kokoro TTS. Animated with code.`
4. Confirm with `YOUTUBE_GET_VIDEO_DETAILS_BATCH`, add a row to `posted.md`, commit and push.
5. If rendering or uploading fails, **don't post a broken or half-checked video.** Log what failed in `posted.md` and stop.

## Schedule
**Spacing rule:** a Short must go public at least 2.5 hours after the previous one, whether it was scheduled or posted
by hand. Check the most recent go-live time in `posted.md`. If the next slot is too close, skip it: add a row
saying "skipped (spacing)" and stop. Several Shorts from a new channel going public close together compete for the
same test audience.

**One Short a day** (the user's choice on Dec 16, 2026). The YouTube connection's API quota resets at 3 AM ET and is
usually used up by other users of the same Composio YouTube app by about 9:30–10 AM ET (403 `quotaExceeded`), so every
YouTube call has to happen early in the morning. The daily run starts at about **8:13 AM ET** inside the original Claude
session, the one with the Composio connector and push access to this repo. It releases any Short that's already
uploaded but still private, or makes, uploads and releases one new Short right away. Upload and release calls need the
user's approval unless the session is in Auto mode. If YouTube says `quotaExceeded`, log it and don't retry until the next morning.
