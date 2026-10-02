# Record a short project trailer with Recordly

The README uses a real replay capture. This guide shows how to make a cleaner
version for the next update without turning the README into a product tour.

[Recordly](https://github.com/webadderallorg/Recordly) is an open-source
desktop recorder/editor. Use it to capture the replay window, trim the idle
parts, add restrained zooms or captions, and export an MP4 or GIF.

## The clip to make

Aim for one **15–25 second, 16:9** clip:

```text
A sees the target
        ↓
B cannot see it
        ↓
A → B sends a message
        ↓
B's prediction changes
```

Do not explain every baseline. Make the information gap visible first.

## Prepare the replay

From the repository root:

```bash
uv sync
uv run predictive-comm-ui
```

In the browser:

1. Select **Hidden motion**.
2. Select **Receiver-conditioned message**.
3. Set **Compare against** to **No communication**.
4. Keep **Compare on** enabled.
5. Use a clean full-screen browser window with notifications hidden.

Record the browser window rather than the whole desktop when possible.

## A simple recording script

| Time | Action | Viewer takeaway |
| --- | --- | --- |
| 0–3 s | Hold on the opening frame | A and B have different local views. |
| 3–9 s | Play the replay | A message crosses the information gap. |
| 9–14 s | Pause and open the packet/inspector | The payload and before/after prediction are concrete. |
| 14–19 s | Switch to **No communication** | The comparison uses the same recorded world. |
| 19–23 s | Briefly show **Receiver already sees** | Sending is not automatically useful. |

Optional captions:

```text
A sees it.
B does not.
What is worth sending?
Same world. Different message.
```

## Edit in Recordly

1. Install a current build from [Recordly Releases](https://github.com/webadderallorg/Recordly/releases).
2. Record the replay window; microphone and system audio are optional.
3. Trim the first and last idle moments.
4. Add at most two zooms: one on the world, one on the packet/inspector.
5. Add one short annotation such as `A → B · 28 bytes` only if it does not
   cover the world.
6. Export an MP4 for sharing and a short GIF for the README.

Recordly's exact buttons may change between releases. Keep the edit focused on
attention, not decoration, and never imply radio latency, physical vehicles,
or deployment capability that the recorded fixture does not model.

## Replace the repository media

Use these paths to keep the README links stable:

```text
docs/media/replay.png    # still frame
docs/media/replay.gif    # lightweight README loop
docs/media/replay.mp4    # optional polished video
```

The current repository also keeps `docs/media/replay.webm` as a browser-made
video fallback. Keep the GIF reasonably small; shorten or resize it rather than
removing the visual story.

Before replacing the files, check that the target, agent colors, packet
direction, before/after prediction, and same-world comparison remain legible.
