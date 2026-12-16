# Pond Auto-Fishing

Patrols automatically along a white-line soil road around home ponds or inland lakes while running a lightweight local AI model to segment pond water and detect fish shadows. On straight stretches, the character slows down based on how close the fish is to casting range and how long detection takes. Nearby fish can be caught directly from the white line, with a step toward the shore only when needed. It runs reliably across day, dusk, and night as long as the white-line track is laid along the bank and kept clear of obstructions.

> [!IMPORTANT]
> Lay a **one-tile-wide, unbroken white-line road** (Tilled Soil Road + "Green Field" print) right against the pond bank. Because the game's terrain (pond) grid and road grid are naturally offset by **0.5 tiles**, paving right next to the bank leaves a **0.5-tile** grass strip (there is no integer 1-tile or 2-tile spacing). Keep **nothing obstructing the track beside the pond**. You can connect the ends into a **closed loop** for endless AFK patrol, or lay an **open shore line** that automatically turns 180° back and forth at each end.

## Legend

![Legend: white-line road, pond water, sunken pond, fish shadow, start, dead end, low shrub, and wrong-position marker](../../../images/pond-fishing/legend-en.png)

## Pond & Shoreline Structure (0.5-Tile Grid Offset)

![Recommended: paved right against the bank (natural 0.5-tile offset)](../../../images/pond-fishing/shore-flush-en.png)

![Not recommended: stepping back 1 road tile creates a 1.5-tile gap](../../../images/pond-fishing/shore-gap1-en.png)

- In game, the **terrain (dug pond)** grid and the **road-paving** grid are offset by **0.5 tiles**, so there is no integer 0-, 1-, or 2-tile spacing—simply pave the white-line road right against the pond edge to leave the natural **0.5-tile** grass lip.
- Ponds on either or both sides are supported. Center Recheck can cast directly from the line at a nearby fish in clear water. Flick Cast steps toward the fish first, or taps a direction key at the bank to turn the character without rotating the patrol camera. The task then checks the fish again. For a fish just inside the water, it may take a second short step even within casting range, but only on a straight path with verified progress and room to move. It skips this step near bends, at the water's edge or after losing the target.
- If a direct attempt from the line falls short, the character checks the fish again before moving to the bank. Otherwise, it follows the line to get closer. If an ordinary fish stays out of reach, the character can stop and check a different fish within range in clear water on the same bank. It never switches this way when tracking a golden-rim fish or when `Golden-rim fish shadows only` is selected. Each target gets at most one retry.

## What You Need

| Purpose | Place in game | Notes |
| --- | --- | --- |
| **White-line road** | Build → Road "Tilled Soil Road", plus Build → Print "Green Field" | Pave a 1-tile-wide Tilled Soil Road first, then print Green Field on every tile so the white line runs unbroken down the middle. |
| **Pond / Inland lake** | Home dug pond or inland lake shore | Both flat ponds and **1-tile sunken ponds** are supported. Keep single-bank ponds about 3–5 tiles wide; for wider ponds, loop the road around the pond. |
| **On the character** | Fishing rod, portable food | The rod is equipped through the `Tab` tool wheel automatically; keep food in the quick bar so it is eaten via `Z` at 0 stamina. |

## Best-Practice Example

![Best-practice example: ring of segmented ponds, inner closed white-line loop with Z-bend corners, grass land bridges, low shrubs by the track, and trees shifted 2 tiles inward](../../../images/pond-fishing/example-en.png)

1. **Start**: stand on the white line and turn the camera so the line runs up the screen (any straight stretch works on a closed loop).
2. **Z-bend corners**: the inner track uses stepped Z-bends at the four angled corners to form a closed loop; 2D path tracking follows them smoothly without needing rigid 90° corners.
3. **Sunken / waterfall ponds**: 1-tile sunken outer ponds are supported directly; if grass along the top lip hides the aiming ring, the task automatically nudges the reticle upward until it appears clearly.
4. **Grass land bridges**: 1-tile grass strips separating adjacent ponds are detected as barriers by the AI water mask, preventing false casts across grass into a neighboring pond.
5. **Low shrubs beside the track**: keep low shrubs (or open grass) right next to the track so they never block the top-down view of the white line.
6. **Trees shifted 2 tiles inward**: move trees that originally sat next to the track two tiles inward so their crowns never occlude the white line.

### Reference Blueprint & How to Adapt It

The top-left ring of segmented ponds in the reference island plan below is a proven layout for Pond Auto-Fishing (you can import the full blueprint card into [PetitMaker](https://petitmaker.com.cn/) via its embedded glyph to inspect it tile by tile):

![Top-left ring-pond region of the reference blueprint](../../../images/pond-fishing/blueprint-pond-crop.png)

![Full reference blueprint card with embedded PETITGLYPH import code](../../../images/pond-fishing/blueprint-card.png)

To adapt this layout for smooth automated runs, make one quick adjustment:

1. Pave a one-tile-wide white-line loop (Tilled Soil Road + "Green Field" print) right against the inner edge of the top-left ring of segmented ponds, using stepped Z-bends across the four angled corners.
2. **Swap the trees sitting beside the track with the shrubs two tiles inward** so tree crowns never occlude the white line in top-down view.
3. In practice, any pondside track runs reliably as long as **nothing beside the pond blocks the track** (such as overhanging tree crowns or bright white furniture).

## Terrain & Automatic Adaptations

![1-tile sunken pond, grass land bridge divider, and standard pond](../../../images/pond-fishing/sunken-bridge-en.png)

- **Approaching and returning**: The character takes at most two steps toward the bank per stop, then stays put while fishing the same school. Patrol resumes directly if the character is still near the line. Otherwise the return step is sized to the measured offset. A second short return step is allowed only after a two-step approach, if the first return made progress but the line is still too far away and its direction is clear.
- **1-Tile Sunken Ponds (A)**: supported out of the box. When casting upward over a sunken pond's edge where the bank grass occludes the reticle, the task sweeps upward automatically until the landing circle is exposed.
- **Grass Land-Bridge Separation (B)**: verifies that the water path from the bank to the fish shadow is continuous, preventing casts across land dividers between separate ponds.
- **Real Bobber Escape & Recast (C)**: if a fish swims away right as the cast lands, the task tracks the real floating bobber in water, reels in within a few seconds, and recasts once in place—while preserving a generous bite window when a school of small fish gathers around the bobber. If the only ripple is the initial splash, the task may reel in early after repeated checks show a steady bobber in clear water with no fish nearby. If another ripple appears, a fish approaches, or the view becomes unreliable, it waits for a bite or the configured timeout.

## Turns, Closed Loops & Turnaround Lines

![Closed loop around a pond (recommended for endless AFK)](../../../images/pond-fishing/loop-en.png)

![Open turnaround line with Z-bend and 180-degree turnaround](../../../images/pond-fishing/turnaround-en.png)

![Z-bend following a stepped shoreline](../../../images/pond-fishing/turn-z-en.png)

> [!TIP]
> Unlike **Auto Tree Chopping** (which forbids closed loops), **Pond Auto-Fishing fully supports closed loops around a pond**. Loop the track around your pond whenever space allows; if you prefer an open bank line, keep **Route Dead-End Behavior** at the default "Turn 180° and patrol back and forth".

- **Right-angle turns & Z-bends**: handled smoothly by 2D continuous path tracking—no need to straighten irregular pond shorelines.
- **No forks**: whether closed loop or open line, never branch into T-junctions or crossroads.

## Common Mistakes

### Fork

![Fork: another road branches off the middle](../../../images/pond-fishing/mistake-fork-en.png)

The road branches and the task cannot decide which way to turn. Keep it a single line or one clean loop.

### Broken or Missing Line

![Broken line: one tile is missing the Green Field print](../../../images/pond-fishing/mistake-line-gap-en.png)

If one tile is missing the Green Field print, the task treats that tile as a dead end and turns around or stops early.

### Two-Tile-Wide Road

![Two-tile-wide road: an extra parallel strip of soil road](../../../images/pond-fishing/mistake-road-wide-en.png)

The road must be one tile wide. Extra parallel soil tiles confuse center-line tracking and shoreline return.

### Road Too Far From Pond

![Road too far from pond: stepping back 1 road tile leaves a 1.5-tile grass gap](../../../images/pond-fishing/mistake-too-far-en.png)

Because the terrain and road grids are already offset by 0.5 tiles, stepping back even one road tile leaves a 1.5-tile gap that narrows water visibility and exceeds the shoreline approach reach.

### Route Crossing a Bridge

![Route crossing a wooden bridge over water](../../../images/pond-fishing/mistake-bridge-en.png)

Wooden bridges cannot hold a continuous white line and break patrol; keep the road on solid land along the bank.

### White Furniture Beside the Road

![White furniture beside the road: a lounger mistaken for the white line](../../../images/pond-fishing/mistake-white-furniture-en.png)

White furniture such as loungers or white fences can be mistaken for the white line at night. Keep road edges clear.

### Tree Crown Blocking the Line

![Tree crown blocking the white line](../../../images/pond-fishing/mistake-tree-crown-en.png)

Trees right beside the track hide the white line in top-down view; move them two tiles inward and put low shrubs near the track instead.

### Pond Too Wide (Single Bank)

![Pond too wide to reach far-side fish from one bank](../../../images/pond-fishing/mistake-pond-wide-en.png)

When fishing from only one bank, fish more than ~5 tiles out may exceed cast range; lay a closed loop around wide ponds.

> [!WARNING]
> Golden rule: keep the pond bank and white-line track **free of anything that blocks the track**—especially tree crowns directly beside the road and bright white furniture. If an existing blueprint places trees next to the track, swapping them with shrubs two tiles inward solves it cleanly.

## Starting the Task

1. Click `+` on the top bar and select the **Pond Auto-Fishing** preset. To use an existing tab instead, choose **Add Task → Fishing, Cooking & Chopping**, then add and check **Pond Auto-Fishing**.
2. Make sure you have a fishing rod in your inventory and portable food in the quick bar.
3. In game, stand on the white line (at the start of an open line, or any straight stretch of a closed loop), turn the camera so the line runs roughly up the screen, and keep the stretch ahead clear of tree crowns.
4. Click **Start Tasks** (or press `F10`). Do not touch the mouse or keyboard afterwards.

The task equips the rod, tilts into top-down view, patrols along the white line, and records catches under **Pond Fishing**.

- **Fishing from one spot**: After a direct cast from the white line, the character can still approach the bank for a more distant fish. Before aiming again, it checks that the rod is idle and tries to retract any confirmed accidental cast. It can try another fish if aiming fails. Patrol resumes after two consecutive failed targets or when no more targets can be confirmed.
- **Retracting early**: The task can retract early when the bobber stays in place and repeated checks show clear, empty water. An empty frame alone does not shorten the usual wait in dim light, at dusk, when the bobber is unstable, or after a fish has approached and briefly disappeared.

The task stops when reaching the target catch count or custom stop limit, when the no-catch timer expires, when an open line reaches its end in "Stop at dead end" mode, when the backpack is full, stamina food runs out, multiplayer vitality is exhausted, or when you click **Stop Tasks** (or press `F11`).

## Detection Performance

Performance optimizations are on by default. Once the task finds the white line, it briefly compares serial and parallel inference on the same startup frame if system load permits. Windows uses the CPU by default. macOS tries CoreML first and falls back to the CPU if unavailable. On Windows, enable **Runtime Behavior → DirectML GPU Inference** and restart the task to also compare available GPU and mixed CPU/GPU configurations. The startup log shows the device actually used for each model. Enabling GPU inference does not force both models onto the GPU.

Sustained fast scans on a stable straight allow a higher scan rate. Repeated frames, bends or high load restore conservative timing. During normal walking, the task can briefly skip redundant OCR after a clear check. It rechecks suspected text immediately and keeps periodic checks. At dusk the enhanced image can be prepared concurrently, but the current frame's water still determines whether to run the second pass.

The task saves the selection under `config/pond_memory/` in the installation folder, not the source frame. Changes to the device, models or acceleration setting trigger a new comparison. To retest manually without clearing routes, stop the task and move both `inference_profile.json` and `inference_profile.backup.json` aside.

## Line Recovery and Local Memory

If the line disappears, the character releases forward and checks again at rest. A bounded camera search can follow. A consistent bank and a known gap can justify one short sideways step. A visible rear line after overshooting a bend can justify one short backstep. Recovery requires consecutive observations and a slow walking check before fishing resumes. Repeated failures stop the task. Pausing or losing focus discards stale observations.

**No route recording is needed.** Start near the line, preferably looking along the intended direction. The initial partial side is ignored. Four complete, similarly sized straight sections, verified ground motion, consistent turns and water on the inside provide evidence for a square. Straight travel excludes turns and fishing; the distance is not a tile count. Sparse texture, water on both sides or frequent obstructions may prevent learning. Open routes and Z bends do not require a map.

Every start still locates the line live. A loaded map is only a candidate. A match in the detailed log means a full straight section and bank gap agreed. Relative progress can help brake for a visible bend. It never restores the last position or triggers a turn on its own. Conflicting evidence suspends assistance. Route memory stores no screenshots, accounts, temporary positions or fish locations.

**Stop the task first.** In the installation folder's `config/pond_memory/`, move both `routes.json` and `routes.backup.json` aside to clear maps and recovery history. Move both `device_profile.json` and `device_profile.backup.json` aside to reset the measured sampling period separately. A missing or invalid primary falls back to its backup. Catch statistics and Flick Cast calibration are separate.

Optional process environment variables before launching the client: `MAAPETIT_POND_RELEARN=1` skips old matches for a fresh learning run (unset afterward); `MAAPETIT_POND_MEMORY=0` disables route and device memory while keeping live recovery; `MAAPETIT_POND_RECOVERY=0` disables both guidance and memory for the legacy patrol policy. The pond performance policy remains on by default; `MAAPETIT_POND_PERFORMANCE=0` disables its acceleration settings.

## Options

| Option | Default | Description |
| --- | --- | --- |
| **Target Catch Count** | `Unlimited patrol (Recommended)` | Patrols continuously until the backpack is full, food runs out, or another stop condition triggers; can also be set to 20, 50, or 100 fish. |
| **Custom Stop Condition** | `Off` | When enabled, lets you specify a custom target catch count and/or max duration (minutes); whichever is reached first stops cleanly. |
| **Interval notifications** | `Off` | When enabled, lets you configure an interval (default `30` minutes) to send periodic pond fishing progress updates through your configured external notification channels only while Pond Auto-Fishing is running; stops automatically when the task ends, fails, or is stopped manually. |
| **Stop When No Fish Are Caught** | `5 minutes` | Stops automatically if no fish is caught for the given number of minutes; set `0` to disable. |
| **Fish Shadow Priority** | `All fish shadows (Default)` | Choose between catching all fish, prioritizing golden-rim shadows, or catching golden-rim shadows only. |
| **Cast Strategy** | `Center Recheck` | Center Recheck approaches in steps. Flick Cast starts with a quick move and switches to smaller corrections if it cannot establish a reliable initial lock. Both aim at the observed position without predicting the fish's path or recentering a solid lock. Flick Cast saves verified horizontal and vertical mouse sensitivity per account only after a catch. |
| **White-Line Patrol Model** | `4-Class High-Precision v6 (Default, 480×288)` | Choose the local AI model for white-line and water segmentation: defaults to the 4-class high-precision v6 model, or switch to the lightweight 3-class classic v4 model (`320×192` with classic white-line fusion) for lower CPU overhead or `beta.4` patrol comparison. |
| **Route Dead-End Behavior** | `Turn 180° and patrol back and forth (Recommended)` | Controls what happens at the end of an open line (180° turnaround or stop cleanly). Closed loops naturally follow corners forever and ignore this setting. |
| **Auto-Sprint on Patrol** | `On` | When enabled, automatically presses `Shift` to sprint on straight white-line stretches and slows down for corners, dead ends, or fish shadows; turn off to walk normally throughout the patrol. |
| **In-game Daylight (Sunrise / Sunset)** | `07:00` / `16:00` | Enter the sunrise/sunset from Weather Clock → Daylight (server time UTC+8). Keep default if unchanged; see [Setting the Daylight Hours](#setting-the-daylight-hours). |
| **Auto-Eat Food at 0 Stamina** | `On (Recommended)` | Presses `Z` to eat quick-bar food at 0 stamina; stops safely when no food remains. |
| **Log Caught Fish Names** | `On (Recommended)` | Recognizes caught species names and rarity and writes them to the dedicated Pond Fishing report. |
| **Auto-save Radiant Catch Screenshots** | `Off` | Saves one PNG per detected Radiant catch (independent of species-name logging), with a customizable folder and bottom-right UID masking (on by default). |
| **Auto-Claim Loomi Footprints** | `Off` | Periodically claims ready Loomi Footprints rewards during the run. |

**Flick Cast checks**: Aiming at nearby ordinary fish usually takes a shorter time budget. Slow frames or a solid lock keep the full verification window. If the ring hides an ordinary fish already identified in the aiming view, the task can release only after two fresh frames show a stable solid ring close to that fish with no competing shadow. Golden-rim fish still require a visible shadow. While waiting for a bite, the task brightens small, dim gold patches for a second check only if normal detection fails.

**Reset Flick Cast calibration**: Stop the task and move the matching `CN_account-number.json` out of `config/inland_flick/` in the installation folder. If no account was recognized at startup, the file is `default.json`. Flick Cast will learn again on the next run without affecting catch statistics.

### Setting the Daylight Hours

Pond Auto-Fishing relies primarily on local AI semantic segmentation for water and white-line detection, giving strong tolerance across lighting changes, while still using server-time (UTC+8) daylight color profiles as a dusk/night fallback.

- The game's default daylight is **sunrise 07:00, sunset 16:00**. If you customized Weather Clock → Daylight, enter your sunrise and sunset pair (e.g., `06:00` / `18:00`).
- Daylight changes in game take effect **after 06:00 the next day**; keep your old pair on the day you change it.
- Invalid values (day or night shorter than 6 hours, or malformed times) log a warning and fall back to `07:00` / `16:00`.

## Troubleshooting

| Symptom | What to Do |
| --- | --- |
| Log says no white line was found under the character | Stand on the white line and rotate the camera so the line runs up the screen before starting; make sure no tree crown hides the line ahead. |
| Turns around or stops halfway | Check whether a tile is missing the Green Field print, was paved two tiles wide, or is hidden by tree crowns or furniture. |
| Sees fish shadows but does not cast or falls short | Make sure the white line is paved right against the pond edge (the natural 0.5-tile offset, without stepping back extra tiles) and loop around wide ponds. |
| Issues near bridges or grass dividers | Do not run the white line over wooden bridges; grass land bridges between adjacent ponds are separated automatically. |
| Occasional white-line loss at dusk or night | Verify **In-game Daylight** matches your Weather Clock setting and remove bright white furniture beside the track. |
| Missed fish, bank snags, or wrong turns | Enable **Developer Mode** under **Settings → Debug**, reproduce once, and send the bundle from **Settings → Debug → Export Logs**. |

## Pre-Flight Checklist

- [ ] Every road tile is Tilled Soil Road, one tile wide, unbroken, with no forks (either a closed loop or an open turnaround line).
- [ ] Every road tile is printed with Green Field so the white line connects cleanly through corners and Z-bends.
- [ ] The white line is paved right against the pond bank (natural 0.5-tile grass offset, no extra pullback), never crosses wooden bridges, and wide ponds use a closed loop.
- [ ] Nothing beside the pond blocks the track (trees beside the road shifted inward or swapped with low shrubs; no white furniture).
- [ ] A fishing rod is in the inventory and portable food is in the quick bar.
- [ ] Before starting, stand on the white line with the camera facing roughly along the line (line running up the screen).
