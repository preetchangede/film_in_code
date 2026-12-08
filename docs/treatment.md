# THE CITY WHOSE NAME WE FORGOT
### A day in Mohenjo-daro, Sindh, c. 2500 BCE — a film made entirely from code

## Premise
For a single day, from first light to starlight, we drift through one of the largest cities of the Bronze Age world.
There is no narrator and no hero, only the river, the brick, the work and the water. The film's argument is
in its last card: we know the people of the Indus could build drains, wells and a Great Bath, but we do not know
their language or what they called their city. The name we use today, *Mohenjo-daro*, means "Mound of the Dead".
The film gives the city a day of being alive.

## Visual rules
1. **Brick is the protagonist.** Every near surface is built from real brick geometry (7 × 14 × 28 cm, 1:2:4,
   English bond, thin mud mortar), weathered by use: rope grooves, worn thresholds, soot, water stains.
2. **Light tells the time.** Five lighting states: blue dawn → gold morning → white high sun → amber dusk →
   indigo night with fire. Each is physically lit (Nishita sky + sun, volumetric haze), never flat.
3. **People are seen the way a visitor would see them**: at work, in motion, often backlit, in haze or in
   shallow focus. The camera never stares at a face. Hands, gestures, silhouettes, posture and cloth tell us who they are.
4. **Scale through contrast.** Macro shots (a bead, a seal, the groove in a brick) alternate with
   enormous vistas (the whole city on its platforms above the floodplain).
5. **The camera breathes.** Slow dollies, cranes and drifts with weight and easing; subtle procedural
   handheld at street level; telephoto compression for heat and distance; no gratuitous moves.
6. **Lens language.** 18–24 mm for space, 35–50 mm for people, 85–135 mm for intimacy, 300 mm for
   the horizon. Anamorphic 2.39:1 frame, AgX tone mapping, gentle halation, fine grain.

## Structure (≈ 2:30)
| # | Time | Shot | Lens / move | Purpose |
|---|------|------|-------------|---------|
| 01 | dawn | **River at first light.** Water-level glide through reeds; mist on the Indus; an egret lifts off. | 24 mm, slow push at 30 cm above water | World before people: silence, water, birds |
| 02 | dawn | **The sun behind the citadel.** Telephoto: the sun's disc rises behind the citadel mound; egrets cross; heat shimmer. Title. | 300 mm, locked off | Iconic image; the city as a silhouette |
| 03 | dawn | **Boat.** A flat-bottomed river boat with a cabin and steering oar slides past, cargo bales tied and sealed. | 50 mm, tracking alongside | Trade, the river as a highway |
| 04 | morning | **The city revealed.** Rising crane from the floodplain fields up over the city: the grid, hundreds of flat roofs, hearth smoke, the citadel. | 28 mm, long crane up and push | Scale, order, a planned city |
| 05 | morning | **First Street.** Low dolly back before a pair of zebu oxen pulling a solid-wheeled cart; covered drains; walkers; dust in sun shafts. | 32 mm, dolly back, handheld micro-drift | Life at street level |
| 06 | morning | **The well.** Macro on rope grooves worn into wedge-shaped bricks, rising to a woman hauling a dripping pot. | 85 mm, pedestal up | Water, time worn into brick |
| 07 | morning | **Bead-maker.** Shaft of light into a workshop: a bow drill whirs and a carnelian bead glows translucent. | 100 mm macro, slow slide | Craft and precision |
| 08 | noon | **The seal.** A steatite unicorn seal pressed into a clay tag on a cotton bale, lifted to reveal the impression and signs. | 100 mm macro | Writing we cannot read |
| 09 | afternoon | **The Great Bath.** Glide through the brick colonnade into the bath; still water; a figure descends the steps; ripples and caustics. | 24 mm, steady glide | The sacred heart of the city |
| 10 | dusk | **Rooftops.** Crane across the lower town at sunset: families on roofs, smoke, birds crossing an amber sky. | 35 mm, lateral crane | Home and evening |
| 11 | dusk | **Lanes and fire.** Warm hearth light spills from a doorway into a blue lane. | 35 mm, slow push | Intimacy, transition to night |
| 12 | night | **Night over the Indus.** The city's scattered fires reflected in the river under the Milky Way; slow pull back; fade out. | 24 mm, pull back | Farewell |
| — | — | **End card.** "We do not know what its people called it. Today it is known as Mohenjo-daro — the Mound of the Dead." | — | The thesis |

## Sound
All sound synthesised in Python/NumPy: river and lapping water (filtered noise and resonant drops),
wind through reeds, dawn birds (FM chirps, a distant peacock), zebu lowing (formant synthesis), solid
wooden wheels on dirt, footsteps, a creaking well rope and splashes, the bow drill's rasp, crowd murmur
(formant babble with no real language: we do not know theirs), hearth crackle, crickets at night.
Score: a sparse bow-harp (Karplus–Strong), a breathy clay-whistle flute and a low drone, entering only at
the reveal (04), the Bath (09) and the farewell (12). Silence is used as deliberately as music.
