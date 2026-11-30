# Probe tasks

Questions about a whole furnished floor plan that neither d2g nor d2tok-graph was trained to answer.
An attentive probe (V-JEPA, https://arxiv.org/abs/2404.08471) reads a frozen model's
states and answers one task. The answers come from the true record of each plan, not from the
transcription. Code: `probe/src/main/scala/Task.scala`.

The categories run from what one patch can answer to what needs the whole plan.

| Category | What it needs |
|---|---|
| A. What is there | recognise classes and count them |
| B. Where one thing is | the position of a single element |
| C. Which is which | bind elements to rooms, one hop |
| D. Paths | several hops through doors |
| F. Furniture in rooms | place furniture inside rooms; no model was trained on that relation |

## Tasks

The answer split is over the 5,000 plans of the furnished test split. A count's last answer also
stands for every count above it.

| Task | Category | Answers | Answer split (test) |
|---|---|---|---|
| `bedrooms` | A | 0, 1, 2, 3, 4+ | 5 / 24 / 34 / 18 / 18 |
| `bathrooms` | A | 0, 1, 2, 3+ | 1 / 52 / 33 / 14 |
| `entrance-side` | B | up, down, left, right | 25 / 29 / 20 / 25 |
| `wider-than-tall` | B | no, yes | 45 / 55 |
| `every-bathroom-has-window` | C | no, yes | 62 / 38 |
| `rooms-without-window` | C | 0, 1, 2, 3, 4, 5+ | 11 / 18 / 24 / 24 / 16 / 7 |
| `rooms-off-living` | C/D | 0 … 8+ | mostly 3–8, commonest 19 |
| `doors-across` | D | 0, 1, 2, 3, 4+ | 1 / 3 / 29 / 45 / 22 |
| `bathrooms-off-bedrooms` | D | no, yes | 44 / 56 |
| `every-bedroom-has-wardrobe` | F | no, yes | 33 / 67 |

- **entrance-side:** the side of the outline nearest the outside door, as drawn: up is the top of the drawing.
- **rooms-off-living:** rooms with a door into the living room.
- **doors-across:** the fewest doors between the two rooms farthest apart.
- **bathrooms-off-bedrooms:** whether every bathroom can be reached from the entrance room without
  walking through a bedroom. "No" means an en-suite bathroom.
- **every-bedroom-has-wardrobe:** a wardrobe is in a bedroom when its centre lies inside the polygon
  of the walls the bedroom borders. Doors and windows lie on those walls and are left out. With this
  rule, 99.7% of all furniture lands in exactly one room. A plan without bedrooms counts as yes.

## Dropped, and why

| Task | Category | Why |
|---|---|---|
| Reachability between rooms | D | every room is always reachable |
| Every bedroom has a window | C | 89% yes, so its accuracy says little |
| Class of the entrance room | C | always the living room |
| Class of the largest room | E, extent and arrangement | the living room in 99.7% of plans |

Every plan is built around the living room: the outside door always opens into it, every bedroom
has a door into it, and so does the kitchen in 93% of plans. A question whose answer is a room
class tends to be answered by "living room" before the probe sees anything.

## Category not yet covered

E, extent and arrangement: where rooms lie relative to each other, built from their walls. One
example is "is the kitchen above or below the living room". The wall polygons used for the
wardrobe task make such a task possible.
