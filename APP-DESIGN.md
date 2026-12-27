# Crucible app: design spec

A Mac-style tool for training local models. Calm, clear and beginner friendly.
Mix: Apple's Liquid Glass feel + the colors and type of the reference `scale_com-DESIGN.md`.

## Rules
1. Glass is for controls that float (sidebar, toolbar, run card, menus, popovers). Content sits on solid panels.
2. One main button per screen.
3. No hacker look: no neon green, no heavy black borders, no glow.
4. This is a web app imitating the glass with CSS. Do not claim it is native.

## Colors
Follow the Mac's light or dark setting.

| Token | Light | Dark | Use |
|---|---|---|---|
| --bg | #f2f2f2 | #161617 | window background |
| --panel | #ffffff | #212121 | content panels |
| --text | #000000 | #ffffff | main text |
| --text-2 | #525252 | #b5b5b5 | hints |
| --rule | #c7c7c7 | #3a3a3c | thin lines |
| --action | #000000 | #ffffff | main button (text uses the opposite) |
| --ok | #193a29 | #7fb896 | running, passed |
| --info | #839cb2 | #839cb2 | charts, selection tint |
| --warn | #a8927c | #c9b49c | tight memory |
| --error | #b3261e | #ff8a80 | failures |

Never show meaning by color alone; add a word or icon.

## Glass
```css
.glass{
  background:color-mix(in srgb,var(--panel) 70%,transparent);
  -webkit-backdrop-filter:blur(24px) saturate(160%);
  backdrop-filter:blur(24px) saturate(160%);
  border:1px solid color-mix(in srgb,var(--text) 10%,transparent);
  box-shadow:inset 0 1px 0 rgb(255 255 255/.25);
}
@media (prefers-reduced-transparency:reduce){
  .glass{background:var(--panel);-webkit-backdrop-filter:none;backdrop-filter:none}
}
```

## Type
- Text: `-apple-system, BlinkMacSystemFont, "DM Sans", sans-serif` (SF on Mac).
- Numbers, logs, model ids: `ui-monospace, "IBM Plex Mono", monospace`.
- Sizes: title 24/600, section 17/600, body 14/400, hint 12/400.
- Sentence case. No giant headlines.

## Shape and space
- Radius: window areas 16, panels 12, buttons and inputs 8, tabs fully round.
- Spacing: 8, 12, 16, 24, 32.
- Depth comes from background shade and glass, not drop shadows.

## Layout
```
| Sidebar (220) | Toolbar: screen name            | Run card |
| Models        | one job, centered, max 760 wide | progress |
| Data          |                                 | memory   |
| Train         |                [ Start training ]| (hide)  |
| Test          |                                 |          |
| Serve         |                                 |          |
```
Narrow window: sidebar shows icons only; run card becomes a drawer.

## Components
- **Help dot:** small "?" beside every setting. Click opens a popover: what it does, safe value, when to change it.
- **Advanced:** closed by default.
- **Recommended button:** fills safe settings in one click.
- **Model card:** name, size, licence, and a label: Fits easily / Tight / Too big.
- **Locked method:** greyed, with "Needs a rented GPU".
- **Progress:** bar with time left. Loss chart with raw and smoothed lines.
- **Log:** hidden behind "Show log".
- **Test screen:** base, base + prompt, trained, side by side.
- **Empty screen:** one sentence on what to do, plus the button.

## Motion
150 to 250 ms, only after a user action. Respect `prefers-reduced-motion`.
