# Crucible landing page: design spec

GitHub Pages site. Cinematic and spacious. Based on the style in `scale_com-DESIGN.md`, plus Mac-style glass.
Take the feel only: no Scale logo, name, photos, text or copied page layout.

## Colors
White #ffffff, band #f2f2f2, ink #000000, text gray #525252, rule #c7c7c7,
forest #193a29, slate #839cb2, tan #a8927c. Color stays inside blocks, not the whole page.

## Type
- DM Sans 400 to 600. (The reference uses Aeonik, which is paid.)
- IBM Plex Mono for the install command and code.
- Hero 64/1.05, section 48/1.2, body 16/1.5. Phone: hero 40, section 32.

## Shape
Media 24, big panels 16, cards 12, buttons 8. Side padding 24. Max width 1280.

## Page order
1. **Glass top bar:** Crucible, GitHub, Install.
2. **Hero:** rounded forest-to-black panel with the 3D model core behind. Bottom left: "Train your own model on your Mac." Then the install command with a copy button.
3. **Demo video:** short real screen recording.
4. **How it works:** Data, Train, Test, Serve (a real sequence).
5. **Features:** only ones that work today. Planned ones are marked "Coming".
6. **Honest comparison:** "LLaMA-Factory targets NVIDIA GPUs. Mac support is limited and community-reported. Crucible is built for Apple Silicon first, using MLX."
7. **Black footer:** large two-line statement "Your data. Your Mac. Your model." with GitHub and licence links.

"Your data stays on your Mac" must stay true: if a cloud model or rented GPU is used, say so clearly.

## The one bold thing: the model core
- A fine-line 3D sculpture (Three.js) made of layers.
- Scrolling moves it from scattered to ordered, like training.
- Nothing else on the page competes with it.
- Phones, weak devices and reduced motion: show a still SVG.
- Load it after the text.

## Glass
Only on the top bar and the install box. Blur 24px, thin light border.
Solid fallback for reduced transparency.

## Buttons
Black or white, 40px high, 8px radius, clear verbs: "Copy command", "View on GitHub".

## Do not publish before
The install command works on a clean Mac, and the video shows the real app.
