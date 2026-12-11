# Design audit (2026-12-06)

Checkpoint: commit `1270aa6`, tag `ui-before-design-audit-2026-12-06` (local, not pushed).
**Status (applied 2026-12-06, after Jack chose the direction with five adjustments):** on by default; `/chat?design=classic` shows the pre-audit look. Applied screenshots: `runs/screenshots/2026-12-06_design_applied/`. Visual principles: `../chefbot-ui-handoff/HANDOFF.md` §10.

Preview (original): `/chat?design=v2` turned on a CSS-only layer (`<style id="v2">` in chat.html, everything scoped under `html.v2`).
It is off by default and changes no logic or data; drop the query string to see the current product.
Screenshots: `runs/screenshots/2026-12-06_design_audit/` (A* = desktop before/after, B* = phone side by side, audit_* = raw audit captures).

## Keep: what already works
1. The food photo with the readiness pill on it. The dish comes first and its status sits on the image.
2. The nutrition strip: large numbers, small labels, and a provenance dot that says where the numbers came from.
3. Tag chips whose shape means something: solid = confirmed, dashed "?" = unconfirmed, dark = you asked for it.
4. The segmented kitchen bar (have / swap / buy). It reads at a glance.
5. Clarification shown as buttons, each with a "Not sure" consequence line.

## Why the rest feels generic
- **No typographic voice.** Inter is used everywhere at similar sizes, the wordmark is plain, and section labels are tiny grey caps.
- **Setup dominates the first screen.** It takes about 60% of the first phone screen. The start state is blank, with no invitation, and the dark "Use my setup" pill is the strongest thing on the page.
- **Status language is mixed.**
  - Concern links are dotted amber or blue.
  - Radii and button heights vary.
  - The "Checked with" box is dashed.
  - The browser's blue focus ring clashes with the green palette.
- **Engineering text leaks onto the user surface:**
  - "tags computed now" and "(this earlier result recorded only what's missing)";
  - `kitchen-home@v1` ids;
  - the "Pipeline view (baseline) · Trace view" links;
  - unrounded calories in places.
- **Bugs:**
  - The global `.row` rule spreads the clarification buttons and draws a rule under them.
  - The missing-photo placeholder is inconsistent: one card is blank, another says "No photo from the page".
  - "Kitchen not checked" is repeated in both the pill and the bar.

## Direction: "the recipe card, checked"
- **Palette:** the handoff tokens are unchanged (cream `#F6F4EE`, ink `#1F2420`, green `#2F4F3E`, have/swap/buy colours). Added `--paper #FBFAF6` for inset panels.
- **Type:**
  - Bricolage Grotesque (display), used sparingly: wordmark, empty-state line, dish titles, sheet title, nutrition numerals (tabular).
  - Inter for everything else.
- **Shape:** card and section radius 16, control radius 10, pills 999.
- **Status:** one language. Colour plus shape carries the state. Links are underlined with an offset.
- **Focus:** a green `:focus-visible` ring.
- **Engineering view** (/flow): same tokens and type, denser spacing.

## Five improvements, by user impact
1. **Compact setup strip plus an empty-state invitation** (layout and interaction).
   - Desktop: one row.
   - Phone: horizontally scrolling controls; every switch stays one tap away.
   - Previewed.
2. **Type system** (cosmetic). Previewed.
3. **One status language** (cosmetic).
   - Previewed: links, the "Checked with" box, radii, focus.
   - Not yet done: the single missing-photo treatment and removing the duplicate "kitchen not checked".
4. **Move engineering text and links to the trace and How-it-works views** (navigation).
   - The preview hides the Pipeline and Trace header links.
   - Not yet done: rewording the ref ids and the "computed now" notes.
5. **Card grid and bug fixes** (cosmetic plus a fix).
   - Previewed: a fixed-width 3-column grid with 16:10 photos, and the `.qbox .row` fix.

## Preserved
Photos, concise concerns, visible active requirements, Overview as the default with Ingredients & instructions separate, independent switches with Edit, current-turn focus with history, evidence and honest statuses.
