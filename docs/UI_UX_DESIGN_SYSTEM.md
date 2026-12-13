# PixelLab Studio — Design System Specification

## 1. Visual Direction & DFII Assessment

**Design Stance:** *PixelLab Studio Dark* — restrained, precision optical software workstation anchored to the official PixelLab charcoal (`#111318`) and blue-pixel (`#2860E8`) identity.

- **Differentiation Anchor:** Even with the logo removed, PixelLab Studio is recognized by its neutral deep-charcoal canvas wells, crisp 1px slate hairlines, `#2860E8` primary controls paired with `#8B5CF6` purple formula accents, and docked Parameters / Academic / Diagnostics inspector beside a live-zoomed Original vs. Processed comparison canvas.
- **DFII (Design Feasibility & Impact Index):** `Impact (4) + Fit (5) + Feasibility (5) + Performance (5) - Consistency Risk (1) = 18 -> Strong/Excellent within native Qt bounds`.

---

## 2. Official Branding Rules

Authoritative assets in `assets/branding/`:
- `pixellab_logo.png` (`1024 × 1024`) — Dashboard hero branding and About dialog only.
- `pixellab_icon.png` (`512 × 512`) — Compact `28 × 28` header emblem inside `#HeaderBrandIcon`.
- `pixellab_icon.ico` (7 resolutions `16..256`) — Window icon, `QApplication` icon, Windows taskbar (`AppUserModelID`), EXE resource, and Desktop shortcut.

No glow filters, drop shadows, bevels, or alternative logos are permitted.

---

## 3. Color Palette Tokens & Contrast

| Token | Hex | Role | Contrast Notes |
|---|---|---|---|
| `bg_app` | `#0D0F14` | Root Studio backdrop | Darkroom-neutral slate charcoal |
| `bg_sidebar` | `#111318` | Header bar & left sidebar (matches official logo charcoal) | Seamless integration with `pixellab_logo.png` |
| `bg_surface` | `#151821` | Inspector panel, cards, toolbar strips | Subtle surface separation |
| `bg_elevated` | `#1C212E` | Secondary buttons, active tabs, matrix cells | Clean elevation without shadows |
| `bg_well` | `#0A0C10` | Image canvas well, histogram plot, spinbox inputs | Maximum contrast behind grayscale & BGR images |
| `bg_hover` | `#232A3B` | Hover surface state | Crisp tactile feedback |
| `border_subtle` | `#242B3A` | 1px card & panel dividers | Restrained visual framing |
| `border_focus` | `#3B4863` | Hover borders & keyboard focus rings | High-visibility keyboard nav cue |
| `accent_primary` | `#2860E8` | Official logo blue — primary CTAs (`Open Image`, `Run Operation`), active toggles | `#F8FAFC` on `#2860E8` passes WCAG AA (> 5.2:1) |
| `accent_primary_hover` | `#3B73F5` | Primary CTA hover | Smooth brighten |
| `accent_primary_pressed` | `#1D4ED8` | Primary CTA pressed | Deepened press state |
| `accent_primary_soft` | `#162340` | Active navigation item & selected segment tint | Restrained dark-blue fill |
| `accent_primary_border` | `#2B4B9E` | Active nav border & focus highlight | Crisp active delineation |
| `accent_secondary` | `#8B5CF6` | Secondary academic accent (formula left rail, comparison histogram) | Distinct academic signal |
| `accent_amber` | `#F59E0B` | Kernel divisor badge (`÷ 9`, `÷ 81`) | Immediate divisor visibility |
| `accent_success` | `#10B981` | Completion status indicators | Clean pass state |
| `accent_error` | `#F43F5E` | Validation errors | Clear warning color |
| `text_primary` | `#F3F5F8` | Primary headings & body text | > 14:1 contrast on `#151821` |
| `text_secondary` | `#9AA4B8` | Subtitles, field labels, muted hints | > 6.5:1 contrast (WCAG AA compliant) |
| `text_muted` | `#6B768C` | Placeholder text & uppercase micro-headers | Used only for non-critical metadata |

---

## 4. Typography & Spacing Scale

- **UI Display Font:** `"Segoe UI Variable Display", "Segoe UI", "Aptos", sans-serif`
- **UI Body Font:** `"Segoe UI Variable Text", "Segoe UI", "Aptos", sans-serif` (`13px` base)
- **Monospace Telemetry & Formulas:** `"Cascadia Mono", "Consolas", "Courier New", monospace` (`12px`)
- **Type Hierarchy:**
  - Hero Title: `24px` Bold (`700`)
  - Tool Page Title: `19px` Bold (`700`)
  - Brand Header Title: `16px` Bold (`700`)
  - Section / Panel Heading: `13.5px`–`14px` Semibold (`600`)
  - Body / Label: `13px` Regular / Semibold
  - Caption / Pill / Uppercase Micro-Label: `11px`–`12px`
- **Spacing Scale:** Multiples of `4px` (`4`, `8`, `12`, `16`, `20`). Standard card padding `12–16px`, button min height `32px`, compact inputs `28–30px`.

---

## 5. Component & Iconography Standards

- **Icons (`ui/widgets/icons.py`):** Single unified minimalist `24×24` vector SVG glyph family (`stroke-width: 1.75–2.0`, rounded caps/joins). Zero emojis anywhere in UI labels.
- **Interactive States:** Every `QPushButton`, `QLineEdit`, `QSpinBox`, `QDoubleSpinBox`, `QComboBox`, `QRadioButton`, `QCheckBox`, and `QTabBar::tab` defines explicit `:hover`, `:pressed`, `:focus`, `:disabled`, and `[active="true"]` states.
- **4-Region Studio Architecture:**
  1. `HeaderBar` (`52px` fixed height)
  2. `Sidebar` (`248px` expanded / `58px` collapsed icon rail, live search filter, 6 categories, 24 tools)
  3. `ComparisonCanvas` (`Side by Side` / `Original` / `Processed` view modes, fit-to-view zoom telemetry `Fit XX%`, aspect-preserving scaling)
  4. `InspectorPanel` (`Parameters` / `Academic` / `Diagnostics` tabs, collapsible, horizontal `QSplitter`)

---

## 6. Responsive Breakpoints

| Resolution | Sidebar Mode | Comparison Mode | Overflow Guarantee |
|---|---|---|---|
| `1180 × 740` | Expanded or Collapsed (`248px` / `58px`) | `Side by Side` or one-click `Original` / `Processed` toggle | `scroll.widget().width() <= scroll.viewport().width()`; all buttons, previews, formulas, and inspector controls accessible. |
| `1366 × 768` | Expanded (`248px`) | `Side by Side` | Comfortable dual viewer + docked `330px` Inspector. |
| `1600 × 900` | Expanded (`248px`) | `Side by Side` | Generous canvas wells (`60%+` viewport area) + full Inspector. |
| `1920 × 1080` | Expanded (`248px`) | `Side by Side` | Full workstation scale with sharp High-DPI rendering (`PassThrough`). |
