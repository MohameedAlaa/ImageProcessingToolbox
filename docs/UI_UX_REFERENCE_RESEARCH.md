# PixelLab Studio — UI/UX Reference Research

## 1. Applications and Official References Studied

| Application | Reference Source | Primary Workspace Strength |
|---|---|---|
| **Adobe Photoshop (Desktop)** | [Adobe Workspace Overview](https://helpx.adobe.com/photoshop/desktop/get-started/learn-the-basics/workspace-overview.html) | 4-region organization separating global commands (top), tool navigation (left), central canvas priority, and collapsible right contextual properties panels. |
| **Photopea** | [Photopea Workspace Guide](https://www.photopea.com/learn/workspace) | High information density without clutter, compact collapsible left navigation with clear tooltips, document tabs/title telemetry, and docked right panels. |
| **Pixlr E** | [Pixlr E Editor](https://pixlr.com/editor/) | Low-friction image opening, immediate visual clarity between canvas and tool parameters, straightforward action bar, and clean export workflow. |

---

## 2. Useful Interface Patterns Discovered

1. **Image-First Central Canvas**: In all three references, the central canvas occupies the largest share of screen area so visual inspection is effortless before, during, and after processing.
2. **Collapsible Tool Rail + Contextual Right Inspector**: Keeping left navigation compact and placing operation-specific controls + metadata on the right avoids pushing controls below the fold where desktop users must scroll vertically.
3. **Always-Visible Document Identity**: Active filename, pixel dimensions (`W × H`), and color representation (`BGR` / `GRAY`) stay anchored in the top header bar across every view.
4. **Fast Tool Findability**: Desktop suites with 20+ tools pair categorical grouping with keyboard-driven quick search (`Ctrl + K` command palette and inline sidebar filtering) so users reach any operation in ~1 second.
5. **Restrained Dark Studio Surfaces**: Neutral charcoal/slate backgrounds (`#0D0F14`–`#151821`) keep color perception accurate when evaluating image brightness, edge maps, and histograms, reserving saturated color strictly for primary interactive CTAs.

---

## 3. What PixelLab Studio Adopts

- **Four Coordinated Studio Regions**:
  1. Compact top Studio Header (`Open Image`, contextual `Export`, `Search Tools… Ctrl+K`, active image pill, sidebar toggle, official `PixelLab` icon + wordmark).
  2. Collapsible, filterable Left Sidebar grouping the 6 academic categories and 24 operations (collapses to a `58 px` icon rail with rich tooltips).
  3. Dominant Central Image Workspace featuring `Side by Side` / `Original` / `Processed` segmented comparison controls, live fit-to-view zoom percentage pills, intentional empty states, and clean embedded histograms.
  4. Docked Right Contextual Inspector organized into **Parameters**, **Academic**, and **Diagnostics** tabs so controls, formulas, kernels, and telemetry sit beside the canvas rather than buried below it.
- **Zero-Friction Workflows**: Drag-and-drop image loading anywhere onto the window, `Ctrl + O`, `Ctrl + K` tool search palette, `F5` run, `Ctrl + S` export, and clear busy/completion feedback.

---

## 4. What PixelLab Studio Deliberately Avoids

- **No Scope-Creep Editor Clutter**: No layers stack, selection lassos, brushes, masks, vector pens, blend-mode dropdowns, or generative AI features — those belong to raster compositors, not an academic 24-operation image processing workstation.
- **No Unnecessary Multi-Document MDI Tabs or Floating Tear-Off Windows**: PixelLab operates cleanly on one immutable active `ImageState` at a time.
- **No Visual Noise**: Rejected neon outer glows, heavy gradients, emoji icons, and arbitrary accent colors (such as replacing cyan/amber mixes with official branding alignment).

---

## 5. Final Architectural & Design Decisions

| Decision | Rationale |
|---|---|
| Replace cyan (`#22D3EE`) accent with official logo blue (`#2860E8`) + subtle secondary academic purple (`#8B5CF6`) | Ties the entire desktop workspace directly to the blue pixel in `assets/branding/pixellab_logo.png` while preserving academic rigor. |
| Replace bottom 2-card split (`Bottom Row`) in `BaseToolPage` with horizontal `QSplitter` (Canvas left + 3-tab Right Inspector) | Eliminates vertical scrolling needed to adjust parameters while simultaneously reading the Academic Concept or viewing image output. |
| Keep all 24 `operations/` modules and `core/` untouched | Guarantees 100% mathematical fidelity, oral-defense `PX:...` tag continuity, and backward compatibility with unit tests. |
| Retain `ComparisonCanvas` segmented switcher (`Side by Side`, `Original`, `Processed`) | Lets users inspect side-by-side comparisons on wide displays or maximize a single image cleanly on compact `1180 × 740` screens. |
