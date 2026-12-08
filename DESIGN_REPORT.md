# Design Report — Operator-First Dark Theme and Layout

## 1. What Was Wrong for an Operator

1. **Too much technical clutter before the answer:** An operator opening the old app saw raw metrics, multiple captions, and model internals before getting a clear answer to: *is tomorrow busy or quiet, when are the peaks, how many rentals should we expect, and can we trust it?*
2. **Warnings were scattered:** Caution notices appeared separately from the main summary, making it easy to miss why a holiday or bad-weather day had lower confidence.
3. **Default Streamlit styling:** White/gray default cards, inconsistent spacing, low-contrast captions, and generic line colors made peak hours and uncertainty bands harder to scan quickly.
4. **Wording implied stock instructions:** Earlier phrasing ("bikes to prepare") could be misread as telling an operator how many bikes to stock or move, even though the dataset only contains system-wide hourly rental totals and no station inventory.

---

## 2. What Changed and Why

1. **Added "Tomorrow at a glance" card at the top:**
   - Shows the selected date, busy level compared with a typical day of the same weekday, **expected rentals (demand estimate)** with its 80% range, the **top 3 peak hours** as three tiles, a **confidence tag** (`High`, `Medium`, `Low` with an inline SVG icon and word, plus the exact reason next to it on holidays or bad weather), and one plain recommendation sentence ending with `"Check station stock before moving bikes."`
   - Consolidated all warnings inside this single card so each warning appears once.
2. **Upgraded the 24-hour chart:**
   - Predicted rentals in the accent color (`#4F9D8F`), actual rentals in light gray dashed (`#C8C8C8`), 10th to 90th percentile prediction band as a soft `#4F9D8F` area, and circle markers on the top 3 peak hours on a flat `#1F1F1F` background.
3. **Reorganized "Why this forecast" and "How good is this model":**
   - Day-level explanation appears first as 3 to 4 short rows with `↑` and `↓` arrows, rental counts, and plain reasons, followed by peak-hour expanders (with the first peak hour open by default).
   - "How good is this model" translates MAE and RMSE into plain language (`"Average miss: about N rentals per hour"`) with technical metric names in a caption below.
4. **Restyled `Model comparison` and `Explanation validation` tabs:**
   - Custom flat dark tables with the selected model row highlighted (`#272727` background with `#4F9D8F` top/bottom border).
   - Kept the **"Simulated weather forecast, offline experiment"** in its own separate table below the forecast-time-only table.
5. **Wording sweep & friendly error handling:**
   - Replaced all claims of bike stocking/rebalancing quantities with `"expected rentals (demand estimate)"`, removed hyphens inside sentences (except real compound words), removed all emojis, and added friendly error messages if data files are missing.
   - Zero numbers were changed from the end of Phase 1.

---

## 3. Design Tokens Used

- **Font:** `Geist` (Google Fonts via CSS, `sans-serif` fallback), no italics, maximum weight `600` (semibold).
- **Type scale (px):** `12, 14, 16, 18, 20, 24, 30, 36, 48` — Title `36px`, section headings `24px`, card titles `18px`, body `16px`, captions `14px` and chart axis labels `12px`.
- **Spacing scale (px):** `0, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64` as CSS variables (`--sp-*`).
- **Radii (px):** `8px` small elements/tiles, `12px` cards, `16px` panels (inner radius = outer radius minus padding).
- **Flat dark palette (no gradients, no shadows):** Page `#181818`, cards `#1F1F1F`, selected `#272727`, dividers `#313131`, control borders `#6B6B6B`.
- **Text:** Primary `#F2F2F2`, secondary `#C8C8C8`, subtle `#9A9A9A`.
- **Accent & status:** Accent `#4F9D8F`, success `#5FB37A`, warning `#E0B04A`, error `#E5645A` (always paired with SVG icon + word).
- **Accessibility & mobile:** `>= 44px` tap targets on inputs, tabs, and expanders; `2px solid #4F9D8F` keyboard focus outline; responsive CSS `@media (max-width: 640px)` stacking all grids cleanly at `390px` width.
- **Files:** `.streamlit/config.toml` and `styles.css` loaded by `app.py`.

---

## 4. Anything Not Possible in Streamlit

- **Native `st.dataframe` styling:** Streamlit's built-in `st.dataframe` uses a canvas/glide-data-grid renderer that ignores custom CSS fonts, flat dark borders, and selected-row highlighting. To achieve exact Geist typography, `#1F1F1F` / `#272727` flat backgrounds, and `#4F9D8F` selected-row highlights, tables were rendered as responsive HTML tables inside `.table-scroll` containers.
- **Native calendar/dropdown popovers:** Streamlit's BaseWeb date-picker calendar popup and selectbox dropdown menu portal outside the main container, so some internal popover hover states inherit Streamlit's dark theme rather than every custom CSS token.

