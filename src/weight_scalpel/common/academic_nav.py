"""Shared Formal Academic Navigation Bar, Slide-Out Hamburger Menu & Section Pagination.

Provides a clean, publication-grade navigation chrome reused across Weight-Scalpel
HTML dashboards (Experiment 02 & Experiment 03) with:
- Sticky paper-white top bar (hamburger button, masthead, experiment switcher, actions)
- Accessible slide-out hamburger drawer (experiments, section TOC, Table/Figure jumps)
- Bottom section pagination footer + URL hash persistence + Escape/keyboard navigation
- Clean @media print rules for academic PDF export
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class NavSection:
    """One top-level report tab/section."""

    tab_id: str
    number: str
    title: str


@dataclass(frozen=True)
class NavAnchor:
    """A direct Table/Figure jump link inside a specific tab."""

    tab_id: str
    anchor_id: str
    label: str


EXPERIMENTS: tuple[dict[str, str], ...] = (
    {
        "id": "hub",
        "code": "Central Hub",
        "short": "★ Central Hub",
        "title": "Central Control Center",
        "subtitle": "All Models, Versions, Tracking & Diffs",
        "href": "../weight_scalpel_central_dashboard.html",
    },
    {
        "id": "exp01",
        "code": "Exp 01",
        "short": "Exp 01 · Probing",
        "title": "Mechanistic Activation Probing",
        "subtitle": "172,032-Neuron & Attention Soft Atlas",
        "href": "../exp01_activation_probing/weight_scalpel_dashboard.html",
    },
    {
        "id": "exp02",
        "code": "Exp 02",
        "short": "Exp 02 · Pruning",
        "title": "Selective Coding Pruning",
        "subtitle": "Strategies S1–S7 & Controls C1–C2",
        "href": "../exp02_domain_pruning/pruning_dashboard.html",
    },
    {
        "id": "exp03",
        "code": "Exp 03",
        "short": "Exp 03 · WSP",
        "title": "Weight-Space Programming",
        "subtitle": "Orthogonal SVD Surgery & Refusal",
        "href": "../exp03_weight_space_programming/wsp_dashboard.html",
    },
)


def academic_nav_css() -> str:
    """Return CSS rules for the sticky academic top bar, hamburger drawer, and pagination footer."""
    return """
  /* Sticky Formal Academic Top Navigation Bar */
  .ws-topbar {
    position: sticky;
    top: 0;
    z-index: 200;
    background: var(--surface);
    border-bottom: 1px solid var(--rule);
    box-shadow: 0 1px 2px rgba(17, 24, 39, 0.05);
    padding: 0 24px;
    height: 56px;
    display: flex;
    align-items: center;
  }
  .ws-topbar-inner {
    width: 100%;
    max-width: 1380px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
  }
  .ws-brand-group {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
  }
  .ws-hamburger {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 36px;
    height: 36px;
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 4px;
    color: var(--ink);
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
    flex-shrink: 0;
  }
  .ws-hamburger:hover, .ws-hamburger:focus-visible {
    background: var(--surface-alt);
    border-color: var(--navy);
    outline: none;
  }
  .ws-brand {
    display: flex;
    align-items: baseline;
    gap: 9px;
    text-decoration: none;
    color: var(--ink);
    white-space: nowrap;
  }
  .ws-brand-title {
    font-family: Georgia, "Times New Roman", Cambria, serif;
    font-weight: 700;
    font-size: 1.02rem;
    letter-spacing: 0.02em;
  }
  .ws-brand-tag {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--navy);
    background: #eff4fa;
    border: 1px solid #cbd9ea;
    padding: 2px 7px;
    border-radius: 3px;
  }

  /* Cross-Experiment Switcher in Top Bar */
  .ws-exp-switcher {
    display: flex;
    align-items: center;
    gap: 4px;
    background: #f3f4f6;
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 3px;
  }
  .ws-exp-link {
    text-decoration: none;
    color: var(--ink-secondary);
    font-size: 0.78rem;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 3px;
    transition: background 0.15s, color 0.15s;
    white-space: nowrap;
  }
  .ws-exp-link:hover {
    color: var(--ink);
    background: #e5e7eb;
  }
  .ws-exp-link.active {
    background: var(--surface);
    color: var(--navy);
    box-shadow: 0 1px 2px rgba(17, 24, 39, 0.08);
  }

  /* Top Bar Action Buttons */
  .ws-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }
  .ws-btn {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: var(--surface);
    color: var(--ink-secondary);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 6px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
    transition: background 0.15s, border-color 0.15s, color 0.15s;
    white-space: nowrap;
  }
  .ws-btn:hover:not(:disabled) {
    background: var(--surface-alt);
    border-color: #9ca3af;
    color: var(--ink);
  }
  .ws-btn:disabled {
    opacity: 0.42;
    cursor: not-allowed;
  }
  .ws-btn-primary {
    background: var(--navy);
    color: #ffffff;
    border-color: var(--navy);
  }
  .ws-btn-primary:hover:not(:disabled) {
    background: #162d4a;
    border-color: #162d4a;
    color: #ffffff;
  }

  /* Sticky Section Tab Bar Positioned Under Topbar */
  .tabs {
    position: sticky;
    top: 56px;
    z-index: 150;
  }
  .section-card, .callout {
    scroll-margin-top: 120px;
  }

  /* Slide-Out Hamburger Navigation Drawer */
  .ws-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(17, 24, 39, 0.36);
    z-index: 300;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s ease;
  }
  .ws-backdrop.open {
    opacity: 1;
    pointer-events: auto;
  }
  .ws-drawer {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    width: 320px;
    max-width: 88vw;
    background: var(--surface);
    border-right: 1px solid var(--rule);
    box-shadow: 4px 0 24px rgba(17, 24, 39, 0.14);
    z-index: 310;
    transform: translateX(-100%);
    transition: transform 0.22s ease;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .ws-drawer.open {
    transform: translateX(0);
  }
  .ws-drawer-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 20px;
    border-bottom: 2px solid var(--rule-strong);
    background: #fafaf8;
  }
  .ws-drawer-head h3 {
    margin: 0;
    font-family: Georgia, "Times New Roman", Cambria, serif;
    font-size: 1.05rem;
    color: var(--ink);
  }
  .ws-drawer-close {
    width: 32px;
    height: 32px;
    border: 1px solid var(--rule);
    border-radius: 4px;
    background: var(--surface);
    color: var(--ink);
    font-size: 1.15rem;
    line-height: 1;
    cursor: pointer;
  }
  .ws-drawer-close:hover {
    background: var(--surface-alt);
    border-color: var(--navy);
  }
  .ws-drawer-body {
    flex: 1;
    overflow-y: auto;
    padding: 16px 18px 28px;
  }
  .ws-drawer-group {
    margin-bottom: 20px;
  }
  .ws-drawer-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--muted);
    padding: 0 6px 6px;
    border-bottom: 1px solid #e5e7eb;
    margin-bottom: 8px;
  }
  .ws-drawer-exp {
    display: block;
    text-decoration: none;
    padding: 9px 10px;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 3px;
    margin-bottom: 4px;
    color: var(--ink);
    transition: background 0.14s, border-color 0.14s;
  }
  .ws-drawer-exp:hover {
    background: var(--surface-alt);
    border-color: #e5e7eb;
    border-left-color: #9ca3af;
  }
  .ws-drawer-exp.active {
    background: #eff4fa;
    border-color: #cbd9ea;
    border-left-color: var(--navy);
  }
  .ws-drawer-exp-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.83rem;
    font-weight: 600;
  }
  .ws-drawer-exp-sub {
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 2px;
  }
  .ws-cur-pill {
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--navy);
    font-weight: 700;
  }
  .ws-drawer-item {
    display: flex;
    align-items: center;
    gap: 8px;
    width: 100%;
    text-align: left;
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 3px;
    padding: 8px 10px;
    font-size: 0.83rem;
    color: var(--ink-secondary);
    cursor: pointer;
    text-decoration: none;
    transition: background 0.14s, color 0.14s;
  }
  .ws-drawer-item:hover {
    background: var(--surface-alt);
    color: var(--ink);
  }
  .ws-drawer-item.active {
    background: #eff4fa;
    color: var(--navy);
    font-weight: 600;
    border-left-color: var(--navy);
  }
  .ws-drawer-num {
    font-variant-numeric: tabular-nums;
    font-size: 0.74rem;
    color: var(--muted);
    width: 18px;
    flex-shrink: 0;
  }

  /* Bottom Section Pagination Footer */
  .ws-pager {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 28px;
    padding-top: 18px;
    border-top: 2px solid var(--rule-strong);
  }
  .ws-pager-status {
    font-size: 0.82rem;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .ws-pager-status strong {
    color: var(--ink);
  }

  @media (max-width: 1020px) {
    .ws-exp-switcher { display: none; }
    .ws-hide-sm { display: none; }
  }
  @media (max-width: 680px) {
    header, .tabs, main { padding-left: 16px; padding-right: 16px; }
    .ws-topbar { padding: 0 14px; }
  }
  @media print {
    .ws-topbar, .ws-drawer, .ws-backdrop, .tabs, .ws-pager, .controls { display: none !important; }
    body { background: #ffffff; }
    .tab-panel { display: block !important; page-break-after: always; }
    .section-card { border: none; padding: 12px 0; break-inside: avoid; }
  }
"""


def academic_nav_html(
    active_exp_id: str,
    sections: list[NavSection],
    anchors: list[NavAnchor],
    markdown_report_href: str,
) -> str:
    """Render sticky top bar and slide-out hamburger drawer HTML."""
    active_meta = next((e for e in EXPERIMENTS if e["id"] == active_exp_id), EXPERIMENTS[-1])

    top_exp_parts: list[str] = []
    drawer_exp_parts: list[str] = []
    for e in EXPERIMENTS:
        is_active = e["id"] == active_exp_id
        active_cls = " active" if is_active else ""
        aria_attr = ' aria-current="page"' if is_active else ""
        cur_pill = '<span class="ws-cur-pill">Current</span>' if is_active else ""
        href = html.escape(e["href"])
        top_exp_parts.append(
            f'<a class="ws-exp-link{active_cls}" href="{href}"{aria_attr}>'
            f"{html.escape(e['short'])}</a>"
        )
        drawer_exp_parts.append(
            f'<a class="ws-drawer-exp{active_cls}" href="{href}">'
            f'<div class="ws-drawer-exp-top">'
            f"<span>{html.escape(e['code'])}: {html.escape(e['title'])}</span>"
            f"{cur_pill}</div>"
            f'<div class="ws-drawer-exp-sub">{html.escape(e["subtitle"])}</div>'
            "</a>"
        )
    top_exp_links = "".join(top_exp_parts)
    drawer_exp_links = "".join(drawer_exp_parts)

    drawer_sections = "".join(
        f'<button type="button" class="ws-drawer-item{" active" if idx == 0 else ""}" '
        f'data-drawer-tab="{html.escape(s.tab_id)}" '
        f"onclick=\"wsNavigateTab('{html.escape(s.tab_id)}', true)\">"
        f'<span class="ws-drawer-num">{html.escape(s.number)}</span>'
        f"<span>{html.escape(s.title)}</span>"
        "</button>"
        for idx, s in enumerate(sections)
    )

    drawer_anchors = "".join(
        '<button type="button" class="ws-drawer-item" '
        f"onclick=\"wsJumpToAnchor('{html.escape(a.tab_id)}', '{html.escape(a.anchor_id)}')\">"
        '<span class="ws-drawer-num">&sect;</span>'
        f"<span>{html.escape(a.label)}</span>"
        "</button>"
        for a in anchors
    )

    return f"""
<nav class="ws-topbar" aria-label="Primary report navigation">
  <div class="ws-topbar-inner">
    <div class="ws-brand-group">
      <button type="button" id="ws-menu-btn" class="ws-hamburger"
              aria-label="Open navigation menu" aria-expanded="false" aria-controls="ws-drawer"
              onclick="wsToggleDrawer()">
        <svg width="18" height="18" viewBox="0 0 18 18" fill="none" aria-hidden="true">
          <path d="M2.25 4.5H15.75M2.25 9H15.75M2.25 13.5H15.75"
                stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
        </svg>
      </button>
      <a class="ws-brand" href="#top" onclick="wsScrollTop(event)">
        <span class="ws-brand-title">Weight-Scalpel</span>
        <span class="ws-brand-tag">{html.escape(active_meta["code"])}</span>
      </a>
    </div>

    <div class="ws-exp-switcher" role="navigation" aria-label="Experiment switcher">
      {top_exp_links}
    </div>

    <div class="ws-actions">
      <button type="button" id="ws-top-prev" class="ws-btn"
              onclick="wsStepSection(-1)" title="Previous section (Alt+Left)">
        &larr; <span class="ws-hide-sm">Prev</span>
      </button>
      <button type="button" id="ws-top-next" class="ws-btn"
              onclick="wsStepSection(1)" title="Next section (Alt+Right)">
        <span class="ws-hide-sm">Next</span> &rarr;
      </button>
      <a class="ws-btn ws-hide-sm" href="../../docs/weight_scalpel_presentation.pdf"
         target="_blank" rel="noopener" title="Open 16-slide 16:9 Video Walkthrough Deck (PDF)">
        Slides (PDF)
      </a>
      <button type="button" class="ws-btn ws-btn-primary ws-hide-sm"
              onclick="window.print()" title="Print or save academic PDF">
        Print / PDF
      </button>
      <button type="button" class="ws-btn" onclick="wsScrollTop()" title="Scroll to top">
        &uarr; Top
      </button>
    </div>
  </div>
</nav>

<div id="ws-backdrop" class="ws-backdrop" onclick="wsCloseDrawer()" aria-hidden="true"></div>

<aside id="ws-drawer" class="ws-drawer" aria-label="Navigation drawer" aria-hidden="true">
  <div class="ws-drawer-head">
    <h3>Publication Navigation</h3>
    <button type="button" class="ws-drawer-close"
            aria-label="Close navigation menu" onclick="wsCloseDrawer()">&times;</button>
  </div>
  <div class="ws-drawer-body">
    <div class="ws-drawer-group">
      <div class="ws-drawer-label">Sequential Experiments</div>
      {drawer_exp_links}
    </div>

    <div class="ws-drawer-group">
      <div class="ws-drawer-label">Report Sections ({html.escape(active_meta["code"])})</div>
      {drawer_sections}
    </div>

    <div class="ws-drawer-group">
      <div class="ws-drawer-label">Direct Table &amp; Figure Jumps</div>
      {drawer_anchors}
    </div>

    <div class="ws-drawer-group">
      <div class="ws-drawer-label">Unified Publication Deliverables (Exp 01&ndash;03)</div>
      <a class="ws-drawer-item" href="../../docs/weight_scalpel_whitepaper.docx"
         target="_blank" rel="noopener">
        <span class="ws-drawer-num">&#128196;</span><span>Unified 3-Exp White Paper (DOCX)</span>
      </a>
      <a class="ws-drawer-item" href="../../docs/weight_scalpel_presentation.pdf"
         target="_blank" rel="noopener">
        <span class="ws-drawer-num">&#127916;</span><span>16-Slide Video Presentation Deck (PDF)</span>
      </a>
    </div>

    <div class="ws-drawer-group">
      <div class="ws-drawer-label">Utilities &amp; Artifacts</div>
      <button type="button" class="ws-drawer-item" onclick="wsCloseDrawer(); window.print();">
        <span class="ws-drawer-num">&#9113;</span><span>Print / Save Academic PDF</span>
      </button>
      <a class="ws-drawer-item" href="{html.escape(markdown_report_href)}"
         target="_blank" rel="noopener">
        <span class="ws-drawer-num">&#9776;</span><span>Open Markdown Technical Report</span>
      </a>
      <a class="ws-drawer-item" href="https://github.com/aitodayclub/weight-scalpel"
         target="_blank" rel="noopener">
        <span class="ws-drawer-num">&#8599;</span><span>GitHub Repository (weight-scalpel)</span>
      </a>
      <button type="button" class="ws-drawer-item" onclick="wsCloseDrawer(); wsScrollTop();">
        <span class="ws-drawer-num">&uarr;</span><span>Return to Top</span>
      </button>
    </div>
  </div>
</aside>
"""


def academic_pager_html(first_section_title: str, total_sections: int) -> str:
    """Render bottom academic pagination bar inside <main>."""
    return f"""
  <footer class="ws-pager" aria-label="Section pagination">
    <button type="button" id="ws-bot-prev" class="ws-btn" onclick="wsStepSection(-1)">
      &larr; Previous Section
    </button>
    <div class="ws-pager-status">
      Section <strong id="ws-sec-idx">1</strong> of <strong>{total_sections}</strong> &middot;
      <strong id="ws-sec-name">{html.escape(first_section_title)}</strong>
    </div>
    <div style="display:flex; gap:8px;">
      <button type="button" class="ws-btn" onclick="wsScrollTop()">&uarr; Top</button>
      <button type="button" id="ws-bot-next" class="ws-btn ws-btn-primary"
              onclick="wsStepSection(1)">Next Section &rarr;</button>
    </div>
  </footer>
"""


def academic_nav_js(sections: list[NavSection]) -> str:
    """Return shared JS controlling hamburger drawer, tabs, anchors, and pagination."""
    sec_payload = json.dumps(
        [{"id": s.tab_id, "num": s.number, "title": s.title} for s in sections],
        ensure_ascii=False,
    )
    return f"""
const WS_SECTIONS = {sec_payload};
let wsActiveTabId = WS_SECTIONS[0].id;

function wsOpenDrawer() {{
  const drawer = document.getElementById('ws-drawer');
  const backdrop = document.getElementById('ws-backdrop');
  const btn = document.getElementById('ws-menu-btn');
  drawer.classList.add('open');
  backdrop.classList.add('open');
  drawer.setAttribute('aria-hidden', 'false');
  btn.setAttribute('aria-expanded', 'true');
  document.body.style.overflow = 'hidden';
}}

function wsCloseDrawer() {{
  const drawer = document.getElementById('ws-drawer');
  const backdrop = document.getElementById('ws-backdrop');
  const btn = document.getElementById('ws-menu-btn');
  drawer.classList.remove('open');
  backdrop.classList.remove('open');
  drawer.setAttribute('aria-hidden', 'true');
  btn.setAttribute('aria-expanded', 'false');
  document.body.style.overflow = '';
}}

function wsToggleDrawer() {{
  const drawer = document.getElementById('ws-drawer');
  if (drawer.classList.contains('open')) wsCloseDrawer();
  else wsOpenDrawer();
}}

function wsScrollTop(evt) {{
  if (evt) evt.preventDefault();
  window.scrollTo({{ top: 0, behavior: 'smooth' }});
}}

function wsSyncNavUI(tabId) {{
  wsActiveTabId = tabId;
  const idx = Math.max(0, WS_SECTIONS.findIndex(s => s.id === tabId));
  const sec = WS_SECTIONS[idx];

  // Sync top tab strip
  document.querySelectorAll('.tab-btn').forEach(b => {{
    b.classList.toggle('active', b.getAttribute('data-tab-target') === tabId);
  }});
  // Sync drawer section list
  document.querySelectorAll('[data-drawer-tab]').forEach(b => {{
    b.classList.toggle('active', b.getAttribute('data-drawer-tab') === tabId);
  }});
  // Sync Prev/Next buttons & footer counter
  const isFirst = idx === 0;
  const isLast = idx === WS_SECTIONS.length - 1;
  ['ws-top-prev', 'ws-bot-prev'].forEach(id => {{
    const el = document.getElementById(id);
    if (el) el.disabled = isFirst;
  }});
  ['ws-top-next', 'ws-bot-next'].forEach(id => {{
    const el = document.getElementById(id);
    if (el) el.disabled = isLast;
  }});
  const idxEl = document.getElementById('ws-sec-idx');
  const nameEl = document.getElementById('ws-sec-name');
  if (idxEl) idxEl.textContent = String(idx + 1);
  if (nameEl && sec) nameEl.textContent = sec.title;
}}

function wsNavigateTab(tabId, closeDrawerAndScroll) {{
  if (!WS_SECTIONS.some(s => s.id === tabId)) return;
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  const target = document.getElementById(tabId);
  if (target) target.classList.add('active');
  wsSyncNavUI(tabId);
  if (history.replaceState) {{
    history.replaceState(null, '', '#' + tabId);
  }}
  if (closeDrawerAndScroll) {{
    wsCloseDrawer();
    window.scrollTo({{ top: 0, behavior: 'smooth' }});
  }}
  setTimeout(() => window.dispatchEvent(new Event('resize')), 45);
}}

function switchTab(id, _btn) {{
  wsNavigateTab(id, false);
}}

function wsStepSection(delta) {{
  const idx = WS_SECTIONS.findIndex(s => s.id === wsActiveTabId);
  const next = idx + delta;
  if (next >= 0 && next < WS_SECTIONS.length) {{
    wsNavigateTab(WS_SECTIONS[next].id, true);
  }}
}}

function wsJumpToAnchor(tabId, anchorId) {{
  wsNavigateTab(tabId, false);
  wsCloseDrawer();
  setTimeout(() => {{
    const el = document.getElementById(anchorId);
    if (el) el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
    window.dispatchEvent(new Event('resize'));
  }}, 70);
}}

document.addEventListener('keydown', (e) => {{
  if (e.key === 'Escape') wsCloseDrawer();
  if (e.altKey && e.key === 'ArrowRight') wsStepSection(1);
  if (e.altKey && e.key === 'ArrowLeft') wsStepSection(-1);
}});

// Restore tab from URL hash if present
(function wsInitHash() {{
  const hash = (window.location.hash || '').replace(/^#/, '');
  if (hash && WS_SECTIONS.some(s => s.id === hash)) {{
    wsNavigateTab(hash, false);
  }} else {{
    wsSyncNavUI(WS_SECTIONS[0].id);
  }}
}})();
"""
