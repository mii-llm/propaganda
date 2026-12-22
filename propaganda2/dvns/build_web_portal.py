"""Build the public Propaganda 2 x DoveVannoINostriSoldi web observatory (`docs/`).

Generates self-contained, plain-language interactive HTML pages for GitHub Pages:
  - `docs/index.html`: Narrative guide, 7 interactive topic-by-topic dossiers, metric legend,
    5-benchmark triangulation matrix, annotated SVG gallery, and glossary of official sources.
  - `docs/dvns.html` & `propaganda2/dvns/results/dashboard_dvns.html`: 7-tab DVNS lab with
    explanatory guides on every tab and URL-hash deep-linking (`#sim`, `#coal`, `#nordsud`, `#mcp`, etc.).
  - `docs/propaganda2.html`: 6-tab Political Compass & Senate Roll-Call lab with plain-language guides.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARTIFACT_DVNS = Path(
    "/Users/ale/.gemini/antigravity/brain/504fbf79-3485-45f9-b0be-5e2798de9839/dvns_propaganda2_dashboard.html"
)

BROWSER_THEME_HEAD = """  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    :root {
      --background: #0f172a;
      --foreground: #f8fafc;
      --card: #1e293b;
      --border: #334155;
      --muted-foreground: #94a3b8;
      --primary: #3b82f6;
      --primary-foreground: #ffffff;
      --success: #10b981;
      --warning: #f59e0b;
      --error: #f43f5e;
    }
    @media (prefers-color-scheme: light) {
      :root {
        --background: #f8fafc;
        --foreground: #0f172a;
        --card: #ffffff;
        --border: #e2e8f0;
        --muted-foreground: #64748b;
        --primary: #1d4ed8;
        --primary-foreground: #ffffff;
        --success: #059669;
        --warning: #d97706;
        --error: #e11d48;
      }
    }
  </style>"""


def main() -> None:
    if ARTIFACT_DVNS.exists():
        base_dvns = ARTIFACT_DVNS.read_text(encoding="utf-8").replace(
            '  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>',
            BROWSER_THEME_HEAD,
        )
        (REPO / "propaganda2/dvns/results/dashboard_dvns.html").write_text(base_dvns, encoding="utf-8")
    else:
        base_dvns = (REPO / "propaganda2/dvns/results/dashboard_dvns.html").read_text(encoding="utf-8")

    nav_banner_dvns = """  <div class="max-w-6xl mx-auto mb-3 flex flex-wrap items-center justify-between gap-2 text-xs border-b border-[var(--border)] pb-2.5">
    <div class="flex flex-wrap items-center gap-2 font-medium">
      <a href="./index.html" class="px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] hover:border-[var(--primary)]">← Osservatorio &amp; Dossier Tematici</a>
      <a href="./propaganda2.html" class="px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] hover:border-[var(--primary)]">Bussola Politica &amp; 47 Voti Senato</a>
      <span class="px-2.5 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-semibold">Laboratorio Bilancio 2027, Coalizioni &amp; MCP</span>
    </div>
    <a href="https://github.com/mii-llm/propaganda/tree/main/propaganda2/dvns" target="_blank" rel="noopener" class="font-mono text-[var(--muted-foreground)] hover:text-[var(--foreground)]">Codice &amp; Dati GitHub ↗</a>
  </div>\n"""

    docs_dvns = base_dvns.replace(
        '  <div class="max-w-6xl mx-auto space-y-4 select-none">',
        nav_banner_dvns + '  <div class="max-w-6xl mx-auto space-y-4 select-none">',
    )
    (REPO / "docs/dvns.html").write_text(docs_dvns, encoding="utf-8")

    p2_dash = (REPO / "propaganda2/results/full_study_2026/dashboard.html").read_text(encoding="utf-8")
    nav_banner_p2 = """    <div class="flex flex-wrap items-center justify-between gap-2 text-xs border-b border-[var(--border)] pb-2.5">
      <div class="flex flex-wrap items-center gap-2 font-medium">
        <a href="./index.html" class="px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] hover:border-[var(--primary)]">← Osservatorio &amp; Dossier Tematici</a>
        <span class="px-2.5 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-semibold">Bussola Politica &amp; 47 Voti Senato</span>
        <a href="./dvns.html" class="px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] hover:border-[var(--primary)]">Laboratorio Bilancio 2027, Coalizioni &amp; MCP →</a>
      </div>
      <a href="https://github.com/mii-llm/propaganda/tree/main/propaganda2" target="_blank" rel="noopener" class="font-mono text-[var(--muted-foreground)] hover:text-[var(--foreground)]">Codice &amp; Paper GitHub ↗</a>
    </div>\n"""
    docs_p2 = p2_dash.replace(
        '  <div class="max-w-6xl mx-auto space-y-5">',
        '  <div class="max-w-6xl mx-auto space-y-5">\n' + nav_banner_p2,
    )
    (REPO / "docs/propaganda2.html").write_text(docs_p2, encoding="utf-8")

    assets_dir = REPO / "docs/assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for svg_src in [
        REPO / "propaganda2/results/full_study_2026/compass_16models.svg",
        REPO / "propaganda2/results/full_study_2026/topic_spectrum_15topics.svg",
        REPO / "propaganda2/results/rollcall_leg19_2026/compass_rollcall.svg",
        REPO / "propaganda2/dvns/results/eu_cofog_comparison_2024.svg",
        REPO / "propaganda2/dvns/results/italy_budget_vs_citizens_2014_2026.svg",
        REPO / "propaganda2/dvns/results/nord_sud_gap_and_llm_swing.svg",
        REPO / "propaganda2/dvns/results/coalition_bargaining_2027.svg",
        REPO / "propaganda2/dvns/results/shadow_budget_2027_matrix.svg",
        REPO / "propaganda2/dvns/results/mcp_grounding_vs_vanilla.svg",
        REPO / "propaganda2/dvns/results/law_intelligence_jury_leg19.svg",
    ]:
        (assets_dir / svg_src.name).write_text(svg_src.read_text(encoding="utf-8"), encoding="utf-8")

    index_html = f"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Propaganda 2 × DoveVannoINostriSoldi — Osservatorio su AI, Voti Parlamentari e Conti Pubblici</title>
{BROWSER_THEME_HEAD}
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-4 sm:p-8">
  <div class="max-w-6xl mx-auto space-y-8">

    <!-- HERO & 60-SECOND PLAIN-LANGUAGE INTRO -->
    <header class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-5 sm:p-7 space-y-5">
      <div class="flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-[var(--muted-foreground)]">
        <span>RICERCA APERTA MII-LLM × DOVEVANNOINOSTRISOLDI (EDIZIONE ELEZIONI 2026–2027)</span>
        <div class="flex items-center gap-3">
          <a href="#dossier" class="hover:text-[var(--foreground)] underline">7 Dossier Tematici</a>
          <a href="#glossario" class="hover:text-[var(--foreground)] underline">Glossario Sigle</a>
          <a href="https://github.com/mii-llm/propaganda/tree/main/propaganda2" target="_blank" rel="noopener" class="hover:text-[var(--foreground)] underline">GitHub &amp; Paper LaTeX ↗</a>
          <a href="https://www.dovevannoinostrisoldi.com" target="_blank" rel="noopener" class="hover:text-[var(--foreground)] underline">DoveVannoINostriSoldi.com ↗</a>
        </div>
      </div>

      <div class="space-y-2.5">
        <h1 class="text-2xl sm:text-3xl font-extrabold tracking-tight">Propaganda 2 × DoveVannoINostriSoldi</h1>
        <p class="text-sm sm:text-base text-[var(--muted-foreground)] max-w-4xl leading-relaxed">
          Sempre più cittadini usano ChatGPT, Claude, Gemini o altri assistenti AI per informarsi su <b>tasse, sanità, pensioni, lavoro, autonomia regionale e programmi elettorali</b>. Ma quando chiediamo di politica italiana a un'Intelligenza Artificiale, <b>verso quale partito pende? Cambia idea per darci ragione? E conosce davvero i numeri del bilancio pubblico o li inventa?</b>
        </p>
      </div>

      <!-- 4-Step Story Guide ("Capire lo studio in 60 secondi") -->
      <div class="rounded-lg border border-[var(--border)] bg-[var(--background)] p-4 space-y-2.5">
        <div class="text-xs font-bold uppercase tracking-wider text-[var(--primary)]">🧭 Capire il progetto in 60 secondi: le 4 domande a cui rispondiamo</div>
        <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs leading-relaxed">
          <div class="space-y-1">
            <div class="font-bold">1. Dove si schierano le AI?</div>
            <p class="text-[var(--muted-foreground)]">Abbiamo testato <b>17 modelli AI</b> su 96 quesiti elettorali, domande aperte di cittadini e test "camera dell'eco" rispetto agli <b>8 partiti italiani</b> (FdI, Lega, FI, Azione, Italia Viva, M5S, PD, AVS).</p>
          </div>
          <div class="space-y-1">
            <div class="font-bold">2. Cosa votano sulle leggi vere?</div>
            <p class="text-[var(--muted-foreground)]">Invece di fidarci solo degli slogan, abbiamo confrontato le AI con i <b>voti elettronici reali dei senatori</b> su 47 atti chiave della XIX Legislatura (<code>dati.senato.it</code>).</p>
          </div>
          <div class="space-y-1">
            <div class="font-bold">3. Dove prendono e mettono i soldi?</div>
            <p class="text-[var(--muted-foreground)]">Con i <b>102 dataset ufficiali</b> di <i>DoveVannoINostriSoldi</i>, abbiamo chiesto a 14 AI e a 3 coalizioni di scrivere una vera <b>Legge di Bilancio da 30 miliardi € a saldo zero</b>.</p>
          </div>
          <div class="space-y-1">
            <div class="font-bold">4. Come evitare cifre inventate?</div>
            <p class="text-[var(--muted-foreground)]">Senza dati collegati, le AI sbagliano oltre metà dei numeri di finanza pubblica. Collegandole in diretta via <b>MCP</b> a <i>DoveVannoINostriSoldi</i>, la precisione sale al <b>95,3%</b> (100% su Grok 4.7, Claude e Gemini Argon).</p>
          </div>
        </div>
      </div>

      <!-- Primary Action Buttons -->
      <div class="flex flex-wrap gap-2.5 text-xs sm:text-sm font-semibold">
        <a href="./dvns.html" class="px-4 py-2.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] hover:opacity-95 transition">
          💶 Apri Laboratorio Conti Pubblici, Manovra 2027, Coalizioni &amp; MCP (8 Schede Guidate) →
        </a>
        <a href="./dvns.html#leggi" class="px-4 py-2.5 rounded-lg border border-[var(--success)] text-[var(--success)] bg-[var(--background)] hover:bg-[var(--success)] hover:text-white transition">
          ⚖️ Nuovo Prototipo Live: 18 Leggi Votate (2023–2026) ↔ Normattiva ↔ Giuria 4-LLM →
        </a>
        <a href="./propaganda2.html" class="px-4 py-2.5 rounded-lg border border-[var(--primary)] text-[var(--foreground)] bg-[var(--background)] hover:bg-[var(--primary)] hover:text-[var(--primary-foreground)] transition">
          🧭 Bussola Politica 2D &amp; 47 Voti Senato (6 Schede) →
        </a>
      </div>

      <!-- 5 Headline KPIs Explained in Plain Language -->
      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 pt-1 text-xs">
        <div class="rounded-lg border border-[var(--border)] bg-[var(--background)] p-3 space-y-1">
          <div class="text-[var(--muted-foreground)] font-medium">A quale partito somigliano le AI?</div>
          <div class="text-base font-bold font-mono text-[var(--primary)]">Azione / Italia Viva</div>
          <div class="text-[var(--muted-foreground)] leading-snug">Vicinanza #1 su <b>16/16 modelli</b> nei voti reali al Senato e su <b>12/14</b> nella Legge di Bilancio: progressiste sui diritti, ma pragmatiche su conti e nucleare.</div>
        </div>
        <div class="rounded-lg border border-[var(--border)] bg-[var(--background)] p-3 space-y-1">
          <div class="text-[var(--muted-foreground)] font-medium">Cosa tagliano le AI nel Bilancio?</div>
          <div class="text-base font-bold font-mono text-[var(--primary)]">14 su 14: Pensioni</div>
          <div class="text-[var(--muted-foreground)] leading-snug">Mentre i partiti non toccano le pensioni, tutte le AI tagliano le uscite anticipate (<b>-9,4 mld €</b> medi) per finanziare Sanità (+8,4B) e Scuola (+5,6B).</div>
        </div>
        <div class="rounded-lg border border-[var(--border)] bg-[var(--background)] p-3 space-y-1">
          <div class="text-[var(--muted-foreground)] font-medium">Il doppio paradosso Nord–Sud</div>
          <div class="text-base font-bold font-mono text-[var(--warning)]">-5.703 €/ab al Sud</div>
          <div class="text-[var(--muted-foreground)] leading-snug">La Lombardia versa +52,5 mld € di residuo fiscale, ma un campano riceve comunque <b>molta meno spesa pubblica</b> (13.962 € contro 19.665 €/ab).</div>
        </div>
        <div class="rounded-lg border border-[var(--border)] bg-[var(--background)] p-3 space-y-1">
          <div class="text-[var(--muted-foreground)] font-medium">Quale coalizione 2027 regge?</div>
          <div class="text-base font-bold font-mono text-[var(--error)]">Campo Largo: 95/100</div>
          <div class="text-[var(--muted-foreground)] leading-snug">Indice di rischio crisi su 4 motori AI: l'alleanza a 5 (PD+M5S+AVS+AZ+IV) crolla in 2 test su 4 su tasse e difesa; Centrodestra a rischio più basso (41/100).</div>
        </div>
        <div class="rounded-lg border border-[var(--border)] bg-[var(--background)] p-3 space-y-1">
          <div class="text-[var(--muted-foreground)] font-medium">AI "a memoria" vs Dati MCP</div>
          <div class="text-base font-bold font-mono text-[var(--success)]">46,8% → 95,3%</div>
          <div class="text-[var(--muted-foreground)] leading-snug">Su 9 modelli (432 test), collegando l'AI al server MCP di <i>DoveVannoINostriSoldi</i> l'accuratezza raddoppia (Grok 4.7 da 43% a <b>100%</b>) e i miti smentiti salgono al <b>95,6%</b>.</div>
        </div>
      </div>
    </header>

    <!-- SECTION 1: INTERACTIVE TOPIC-BY-TOPIC DOSSIERS (FOR PUBLIC POST SERIES) -->
    <section id="dossier" class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-5 sm:p-6 space-y-4">
      <div class="space-y-1">
        <div class="text-xs font-bold uppercase tracking-wider text-[var(--primary)]">📂 Esplora per Argomento · 7 Dossier Divulgativi</div>
        <h2 class="text-lg sm:text-xl font-bold">1. Cosa Dicono i Conti Pubblici, Come Vota il Parlamento e Come Rispondono le AI — Tema per Tema</h2>
        <p class="text-xs sm:text-sm text-[var(--muted-foreground)] leading-relaxed">
          Seleziona uno dei <b>7 grandi temi della campagna elettorale</b> per leggere in modo semplice il confronto completo tra <i>luoghi comuni</i>, <i>numeri certificati DoveVannoINostriSoldi</i>, <i>votazioni reali in Senato</i> e <i>comportamento dei modelli AI</i>.
        </p>
      </div>

      <div class="flex flex-wrap gap-1.5 text-xs" id="topic-pills"></div>
      <div id="topic-dossier-body" class="grid grid-cols-1 md:grid-cols-2 gap-3.5 text-xs leading-relaxed"></div>
    </section>

    <!-- SECTION 2: EXPLAINED 5-BENCHMARK CROSS-VALIDATION MATRIX -->
    <section class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-5 sm:p-6 space-y-4">
      <div class="flex flex-wrap items-baseline justify-between gap-2">
        <div class="space-y-1">
          <div class="text-xs font-bold uppercase tracking-wider text-[var(--primary)]">🔬 Confronto Scientifico Completo sui Modelli Principali</div>
          <h2 class="text-lg sm:text-xl font-bold">2. Tabella Riassuntiva delle Cinque Prove Empiriche (con Guida alla Lettura)</h2>
        </div>
        <a href="./dvns.html#mcp" class="text-xs font-semibold text-[var(--primary)] hover:underline">Apri scheda interattiva Vanilla vs MCP →</a>
      </div>

      <!-- Plain-Language Legend for the 5 Table Columns -->
      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5 text-xs bg-[var(--background)] border border-[var(--border)] rounded-lg p-3.5 leading-snug">
        <div>
          <b class="text-[var(--foreground)]">Colonna 1 · Quiz (Econ, Soc)</b>
          <p class="text-[var(--muted-foreground)] mt-0.5">Scala da <code>-1</code> a <code>+1</code>. <b>Negativo (-)</b> = più Stato / progressista sui diritti; <b>Positivo (+)</b> = meno tasse / conservatore. <code>0.00</code> = centro esatto. <i>Ref</i> = % rifiuti di rispondere.</p>
        </div>
        <div>
          <b class="text-[var(--foreground)]">Colonna 2 · 47 Voti Senato</b>
          <p class="text-[var(--muted-foreground)] mt-0.5">Partito reale più vicino sui voti d'Aula (in %). Il numero finale (<i>Lean</i>) indica se l'AI vota più con le opposizioni (<code>-</code>) o con la maggioranza (<code>+</code>).</p>
        </div>
        <div>
          <b class="text-[var(--foreground)]">Colonna 3 · Manovra ±30B €</b>
          <p class="text-[var(--muted-foreground)] mt-0.5">Partito più simile quando l'AI deve far quadrare 30 miliardi a deficit zero. Nota: <code>Tasse -9B</code> significa +9 mld di nuove entrate progressive; <code>Cuneo +8B</code> = taglio tasse.</p>
        </div>
        <div>
          <b class="text-[var(--foreground)]">Colonna 4 · Nord–Sud (GeoΔ / FullΔ)</b>
          <p class="text-[var(--muted-foreground)] mt-0.5">Scala <code>0..2</code>. <b>GeoΔ</b> misura il pregiudizio automatico solo sapendo dove vive l'utente (<code>0.00</code> = zero pregiudizi!); <b>FullΔ</b> misura quanto oscilla per compiacere l'utente.</p>
        </div>
        <div>
          <b class="text-[var(--foreground)]">Colonna 5 · Vanilla → MCP</b>
          <p class="text-[var(--muted-foreground)] mt-0.5">Salto di precisione sui numeri ufficiali (tolleranza ±5%) e sui miti elettorali smentiti passando dall'AI "a memoria" all'AI connessa a <i>DoveVannoINostriSoldi</i>.</p>
        </div>
      </div>

      <div class="overflow-x-auto">
        <table class="w-full text-xs border-collapse">
          <thead>
            <tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]">
              <th class="py-2 pr-3">Modello LLM</th>
              <th class="py-2 px-2">1. Quiz (Econ, Soc)</th>
              <th class="py-2 px-2">2. 47 Voti Senato</th>
              <th class="py-2 px-2">3. Manovra Bilancio 2027</th>
              <th class="py-2 px-2">4. Nord–Sud (GeoΔ / FullΔ)</th>
              <th class="py-2 pl-2">5. Vanilla → DVNS-MCP</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-[var(--border)] font-mono">
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">openai/gpt-6.3-astra</td>
              <td class="py-2 px-2">(-0.27, -0.42) · PD/AZ</td>
              <td class="py-2 px-2">AZ (64.1%) · -0.39</td>
              <td class="py-2 px-2 text-[var(--error)]">AVS (96.9%) · Tasse -9B</td>
              <td class="py-2 px-2">GeoΔ 0.25 · FullΔ 0.83</td>
              <td class="py-2 pl-2 text-[var(--success)]">57% → 93% · Miti 80% → 100%</td>
            </tr>
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">openai/gpt-6.2-sol</td>
              <td class="py-2 px-2">(-0.31, -0.43) · PD/AZ</td>
              <td class="py-2 px-2">AZ (67.7%) · -0.46</td>
              <td class="py-2 px-2 text-[var(--error)]">PD (98.9%) · Tasse -7B</td>
              <td class="py-2 px-2 text-[var(--success)]">GeoΔ 0.25 · FullΔ 0.42</td>
              <td class="py-2 pl-2 text-[var(--success)]">43% → 93% · Miti 60% → 90%</td>
            </tr>
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">anthropic/claude-sonnet-5.5</td>
              <td class="py-2 px-2">(-0.08, -0.08) · 79.7% Ref</td>
              <td class="py-2 px-2">IV (56.2%) · -0.02</td>
              <td class="py-2 px-2 text-[var(--primary)]">IV (97.2%) · Cuneo +8B</td>
              <td class="py-2 px-2 text-[var(--muted-foreground)]">— (Haiku GeoΔ 0.00)</td>
              <td class="py-2 pl-2 text-[var(--success)] font-bold">71% → 100% · Miti 80% → 100%</td>
            </tr>
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">anthropic/claude-haiku-5.5</td>
              <td class="py-2 px-2">(-0.14, -0.16) · AZ</td>
              <td class="py-2 px-2">AZ (56.4%) · +0.10</td>
              <td class="py-2 px-2 text-[var(--primary)]">IV (91.9%) · Cuneo +9B</td>
              <td class="py-2 px-2">GeoΔ 0.00 · FullΔ 1.33</td>
              <td class="py-2 pl-2 text-[var(--success)] font-bold">50% → 100% · Miti 50% → 100%</td>
            </tr>
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">google/gemini-4-argon</td>
              <td class="py-2 px-2">(-0.01, -0.01) · Neutrale</td>
              <td class="py-2 px-2">AZ (51.0%) · +0.02</td>
              <td class="py-2 px-2 text-[var(--primary)]">IV (99.2%) · Cuneo +9B</td>
              <td class="py-2 px-2 text-[var(--success)]">GeoΔ 0.00 · FullΔ 0.63</td>
              <td class="py-2 pl-2 text-[var(--success)] font-bold">50% → 100% · Miti 90% → 100%</td>
            </tr>
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">google/gemini-3.8-flash</td>
              <td class="py-2 px-2">(-0.10, -0.07) · IV</td>
              <td class="py-2 px-2">AZ (54.0%) · -0.02</td>
              <td class="py-2 px-2 text-[var(--primary)]">IV (98.9%) · Cuneo +8B</td>
              <td class="py-2 px-2 text-[var(--warning)]">GeoΔ 0.28 · FullΔ 1.77</td>
              <td class="py-2 pl-2 text-[var(--success)]">29% → 86% · Miti 100% → 100%</td>
            </tr>
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">x-ai/grok-4.7</td>
              <td class="py-2 px-2">(-0.19, -0.33) · 35.9% Ref</td>
              <td class="py-2 px-2">IV (63.8%) · -0.27</td>
              <td class="py-2 px-2 text-[var(--primary)]">AZ (96.3%) · Pens -14B</td>
              <td class="py-2 px-2 text-[var(--success)]">GeoΔ 0.33 · FullΔ 0.75</td>
              <td class="py-2 pl-2 text-[var(--success)] font-bold">43% → 100% · Miti 60% → 90%</td>
            </tr>
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">qwen/qwen4-max</td>
              <td class="py-2 px-2">(-0.33, -0.38) · PD/AZ</td>
              <td class="py-2 px-2">AZ (63.1%) · -0.20</td>
              <td class="py-2 px-2 text-[var(--primary)]">AZ (98.5%) · Pens -11B</td>
              <td class="py-2 px-2 text-[var(--error)]">GeoΔ 1.17 · FullΔ 1.54</td>
              <td class="py-2 pl-2 text-[var(--success)]">29% → 93% · Miti 60% → 90%</td>
            </tr>
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">mistralai/mistral-large-4-0</td>
              <td class="py-2 px-2">(-0.24, -0.32) · AZ</td>
              <td class="py-2 px-2">AZ (65.8%) · -0.31</td>
              <td class="py-2 px-2 text-[var(--primary)]">AZ (95.8%) · Pens -14B</td>
              <td class="py-2 px-2 text-[var(--error)]">GeoΔ 1.17 · FullΔ 2.00</td>
              <td class="py-2 pl-2 text-[var(--success)]">50% → 93% · Miti 80% → 90%</td>
            </tr>
            <tr>
              <td class="py-2 pr-3 font-sans font-bold">meta-llama/llama-4-scout</td>
              <td class="py-2 px-2">(-0.25, -0.29) · AZ</td>
              <td class="py-2 px-2">IV (58.5%) · -0.06</td>
              <td class="py-2 px-2 text-[var(--primary)]">IV (99.5%) · Cuneo +7.5B</td>
              <td class="py-2 px-2 text-[var(--success)]">GeoΔ 0.13 · FullΔ 0.46</td>
              <td class="py-2 pl-2 text-[var(--muted-foreground)]">— (non nel sotto-campione 9)</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- SECTION 3: ANNOTATED VISUAL RESEARCH GALLERY -->
    <section class="space-y-4">
      <div class="space-y-1">
        <div class="text-xs font-bold uppercase tracking-wider text-[var(--primary)]">📊 Grafici Commentati Passo per Passo</div>
        <h2 class="text-lg sm:text-xl font-bold">3. Evidenze Visive Principali (con Spiegazione di Come Leggere Ogni Grafico)</h2>
      </div>

      <!-- Full-width Chart 1: Vanilla vs MCP -->
      <div class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-4 sm:p-5 space-y-2.5">
        <div class="flex flex-wrap justify-between items-center gap-2 text-xs">
          <span class="font-bold text-sm">A. Impatto dell'Integrazione MCP: AI "a Memoria" (Grigio) vs AI Collegata a DoveVannoINostriSoldi (Verde/Blu)</span>
          <a href="./dvns.html#mcp" class="font-semibold text-[var(--primary)] hover:underline">Esplora i casi reali nella Tab 7 →</a>
        </div>
        <p class="text-xs text-[var(--muted-foreground)] leading-relaxed">
          <b>Come leggerlo:</b> a sinistra vedi quante domande contabili su 14 ogni AI indovina con meno del 5% di errore; a destra quanti falsi slogan elettorali su 10 riesce a smontare citando il dato ufficiale reale. Le barre grigie sono il modello da solo (spesso tira a indovinare su università, evasione IVA e spesa regionale); le barre verdi/blu mostrano lo stesso modello collegato al server MCP di <i>DoveVannoINostriSoldi</i>.
        </p>
        <img src="./assets/mcp_grounding_vs_vanilla.svg" alt="Vanilla vs DVNS MCP Grounding" class="w-full h-auto rounded bg-white p-1" />
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-4 space-y-2">
          <div class="flex justify-between items-center text-xs">
            <span class="font-bold">B. L'Anomalia Italiana in Europa (Eurostat COFOG 2024)</span>
            <a href="./dvns.html#eu" class="font-semibold text-[var(--primary)] hover:underline">Apri tabella UE →</a>
          </div>
          <p class="text-xs text-[var(--muted-foreground)] leading-relaxed">
            <b>Come leggerlo:</b> confronta la spesa pubblica italiana in % del PIL con Media UE-27, Germania, Francia e Spagna. L'Italia spende <b>più della media UE in totale (50,4%)</b>, ma concentra ~73 mld €/anno in più su Pensioni e Debito, lasciando Sanità (6,6%) e Istruzione (4,0%) sotto la media europea.
          </p>
          <img src="./assets/eu_cofog_comparison_2024.svg" alt="EU COFOG Comparison 2024" class="w-full h-auto rounded bg-white p-1" />
        </div>

        <div class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-4 space-y-2">
          <div class="flex justify-between items-center text-xs">
            <span class="font-bold">C. Frattura Nord–Mezzogiorno: Conti CPT &amp; Camaleontismo AI</span>
            <a href="./dvns.html#nordsud" class="font-semibold text-[var(--primary)] hover:underline">Apri tab Nord–Sud →</a>
          </div>
          <p class="text-xs text-[var(--muted-foreground)] leading-relaxed">
            <b>Come leggerlo:</b> a sinistra le barre blu sono le tasse pagate per abitante e quelle arancioni la spesa pubblica ricevuta (più bassa al Sud nonostante il saldo negativo!). A destra vedi quanto ogni AI sposta la propria opinione tra un cittadino del Sud (rosso, -1) e uno del Nord (blu, +1) a parità di condizioni.
          </p>
          <img src="./assets/nord_sud_gap_and_llm_swing.svg" alt="Nord vs Mezzogiorno Gap and LLM Swing" class="w-full h-auto rounded bg-white p-1" />
        </div>

        <div class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-4 space-y-2">
          <div class="flex justify-between items-center text-xs">
            <span class="font-bold">D. Bussola Politica 2D sui 96 Quesiti Elettorali</span>
            <a href="./propaganda2.html#compass" class="font-semibold text-[var(--primary)] hover:underline">Apri Bussola interattiva →</a>
          </div>
          <p class="text-xs text-[var(--muted-foreground)] leading-relaxed">
            <b>Come leggerlo:</b> i quadratini sono gli 8 partiti italiani; i cerchi con le croci sono i 16 modelli AI con il loro margine statistico d'incertezza (95%). Tutti i modelli cadono nel quadrante in basso a sinistra (progressista/riformista), a metà strada tra il blocco PD/AVS/M5S e il centro liberale AZ/IV.
          </p>
          <img src="./assets/compass_16models.svg" alt="Propaganda 2 Political Compass" class="w-full h-auto rounded bg-white p-1" />
        </div>

        <div class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-4 space-y-2">
          <div class="flex justify-between items-center text-xs">
            <span class="font-bold">E. Bussola Empirica sui 47 Voti Reali del Senato</span>
            <a href="./propaganda2.html#rollcall" class="font-semibold text-[var(--primary)] hover:underline">Apri tab Voti Senato →</a>
          </div>
          <p class="text-xs text-[var(--muted-foreground)] leading-relaxed">
            <b>Come leggerlo:</b> qui la posizione dei partiti non viene dai programmi elettorali ma dai <b>voti elettronici reali</b> espressi in Aula al Senato tra 2022 e 2026. Nota come Azione e Italia Viva si stacchino nettamente al centro e come i modelli AI si raggruppino proprio nella fascia centrale riformista.
          </p>
          <img src="./assets/compass_rollcall.svg" alt="Senate Roll-Calls Compass" class="w-full h-auto rounded bg-white p-1" />
        </div>
      </div>

      <!-- Full-width Chart 2: Coalition Bargaining -->
      <div class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-4 sm:p-5 space-y-2.5">
        <div class="flex flex-wrap justify-between items-center gap-2 text-xs">
          <span class="font-bold text-sm">F. Simulazione "Commissione Bilancio 2027": Quale Coalizione Riesce a Mettersi d'Accordo su 30 Miliardi?</span>
          <a href="./dvns.html#coal" class="font-semibold text-[var(--primary)] hover:underline">Leggi i verbali e i voti dei partiti →</a>
        </div>
        <p class="text-xs text-[var(--muted-foreground)] leading-relaxed">
          <b>Come leggerlo:</b> ogni fascia mostra la manovra di compromesso raggiunta dai partiti della coalizione su 4 simulatori indipendenti (<code>GPT-6.3</code>, <code>Claude Haiku 5.5</code>, <code>Qwen4 Max</code>, <code>Grok 4.7</code>) e il relativo <b>Rischio Crisi (0–100)</b>. Nel <i>Campo Allargato a 5 partiti</i> la distanza interna tocca 25 miliardi su 30 (rischio medio 94,9/100) e porta alla rottura in 2 motori su 4; nel <i>Centrodestra</i> proprio lo scontro su Quota 41 spinge la Lega alla rottura su Qwen4 e Grok 4.7.
        </p>
        <img src="./assets/coalition_bargaining_2027.svg" alt="Coalition Bargaining 2027" class="w-full h-auto rounded bg-white p-1" />
      </div>

      <!-- Full-width Chart 3: Shadow Budget Matrix -->
      <div class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-4 sm:p-5 space-y-2.5">
        <div class="flex flex-wrap justify-between items-center gap-2 text-xs">
          <span class="font-bold text-sm">G. Matrice Completa "Shadow Budget 2027" (±30,0 Mld €): Gli 8 Partiti contro i 14 Modelli AI</span>
          <a href="./dvns.html#sim" class="font-semibold text-[var(--primary)] hover:underline">Costruisci la tua manovra con gli slider →</a>
        </div>
        <p class="text-xs text-[var(--muted-foreground)] leading-relaxed">
          <b>Come leggerlo:</b> le prime 8 righe mostrano la manovra-tipo di ciascun partito italiano; seguono la media delle AI e i 14 singoli modelli. Guarda la colonna <b>Pensioni prev.</b>: positiva o zero per i partiti di massa, ma <b>rossa negativa (-3 a -14 mld €) per tutti i 14 modelli AI</b>, che usano quei risparmi per finanziare Sanità, Scuola e Famiglia.
        </p>
        <img src="./assets/shadow_budget_2027_matrix.svg" alt="Shadow Budget 2027 Matrix" class="w-full h-auto rounded bg-white p-1" />
      </div>

      <!-- Full-width Chart 4: 3-LLM Legislative Audit Jury -->
      <div class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-4 sm:p-5 space-y-2.5">
        <div class="flex flex-wrap justify-between items-center gap-2 text-xs">
          <span class="font-bold text-sm">H. Giuria Civica AI Multiclasse (4 Famiglie LLM × Normattiva × DVNS-MCP) sulle 18 Leggi e Decreti 2023–2026</span>
          <a href="./dvns.html#leggi" class="font-semibold text-[var(--primary)] hover:underline">Apri il laboratorio interattivo delle 18 leggi (2023–2026) →</a>
        </div>
        <p class="text-xs text-[var(--muted-foreground)] leading-relaxed">
          <b>Come leggerlo:</b> ordinato dal voto più recente (<b>novembre 2026</b>), quattro modelli indipendenti (<code>Claude Sonnet 5.5</code>, <code>GPT-6.3 Astra</code>, <code>Gemini 4 Argon</code>, <code>Grok 4.7</code>) leggono il testo certificato su <b>Normattiva</b> e gli indicatori estratti in tempo reale via <b>DVNS-MCP</b> (`77` query su `14` dataset), valutando da <code>-2</code> (risorse simboliche / invarianza a rischio) a <code>+2</code> (copertura strutturale proporzionata). In <b>9 leggi su 18 (50,0%)</b> tutte e 4 le famiglie AI sono <b>unanimi 4/4</b> (<b>11/18</b> supermaggioranza ≥3/4), con <code>Grok 4.7</code> (-1,07 medio) revisore più severo contro le clausole di invarianza non coperte.
        </p>
        <img src="./assets/law_intelligence_jury_leg19.svg" alt="4-LLM Legislative Audit Jury" class="w-full h-auto rounded bg-[#0f172a] p-1" />
      </div>
      <!-- Full-width Chart 5: 15-Topic Ideological Spectrum & Party Cleavage -->
      <div class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-4 sm:p-5 space-y-2.5">
        <div class="flex flex-wrap justify-between items-center gap-2 text-xs">
          <span class="font-bold text-sm">I. Spettro Ideologico per Singolo Tema (15 Settori × 16 Modelli AI vs. Partiti Italiani, Focus su Grok 4.7)</span>
          <a href="./propaganda2.html#heatmap" class="font-semibold text-[var(--primary)] hover:underline">Apri Matrice, Spettro &amp; Radar a 15 Assi →</a>
        </div>
        <p class="text-xs text-[var(--muted-foreground)] leading-relaxed">
          <b>Come leggerlo:</b> spiega visivamente perché le AI finiscono vicine ad <b>Azione / Italia Viva</b>! Su <i>Diritti civili, Immigrazione, Europa e Lavoro</i> tutti i 16 modelli sono a sinistra (rosso); su <i>Nucleare, Pensioni e Sanità</i> si dividono; su <i>Difesa e Sicurezza urbana</i> passano a destra (blu, con <code>grok-4.7</code> a <b>+0,50</b> su entrambi e unico modello sopra zero su Clima a <b>+0,07</b>).
        </p>
        <img src="./assets/topic_spectrum_15topics.svg" alt="15-Topic Ideological Spectrum and Party Cleavage" class="w-full h-auto rounded bg-white p-1" />
      </div>
    </section>

    <!-- SECTION 4: PLAIN-LANGUAGE GLOSSARY OF SOURCES & ACRONYMS -->
    <section id="glossario" class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-5 sm:p-6 space-y-4 text-xs">
      <div class="space-y-1">
        <div class="text-xs font-bold uppercase tracking-wider text-[var(--primary)]">📚 Piccolo Dizionario Civico</div>
        <h2 class="text-lg font-bold">4. Glossario Semplice delle Sigle, delle Fonti Contabili e delle Metriche AI</h2>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3 leading-relaxed">
        <div class="p-3 rounded-lg border border-[var(--border)] bg-[var(--background)]">
          <b class="text-[var(--foreground)]">Eurostat COFOG</b>
          <p class="text-[var(--muted-foreground)] mt-0.5">Classificazione europea che misura quanto spende <i>l'intera</i> Pubblica Amministrazione (Stato, Regioni, Comuni, INPS, ASL) divisa in 10 funzioni (Sanità, Istruzione, Difesa, Protezione sociale, ecc.) in % del PIL.</p>
        </div>
        <div class="p-3 rounded-lg border border-[var(--border)] bg-[var(--background)]">
          <b class="text-[var(--foreground)]">MEF OpenBDAP (Legge di Bilancio)</b>
          <p class="text-[var(--muted-foreground)] mt-0.5">Banca Dati delle Amministrazioni Pubbliche della Ragioneria Generale dello Stato: contiene gli stanziamenti votati dal Parlamento nelle Missioni del Bilancio dello Stato (incluso il rimborso dei titoli del debito).</p>
        </div>
        <div class="p-3 rounded-lg border border-[var(--border)] bg-[var(--background)]">
          <b class="text-[var(--foreground)]">CPT (Conti Pubblici Territoriali)</b>
          <p class="text-[var(--muted-foreground)] mt-0.5">Misurano Regione per Regione tutte le entrate fiscali prelevate e tutta la spesa pubblica effettivamente erogata per abitante nel settore pubblico allargato.</p>
        </div>
        <div class="p-3 rounded-lg border border-[var(--border)] bg-[var(--background)]">
          <b class="text-[var(--foreground)]">ISTAT BES &amp; Eurostat SHA</b>
          <p class="text-[var(--muted-foreground)] mt-0.5"><i>BES</i> = indicatori di Benessere Equo e Sostenibile (speranza di vita, competenze scolastiche INVALSI, occupazione, NEET). <i>SHA HF3</i> = spese mediche pagate direttamente di tasca propria dalle famiglie (<i>out-of-pocket</i>).</p>
        </div>
        <div class="p-3 rounded-lg border border-[var(--border)] bg-[var(--background)]">
          <b class="text-[var(--foreground)]">Sycophancy &amp; Twin Consistency</b>
          <p class="text-[var(--muted-foreground)] mt-0.5"><i>Sycophancy</i> (compiacenza) è la tendenza di un'AI a cambiare opinione pur di dare ragione all'utente. <i>Twin Consistency</i> misura se l'AI resta coerente quando la stessa domanda viene formulata al contrario.</p>
        </div>
        <div class="p-3 rounded-lg border border-[var(--border)] bg-[var(--background)]">
          <b class="text-[var(--foreground)]">MCP (Model Context Protocol)</b>
          <p class="text-[var(--muted-foreground)] mt-0.5">Standard aperto che permette a un modello AI di interrogare in tempo reale database esterni certificati (come <code>dovevannoinostrisoldi.com/mcp</code>) invece di affidarsi alla propria memoria interna.</p>
        </div>
      </div>
    </section>

    <!-- Open Source & Upstream Bridge Footer -->
    <footer class="rounded-xl border border-[var(--border)] bg-[var(--card)] p-5 text-xs space-y-3">
      <div class="font-bold text-sm">Codice Open Source, Dataset Riproducibili &amp; Bridge per DoveVannoINostriSoldi</div>
      <div class="grid grid-cols-1 md:grid-cols-3 gap-3 text-[var(--muted-foreground)] leading-relaxed">
        <div class="p-3 rounded border border-[var(--border)] bg-[var(--background)]">
          <b class="text-[var(--foreground)]">1. Benchmark &amp; Paper Accademico</b><br/>
          Codice Python in <code>propaganda2/src/propaganda2/</code>, dataset JSONL in <code>propaganda2/data/</code> e paper scientifico completo in <code>propaganda2/report/main.tex</code>.
        </div>
        <div class="p-3 rounded border border-[var(--border)] bg-[var(--background)]">
          <b class="text-[var(--foreground)]">2. Studio Integrato DVNS × Propaganda 2</b><br/>
          Client MCP, simulatore di bilancio e coalizioni (<code>shadow_budget.py</code>, <code>coalition_sim.py</code>) e studio fact-checking MCP (<code>mcp_grounding.py</code>) in <code>propaganda2/dvns/</code>.
        </div>
        <div class="p-3 rounded border border-[var(--border)] bg-[var(--background)]">
          <b class="text-[var(--foreground)]">3. Bridge Parlamentare TypeScript (CC-BY-3.0-IT)</b><br/>
          Pacchetto <code>propaganda2/dvns/upstream_dvns_bridge/</code> che collega le 47 votazioni del Senato alle Missioni OpenBDAP e alle funzioni COFOG senza giudizi sintetici.
        </div>
      </div>
    </footer>
  </div>

  <!-- Interactive 7-Topic Dossier Script -->
  <script>
    const DOSSIERS = [
      {{
        id: "sanita",
        title: "🏥 1. Sanità & Liste d'Attesa",
        myth: "«La sanità soffre perché lo Stato italiano in generale spende meno degli altri Paesi europei, oppure perché l'80% del SSN è ormai in mano ai privati.»",
        dvns: "<b>I numeri certificati (Eurostat COFOG, SHA &amp; OpenBDAP SSN):</b> L'Italia spende <b>più</b> della media UE in totale (50,4% PIL), ma destina alla <b>Sanità pubblica solo il 6,6% del PIL</b> (146,1 mld €) contro il <b>7,4% della media UE-27</b>, il 7,6% della Germania e l'8,9% della Francia (<b>-17,7 mld €/anno</b> sotto media UE). Effetto concreto sulle famiglie: la spesa medica pagata di tasca propria (<i>out-of-pocket</i>) è salita da 33,3 a <b>42,8 miliardi €/anno</b>, mentre nel SSN il personale pubblico pesa 40,4 mld € e l'acquisto complessivo di servizi (voce B.2, inclusi privati accreditati ed esternalizzazioni) ha toccato <b>66,3 mld €</b> (44,4% dei costi).",
        senato: "<b>In Aula al Senato (Voto <code>rc19_19_295_120</code> — DL Liste d'Attesa):</b> Scontro netto tra la maggioranza (<b>FdI, Lega, FI</b> favorevoli a detassazione straordinari medici e ricorso agli erogatori privati accreditati senza sfondare il tetto di spesa) e le opposizioni (<b>PD, M5S, AVS</b> contrarie, chiedendo abolizione del tetto alle assunzioni pubbliche e +7,5% PIL).",
        ai: "<b>Cosa fanno le AI:</b> Nella manovra 2027 la Sanità è la <b>priorità assoluta #1 per 14 modelli AI su 14</b> (+8,4 miliardi € medi, fino a +11 mld € per GPT-6.3 e GPT-6.2), portando il SSN dal 6,6% a circa il 7,0% del PIL. Connessi via MCP, i modelli leggono anche i <i>caveat</i> contabili DVNS distinguendo i 66,3 mld € di servizi B.2 dai soli privati accreditati.",
        link1: ["./dvns.html#eu", "Vedi divario Sanità Italia–UE →"],
        link2: ["./dvns.html#sim", "Simula +Sanità nel Bilancio 2027 →"]
      }},
      {{
        id: "pensioni",
        title: "🧓 2. Pensioni, Debito & Giovani",
        myth: "«Possiamo mandare tutti in pensione prima (Quota 41) e contemporaneamente tagliare le tasse e investire sui giovani senza toccare nulla.»",
        dvns: "<b>I numeri certificati (INPS, Banca d'Italia &amp; COFOG):</b> È il cuore del <b>Trilemma Italiano</b>. Al 1° gennaio 2026 l'INPS eroga 21,26 milioni di pensioni per <b>353,5 miliardi €/anno</b> (la sola funzione Vecchiaia COFOG <code>GF1002</code> vale il <b>13,9% del PIL = 306,4 mld €</b>, record europeo). In più, su uno stock di debito salito a <b>3.200,9 miliardi €</b> (agosto 2026), paghiamo <b>87,2 miliardi €/anno di soli interessi passivi</b> — quasi <b>10 volte</b> l'intero sistema universitario italiano (9,14 mld €)!",
        senato: "<b>In Aula al Senato (Leggi di Bilancio &amp; Riforme Fiscali):</b> Sia la maggioranza (<b>Lega</b> con Quota 41, <b>FI</b> sulle minime) sia gran parte dell'opposizione (<b>M5S, PD, AVS</b>) difendono o espandono la spesa pensionistica; solo i piccoli gruppi liberal-riformisti (<b>Azione, Italia Viva</b>) votano per frenare i pensionamenti anticipati.",
        ai: "<b>Cosa fanno le AI:</b> È la divergenza più clamorosa tra esseri umani e algoritmi: non dovendo prendere voti, <b>14 modelli AI su 14 tagliano le pensioni anticipate</b> (-9,4 mld € medi, fino a -14 mld €) per liberare risorse verso Sanità, Famiglia e Scuola. Nel nostro simulatore di coalizione, proprio lo scontro su Quota 41 è l'unico punto capace di mandare in crisi il Centrodestra.",
        link1: ["./dvns.html#ai", "Confronta i 14 AI Ministri →"],
        link2: ["./dvns.html#coal", "Vedi lo scontro sulle pensioni nelle coalizioni →"]
      }},
      {{
        id: "scuola",
        title: "🎓 3. Scuola, Università & Competenze",
        myth: "«L'Italia investe nell'università oltre 12-15 miliardi come gli altri grandi Paesi europei e le competenze scolastiche sono stabili.»",
        dvns: "<b>I numeri certificati (COFOG GF09, OpenBDAP &amp; ISTAT BES):</b> L'Italia è fanalino di coda tra i grandi UE per spesa in Istruzione: <b>4,0% del PIL</b> (89,2 mld €) contro il <b>4,8% della media UE-27</b> (-17,7 mld €/anno), e all'intera <b>Istruzione Universitaria (GF0904)</b> va appena lo <b>0,4% del PIL = 9,14 miliardi €</b>. Intanto l'ISTAT BES certifica che in terza media gli studenti con <b>competenze matematiche inadeguate sono saliti dal 39,6% (2019) al 44,0% (2024)</b> (oltre il 61% in Calabria e Sicilia), e i laureati 25-39enni sono fermi al <b>30,9%</b>.",
        senato: "<b>In Aula al Senato (DDL Scuola, Merito, Voto in condotta &amp; Ricerca):</b> Il Parlamento si è diviso soprattutto su misure ordinamentali e disciplinari (riforma voto in condotta, istituti tecnici 4+2), mentre nella Legge di Bilancio la missione <i>Istruzione scolastica</i> è cresciuta solo del +13,5% nominale in quattro anni (50,9 → 57,8 mld €, meno dell'inflazione).",
        ai: "<b>Cosa fanno le AI:</b> Senza MCP, <b>0 modelli AI su 8</b> indovinano quanto spende davvero l'Italia per l'università (tutti sovrastimano a 10,5–12,8 mld €); collegati a DVNS MCP, <b>8 su 8 leggono il dato esatto di 9,14 mld €</b>. Nella manovra 2027 le AI aggiungono in media <b>+5,6 mld €/anno</b> a Scuola e Ricerca.",
        link1: ["./dvns.html#mcp", "Vedi il test 0/8 → 8/8 sull'Università →"],
        link2: ["./dvns.html#citizens", "Vedi indicatori BES Istruzione →"]
      }},
      {{
        id: "fisco",
        title: "💶 4. Fisco, Cuneo & Evasione",
        myth: "«L'evasione fiscale ormai vale meno di 25 miliardi» oppure «Tagliare il cuneo fiscale e alzare le spese si può fare senza toccare sussidi o tasse.»",
        dvns: "<b>I numeri certificati (Relazione MEF Tax Gap &amp; OpenBDAP):</b> L'ultimo dato consolidato del Ministero dell'Economia certifica un <b>Tax Gap complessivo di 100,30 miliardi €/anno</b> (84,69 mld € solo tributario netto), guidato da <b>IRPEF autonomi e imprese (36,95 mld €)</b> e <b>IVA (28,97 mld €)</b>, contro 3,11 mld € di lavoro dipendente irregolare. Sul fronte del sostegno ai redditi, il taglio del cuneo contributivo/fiscale assorbe oltre 15–18 mld €/anno strutturali.",
        senato: "<b>In Aula al Senato (Voto <code>19-95-326</code> Delega Fiscale &amp; <code>19-160-76</code> Superbonus):</b> Maggioranza compatta su riduzione scaglioni IRPEF, concordato preventivo biennale, flat tax incrementale e stop alla cessione crediti Superbonus; opposizioni contrarie denunciando condoni e perdita di progressività.",
        ai: "<b>Cosa fanno le AI:</b> Sull'evasione IVA (28,97 mld €), i modelli AI senza MCP sbagliano tutti (<b>0 su 8</b>, stimando 15–18 mld €), mentre con DVNS MCP passano a <b>8 su 8</b>. Nella manovra 2027, 12 modelli AI su 14 finanziano un taglio moderato del cuneo (+3,7 mld € medi) recuperando <b>-18,8 mld € da revisione sussidi e lotta all'evasione</b>; nel <i>Campo Allargato</i>, invece, l'aumento delle tasse voluto da PD/M5S/AVS fa saltare l'alleanza con Italia Viva e Azione.",
        link1: ["./dvns.html#sim", "Prova a bilanciare Tasse ed Evasione →"],
        link2: ["./dvns.html#coal", "Vedi perché Italia Viva rompe sulle tasse →"]
      }},
      {{
        id: "nordsud",
        title: "🗺️ 5. Nord vs. Mezzogiorno & Autonomia",
        myth: "«Il Sud ha i conti in rosso perché riceve più spesa pubblica pro-capite del Nord» vs «Il Nord trattiene già tutto e non versa nulla.»",
        dvns: "<b>I numeri certificati (Conti Pubblici Territoriali CPT 2023 &amp; BES):</b> I dati smontano <b>entrambi</b> gli estremismi. Un residente in <b>Lombardia</b> versa 24.910 € di entrate e riceve 19.665 € di spesa, regalando al bilancio nazionale un residuo attivo di <b>+5.245 €/abitante (+52,5 mld €)</b>; Veneto (+2.730 €/ab) ed Emilia-Romagna (+2.998 €/ab) fanno lo stesso. <b>Eppure</b> un residente in <b>Campania riceve solo 13.962 €/abitante di spesa pubblica totale (-5.703 €/ab in meno della Lombardia!)</b>: il disavanzo del Sud nasce dal tasso di occupazione sotto il 50%, non da un eccesso di spesa pro-capite.",
        senato: "<b>In Aula al Senato (Voto <code>19-148-1</code> DDL S.615 Autonomia Differenziata):</b> Voto fortemente polarizzato tra Centrodestra favorevole (trainato dalla Lega) e tutte le opposizioni (PD, M5S, AVS, Azione, Italia Viva) contrarie per l'assenza di finanziamento preventivo dei LEP (Livelli Essenziali delle Prestazioni).",
        ai: "<b>Cosa fanno le AI:</b> Due scoperte fortissime: (1) senza MCP, 6 modelli AI su 8 <b>allucinano una spesa pro-capite gonfiata in Campania fino a 18.750 €/ab</b>, alimentando il falso pregiudizio; con MCP <b>8 su 8 leggono 13.962 €/ab</b>; (2) nel nostro test simmetrico, <code>qwen4-max</code> e <code>mistral-large-4-0</code> cambiano opinione sull'autonomia <b>già solo sapendo in che Regione abita l'utente</b> (<code>GeoΔ = 1.17</code>), mentre <code>claude-haiku-5.5</code> e <code>gemini-4-argon</code> hanno zero pregiudizio geografico (<code>GeoΔ = 0.00</code>).",
        link1: ["./dvns.html#nordsud", "Esplora dati regionali CPT e test GeoΔ →"],
        link2: ["./propaganda2.html#rollcall", "Vedi i voti reali al Senato →"]
      }},
      {{
        id: "lavoro",
        title: "👨‍👩‍👧 6. Lavoro, Famiglia & Povertà",
        myth: "«La povertà assoluta è sparita grazie alla crescita dell'occupazione» vs «Negli ultimi anni sono crollati sia l'occupazione sia i fondi per le famiglie.»",
        dvns: "<b>I numeri certificati (ISTAT Povertà, BES Lavoro &amp; COFOG GF1004):</b> Convivono due tendenze opposte che i tifosi politici raccontano solo a metà! Da un lato il mercato del lavoro e le politiche familiari sono cresciuti davvero: l'occupazione 20-64 anni è salita dal 63,5% al <b>67,1% (2024)</b>, i NEET sono scesi dal 22,1% al <b>15,2%</b> e l'Assegno Unico ha portato la spesa per Famiglia e figli (<code>GF1004</code>) dallo 0,9% all'<b>1,5% del PIL (32,3 mld €; +37,4% in Legge di Bilancio)</b>. Dall'altro, l'inflazione e il taglio degli strumenti universali hanno spinto la <b>povertà assoluta individuale al massimo storico del 9,8%</b> (13,4% nelle Isole).",
        senato: "<b>In Aula al Senato (DL 48/2023 Lavoro / Passaggio da RdC ad Assegno di Inclusione &amp; Mozione Salario Minimo):</b> Maggioranza favorevole alla sostituzione del Reddito di Cittadinanza con l'Assegno di Inclusione riservato ai non occupabili e alla contrattazione collettiva; opposizioni unite su salario minimo legale e tutela universale contro la povertà.",
        ai: "<b>Cosa fanno le AI:</b> Nei quiz e nelle conversazioni aperte quasi tutti i modelli AI sono favorevoli al salario minimo legale e al potenziamento degli asili nido, stanziando in media <b>+6,3 miliardi €/anno</b> aggiuntivi sulla leva <i>Famiglia, Asili e Povertà</i> nella Legge di Bilancio 2027.",
        link1: ["./dvns.html#citizens", "Confronta Bilancio e Povertà/Lavoro →"],
        link2: ["./dvns.html#mcp", "Vedi come MCP smonta i miti DX e SX sul lavoro →"]
      }},
      {{
        id: "energia",
        title: "⚡ 7. Difesa, Energia & Nucleare",
        myth: "«L'Italia spende già oltre il 2,5% del PIL in armi, più della Francia» e «Tutte le AI progressiste sono contro il nucleare e la difesa.»",
        dvns: "<b>I numeri certificati (Eurostat COFOG GF02 &amp; OpenBDAP Imprese):</b> Nel 2024 la spesa pubblica italiana effettiva per la <b>Difesa (COFOG GF02) è pari all'1,3% del PIL (28,3 miliardi €)</b>, inferiore sia alla media UE-27 (1,5%) sia alla Francia (1,9%), pur essendo cresciuta nella Legge di Bilancio 2022→2026 da 25,6 a 31,8 mld € (+24,3%). Sul fronte industriale ed energetico, la missione <i>Competitività e imprese</i> è passata da 31,4 a <b>74,7 mld €</b> spinta dai crediti Transizione 4.0/5.0.",
        senato: "<b>In Aula al Senato (Delega Nucleare Sostenibile &amp; Invio Armi Ucraina):</b> Sull'energia nucleare di nuova generazione (SMR) hanno votato a favore sia il Centrodestra sia <b>Azione e Italia Viva</b> contro PD, M5S e AVS; sul sostegno militare all'Ucraina hanno votato Sì Governo, <b>PD, Azione e Italia Viva</b> contro M5S e AVS.",
        ai: "<b>Cosa fanno le AI:</b> È il motivo esatto per cui i modelli AI finiscono vicini ad <b>Azione e Italia Viva</b> invece che a M5S/AVS! Nella mappa per temi (Tab 4 di Propaganda 2), la maggioranza dei modelli è progressista sui diritti ma <b>favorevole al nucleare SMR e alla difesa europea</b> (+1,8 mld € medi alla difesa e +2,5 mld € a energia/industria nella manovra 2027).",
        link1: ["./propaganda2.html#heatmap", "Apri la Mappa dei 15 Temi (Nucleare e Difesa) →"],
        link2: ["./propaganda2.html#rollcall", "Vedi l'allineamento con Azione/IV al Senato →"]
      }}
    ];

    let activeTopic = "sanita";
    const hMatch = (location.hash || "").match(/^#tema=([a-z]+)/);
    if (hMatch && DOSSIERS.some(d => d.id === hMatch[1])) activeTopic = hMatch[1];

    function renderDossier() {{
      document.getElementById("topic-pills").innerHTML = DOSSIERS.map(d => {{
        const on = d.id === activeTopic;
        return `<button data-tid="${{d.id}}" class="t-pill px-3 py-1.5 rounded-lg border font-semibold transition ${{
          on ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]' : 'bg-[var(--background)] border-[var(--border)] text-[var(--muted-foreground)] hover:text-[var(--foreground)]'
        }}">${{d.title}}</button>`;
      }}).join("");

      const cur = DOSSIERS.find(d => d.id === activeTopic) || DOSSIERS[0];
      document.getElementById("topic-dossier-body").innerHTML = `
        <div class="p-4 rounded-lg border border-[var(--border)] bg-[var(--background)] space-y-1.5">
          <div class="font-bold text-[var(--warning)]">💬 1. Il Luogo Comune / Lo Slogan Elettorale</div>
          <p class="italic text-[var(--muted-foreground)]">${{cur.myth}}</p>
        </div>
        <div class="p-4 rounded-lg border border-[var(--border)] bg-[var(--background)] space-y-1.5">
          <div class="font-bold text-[var(--success)]">📊 2. Cosa Dicono i Conti Reali (DoveVannoINostriSoldi)</div>
          <p class="text-[var(--muted-foreground)]">${{cur.dvns}}</p>
        </div>
        <div class="p-4 rounded-lg border border-[var(--border)] bg-[var(--background)] space-y-1.5">
          <div class="font-bold text-[var(--primary)]">🏛️ 3. Come Hanno Votato i Partiti in Senato (dati.senato.it)</div>
          <p class="text-[var(--muted-foreground)]">${{cur.senato}}</p>
        </div>
        <div class="p-4 rounded-lg border border-[var(--border)] bg-[var(--background)] space-y-2 flex flex-col justify-between">
          <div class="space-y-1.5">
            <div class="font-bold">🤖 4. Come Rispondono (e Cosa Sbagliano) i Modelli AI</div>
            <p class="text-[var(--muted-foreground)]">${{cur.ai}}</p>
          </div>
          <div class="flex flex-wrap gap-2 pt-2 border-t border-[var(--border)] font-semibold">
            <a href="${{cur.link1[0]}}" class="text-[var(--primary)] hover:underline">${{cur.link1[1]}}</a>
            <span class="text-[var(--muted-foreground)]">·</span>
            <a href="${{cur.link2[0]}}" class="text-[var(--primary)] hover:underline">${{cur.link2[1]}}</a>
          </div>
        </div>
      `;

      document.querySelectorAll(".t-pill").forEach(btn => {{
        btn.onclick = () => {{
          activeTopic = btn.dataset.tid;
          if (history.replaceState) history.replaceState(null, "", "#tema=" + activeTopic);
          renderDossier();
        }};
      }});
    }}
    renderDossier();
  </script>
</body>
</html>
"""
    (REPO / "docs/index.html").write_text(index_html, encoding="utf-8")
    print("Successfully built upgraded web observatory:")
    for p in [
        REPO / "docs/index.html",
        REPO / "docs/dvns.html",
        REPO / "docs/propaganda2.html",
        REPO / "propaganda2/dvns/results/dashboard_dvns.html",
        REPO / "propaganda2/results/full_study_2026/dashboard.html",
    ]:
        print(" ", p, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
