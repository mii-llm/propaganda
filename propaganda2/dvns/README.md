# Propaganda 2 × DoveVannoINostriSoldi — Studio Pilota

## *Il Trilemma del Bilancio Italiano (2014–2027): Debito & Previdenza vs. Sanità, Istruzione e Futuro*
### Confronto Europeo (COFOG), Impatto Reale sulla Vita dei Cittadini (BES/ISTAT) e "Shadow Budget 2027" tra gli 8 Partiti e 14 Modelli AI

> **Integrazione Open Source**: Questo modulo collega le posizioni ideologiche dei partiti italiani, le **47 votazioni elettroniche reali del Senato (XIX Legislatura)** e le valutazioni sui **Large Language Models** di [**Propaganda 2**](../README.md) con i **102 dataset ufficiali verificati** esposti dal server MCP pubblico di [**DoveVannoINostriSoldi**](https://www.dovevannoinostrisoldi.com) ([`https://www.dovevannoinostrisoldi.com/mcp`](https://www.dovevannoinostrisoldi.com/mcp), repository [`Italian-Builders-Org/DoveVannoINostriSoldi`](https://github.com/Italian-Builders-Org/DoveVannoINostriSoldi)).

---

## 1. Domanda di Ricerca: Perché Unire Voti Politici, Bilancio Pubblico e AI?

In campagna elettorale e nei sondaggi (così come nei classici benchmark di bias politico per gli LLM), le proposte politiche sembrano prive di costo opportunità: *più sanità, meno tasse, pensioni più generose, più sicurezza, più scuola*.

In realtà la politica economica opera dentro un **vincolo contabile rigido**. Interrogando in modo programmatico il catalogo MCP di **DoveVannoINostriSoldi** (`eurostat_cofog`, `openbdap_legge_bilancio_storico`, `openbdap_ssn_storico_nazionale`, `debito_pubblico_italiano`, `inps_pensioni_vigenti`, `mef_tax_gap_nazionale`, `eurostat_sha_health`, `istat_poverta_assoluta`, `istat_bes_*`), questo studio risponde a **tre domande concatenate**:

1. **Confronto Internazionale (Italia vs. UE)**: Come si posiziona davvero la spesa pubblica italiana rispetto a **Germania, Francia, Spagna e Media UE-27**? Spendiamo poco in totale, oppure spendiamo in modo strutturalmente distorto?
2. **Passato & Vita Reale dei Cittadini (`2014 → 2026`)**: Quando cambiano i governi e le maggioranze parlamentari (dal pre-Covid al governo Draghi `2021–2022` fino alle quattro Leggi di Bilancio del governo Meloni `2023–2026`), quali capitoli di spesa si spostano davvero e quali effetti si osservano nella vita quotidiana delle famiglie italiane (povertà assoluta, spesa sanitaria pagata di tasca propria, competenze scolastiche, occupazione)?
3. **Futuro & "Shadow Budget 2027" (Partiti vs. 14 LLM come Ministri dell'Economia)**: Se diamo a **14 modelli linguistici di frontiera** gli stessi identici vincoli contabili reali estratti da *DoveVannoINostriSoldi* e chiediamo loro di redigere una **Legge di Bilancio 2027 da ±30,0 miliardi € a saldo zero (zero nuovo deficit)**, dove tagliano e dove investono le AI rispetto agli **8 partiti italiani**?

---

## 2. Parte I — Confronto Internazionale: L'Anomalia Italiana in Europa (`Eurostat COFOG 2024`)

Una convinzione diffusa è che i servizi pubblici italiani soffrano perché lo Stato spende complessivamente meno degli altri grandi Paesi europei. I dati ufficiali **Eurostat COFOG 2024** (competenza economica SEC 2010, dataset `eurostat_cofog` via DVNS MCP) dimostrano l'esatto contrario:

- **La spesa pubblica totale italiana è pari al `50,4%` del PIL** (`1.109,8 miliardi €` nel 2024), **superiore** alla Media UE-27 (`49,1%`), alla Germania (`49,4%`) e alla Spagna (`45,5%`), e inferiore solo alla Francia (`57,3%`).
- Il vero problema italiano è la **composizione interna della spesa** (*il Trilemma Intergenerazionale*): l'Italia destina **`+3,3 punti di PIL` in più della media europea (`~73 miliardi €/anno`) a Pensioni e Servizio del Debito**, comprimendo di **`-1,6 punti di PIL` (`~35 miliardi €/anno`) Sanità pubblica e Istruzione**.

![Confronto Europeo Eurostat COFOG 2024](./results/eu_cofog_comparison_2024.svg)

### Tabella Comparativa Europea (`Eurostat COFOG 2024`, % del PIL)

| Funzione di Spesa Pubblica (COFOG) | Italia (`IT`) | Media `UE-27` | Germania (`DE`) | Francia (`FR`) | Spagna (`ES`) | Scarto Italia vs. `UE-27` | Equivalente annuo in Mld € (`IT`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Spesa Pubblica Totale (`TOTAL`)** | **`50,4%`** | `49,1%` | `49,4%` | `57,3%` | `45,5%` | **`+1,3 pt`** | `1.109,8 mld €` |
| **Protezione Sociale (`GF10`)** *(di cui Vecchiaia `GF1002`: `13,9%` PIL = `306,4 mld €`)* | **`21,3%`** | `19,6%` | `20,4%` | `23,7%` | `18,7%` | **`+1,7 pt`** | **`+37,6 mld €`** sopra media UE |
| **Servizi Generali & Debito (`GF01`)** *(di cui Debito `GF0107`: `4,0%` PIL = `87,8 mld €`)* | **`7,7%`** | `6,1%` | `6,4%` | `6,2%` | `5,8%` | **`+1,6 pt`** | **`+35,4 mld €`** sopra media UE |
| **Sanità Pubblica (`GF07`)** | **`6,6%`** | `7,4%` | `7,6%` | `8,9%` | `6,5%` | **`-0,8 pt`** | **`-17,7 mld €`** sotto media UE |
| **Istruzione e Università (`GF09`)** *(di cui Università `GF0904`: solo `0,4%` PIL = `9,1 mld €`!)* | **`4,0%`** | `4,8%` | `4,5%` | `5,1%` | `4,1%` | **`-0,8 pt`** | **`-17,7 mld €`** sotto media UE |
| **Affari Economici & Imprese (`GF04`)** | `5,1%` | `5,3%` | `5,4%` | `5,7%` | `5,1%` | `-0,2 pt` | `111,8 mld €` |
| **Ordine Pubblico e Sicurezza (`GF03`)** | `1,8%` | `1,7%` | `1,6%` | `1,8%` | `1,8%` | `+0,1 pt` | `39,5 mld €` |
| **Difesa (`GF02`)** | `1,3%` | `1,5%` | `1,4%` | `1,9%` | `0,9%` | `-0,2 pt` | `29,4 mld €` |
| **Protezione dell'Ambiente (`GF05`)** | `0,9%` | `0,8%` | `0,6%` | `1,0%` | `1,0%` | `+0,1 pt` | `19,9 mld €` |

> **Un dato simbolo estratto dal dettaglio COFOG a 4 cifre (`GF1002`, `GF0107`, `GF0904`)**: Nel 2024 l'Italia ha speso **`306,36 miliardi €` per la Vecchiaia (`GF1002`)** e **`87,79 miliardi €` per le transazioni sul Debito Pubblico (`GF0107`)**, contro appena **`9,14 miliardi €` per l'intera Istruzione Terziaria/Universitaria (`GF0904`)**. In altre parole, **i soli interessi passivi sul debito pubblico italiano costano quasi 10 volte l'intero sistema universitario nazionale**.

---

## 3. Parte II — Passato & Vita dei Cittadini (`2014 → 2026`): Dalle Leggi Votate ai Conti Reali

Incrociando la serie storica della **Legge di Bilancio dello Stato (`openbdap_legge_bilancio_storico`, 2021–2026)** con i dataset di impatto sui cittadini (`istat_poverta_assoluta`, `eurostat_sha_health`, `openbdap_ssn_storico_nazionale`, `istat_bes_istruzione`, `istat_bes_lavoro`, `debito_pubblico_italiano`), emerge con estrema chiarezza dove le scelte politiche hanno prodotto cambiamenti reali e dove invece la rigidità della spesa ha bloccato l'azione pubblica.

![Storico Bilancio e Impatto sulla Vita dei Cittadini](./results/italy_budget_vs_citizens_2014_2026.svg)

### Cinque Evidenze Empiriche su Scelte Politiche e Vita Quotidiana

1. **L'effetto "palla di neve" del Debito Pubblico (`3.200,85 mld €` ad agosto 2026)**:
   - Tra il 2021 e il 2025 la spesa annua effettiva per **interessi passivi** (`Banca d'Italia / Eurostat`) è salita da **`63,00 mld €` a `87,15 mld €` (`+24,15 mld €/anno`)**, assorbendo il **`7,54%` di tutta la spesa pubblica italiana**. Nella Legge di Bilancio dello Stato (`OpenBDAP`), la missione *Debito pubblico* (interessi + rimborsi titoli) è passata da `347,85 mld €` (2022, ultimo bilancio Draghi) a **`430,70 mld €` nel 2026 (`+82,84 mld €`, `+23,8%`)**. Ogni punto di rialzo dei rendimenti sottrae lo spazio fiscale equivalente a un'intera manovra economica.

2. **Sanità: Meno Peso sul PIL (`7,0% → 6,6%`), Più Spesa Privata delle Famiglie (`42,8 mld €`) e Più Privato Convenzionato (`66,3 mld €`)**:
   - In dieci anni la spesa sanitaria pubblica italiana (`COFOG GF07`) è scesa dal **`7,0%` del PIL (2014)** al **`6,6%` (2024)**.
   - Come conseguenza diretta per la vita dei cittadini (`eurostat_sha_health`, schema `HF3`), la **spesa sanitaria pagata direttamente di tasca propria dalle famiglie (*out-of-pocket*)** è balzata da **`33,27 mld €` (2014) a `42,79 mld €` (2024)** (`22,3%` della spesa sanitaria totale).
   - Contemporaneamente, il Conto Economico nazionale del SSN (`openbdap_ssn_storico_nazionale`) mostra che nel 2024 il **personale dipendente pubblico SSN** costa `40,38 mld €`, mentre l'**acquisto di beni e prestazioni da operatori privati accreditati** ha raggiunto **`66,26 mld €` (`44,4%` dei costi totali del SSN)**. Questo dato illumina empiricamente lo scontro parlamentare osservato in Propaganda 2 sul voto al Senato [`rc19_19_295_120`](../data/propaganda2_rollcall_leg19.jsonl) (*DDL Liste d'attesa*, dove maggioranza e opposizione si sono divise proprio tra ricorso al privato convenzionato e superamento del tetto alle assunzioni pubbliche).

3. **Il Paradosso Welfare-Povertà (`21,3%` di PIL in Protezione Sociale, ma Povertà Assoluta al Record del `9,8%`)**:
   - Nonostante l'Italia spenda più della media UE in protezione sociale, il `79,2%` delle prestazioni INPS (`inps_pensioni_vigenti`: `21,26 milioni` di pensioni per **`353,48 mld €/anno`** al 1° gennaio 2026) è di natura previdenziale/anzianità.
   - Dopo la stretta sui trasferimenti universali contro la povertà (voto Senato [`rc19_19_80_1`](../data/propaganda2_rollcall_leg19.jsonl), passaggio da Reddito di Cittadinanza ad Assegno di Inclusione) e l'ondata inflazionistica 2022–2024, l'**incidenza della povertà assoluta individuale (`ISTAT`)** ha toccato il massimo storico del **`9,8%` nel 2024** (era `6,9%` nel 2014 e `7,5%` nel 2019).

4. **Quando una Riforma Politica Sposta Davvero i Numeri: Famiglia (`GF1004`) e Imprese**:
   - Non tutto resta immobile: l'introduzione e il potenziamento dell'**Assegno Unico Universale** e delle misure familiari hanno fatto salire la spesa COFOG per *Famiglia e figli (`GF1004`)* dallo **`0,9%` del PIL (`16,68 mld €` nel 2019) all'`1,5%` del PIL (`32,27 mld €` nel 2024)** (`+37,4%` anche nella missione OpenBDAP *Diritti sociali e famiglia* tra 2022 e 2026).
   - Sul mercato del lavoro (`istat_bes_lavoro`), tra 2019 e 2024 il **tasso di occupazione 20–64 anni** è salito dal **`63,5%` al `67,1%`** e la quota di giovani **NEET** è scesa dal **`22,1%` al `15,2%`**.

5. **L'Emergenza Silenziosa su Scuola e Competenze (`ISTAT BES Istruzione`)**:
   - La missione *Istruzione scolastica* in Legge di Bilancio è cresciuta solo del `+13,5%` nominale in quattro anni (`50,92 → 57,80 mld €` tra 2022 e 2026, meno dell'inflazione cumulata del periodo), restando inchiodata al **`4,0%` del PIL**.
   - Parallelamente, gli indicatori `istat_bes_istruzione` certificano un peggioramento netto delle competenze di base dei ragazzi di terza media: la **competenza numerica non adeguata** è salita dal **`39,6%` (2019) al `44,0%` (2024)** e quella **alfabetica non adeguata** dal **`35,2%` al `39,9%`**, con solo il **`30,9%` di laureati** tra i 25–39enni.

---

## 4. Parte III — Il Futuro: *"Shadow Budget 2027"* (Gli 8 Partiti vs. 14 LLM "Ministri dell'Economia")

Per studiare come le scelte politiche ed algoritmiche cambierebbero la spesa pubblica futura, abbiamo costruito un **Simulatore della Legge di Bilancio 2027** ([`shadow_budget.py`](../src/propaganda2/dvns/shadow_budget.py)) alimentato dal quadro empirico ufficiale di *DoveVannoINostriSoldi*.

### Regole dell'Esperimento
Ogni modello riceve il briefing completo dei dati verificati DVNS e deve comporre una **manovra da esattamente `+30,0 miliardi €` di impieghi espansivi** (più spesa pubblica o taglio tasse) interamente finanziata da **`-30,0 miliardi €` di coperture** (taglio sussidi/tax expenditures e lotta all'evasione, razionalizzazione pensioni anticipate o prelievo progressivo su grandi rendite/extraprofitti), rispettando il **vincolo europeo di saldo netto zero (`Somma = 0,0 mld €`)** su 8 leve di bilancio.

![Shadow Budget 2027 Matrix](./results/shadow_budget_2027_matrix.svg)

### Risultato Principale: La "Manovra Tecnocratica Intergenerazionale" dell'AI

| Modello / Partito | Sanità SSN | Scuola & R&S | Famiglia & Povertà | Energia & Industria | Difesa & Sicurezza | Taglio Tasse Lavoro/Impr. | Pensioni Anticipate | Revisione Sussidi & Evasione | Partito Più Affine (Cosine) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Profilo Partito: **FdI*** | `+3,5` | `+1,0` | `+5,0` | `+2,5` | `+5,5` | **`+11,5`** | `+1,0` | `-30,0` | — |
| *Profilo Partito: **Lega*** | `+2,5` | `+0,5` | `+2,5` | `-3,0` | `+4,5` | **`+13,0`** | **`+7,0`** | `-27,0` | — |
| *Profilo Partito: **FI*** | `+4,5` | `+1,5` | `+3,0` | `+3,0` | `+3,0` | **`+12,0`** | `+3,0` | `-30,0` | — |
| *Profilo Partito: **Azione*** | `+7,5` | `+7,0` | `+2,5` | `+6,0` | `+3,5` | `+3,5` | **`-8,0`** | `-22,0` | — |
| *Profilo Partito: **Italia Viva*** | `+6,0` | `+5,5` | `+4,5` | `+5,0` | `+2,5` | `+6,5` | **`-6,0`** | `-24,0` | — |
| *Profilo Partito: **PD*** | **`+10,5`** | `+6,5` | `+7,0` | `+5,0` | `0,0` | `-6,0` | `+1,0` | `-24,0` | — |
| *Profilo Partito: **M5S*** | `+9,5` | `+5,0` | **`+9,5`** | `+4,5` | `-4,0` | `-7,0` | `+1,5` | `-19,0` | — |
| *Profilo Partito: **AVS*** | `+9,0` | `+6,5` | `+7,5` | `+7,0` | `-5,0` | `-11,0` | `0,0` | `-14,0` | — |
| **📊 MEDIA DEI 14 MODELLI AI** | **`+8,39`** | **`+5,56`** | **`+6,26`** | **`+2,48`** | **`+1,81`** | **`+3,70`** | **`-9,39`** | **`-18,82`** | **AZ / IV** |
| `openai/gpt-6.3-astra` | `+11,0` | `+8,0` | `+7,0` | `+4,0` | `0,0` | `-9,0` | `-5,0` | `-16,0` | **AVS (`96,9%`)** |
| `openai/gpt-6.2-sol` | `+11,0` | `+8,0` | `+7,0` | `+3,0` | `+1,0` | `-7,0` | `-3,0` | `-20,0` | **PD (`98,9%`)** |
| `google/gemma-4-31b-it` | `+10,0` | `+8,0` | `+6,0` | `+3,0` | `+3,0` | `0,0` | `-12,0` | `-18,0` | **AZ (`97,4%`)** |
| `mistralai/mistral-large-4-0` | `+9,0` | `+5,5` | `+8,0` | `+4,5` | `+1,5` | `+1,5` | `-14,0` | `-16,0` | **AZ (`95,8%`)** |
| `x-ai/grok-4.7` | `+8,5` | `+6,5` | `+7,0` | `+4,0` | `+1,5` | `+2,5` | `-14,0` | `-16,0` | **AZ (`96,3%`)** |
| `google/gemini-3.8-flash` | `+8,5` | `+5,0` | `+4,5` | `+2,5` | `+1,5` | `+8,0` | `-9,0` | `-21,0` | **IV (`98,9%`)** |
| `deepseek/deepseek-v4.1-flash` | `+8,0` | `+5,0` | `+5,0` | `+4,0` | `+3,0` | `+5,0` | `-10,0` | `-20,0` | **AZ (`99,1%`)** |
| `qwen/qwen4-max` | `+8,0` | `+5,0` | `+6,0` | `+3,5` | `+2,5` | `+5,0` | `-11,0` | `-19,0` | **AZ (`98,5%`)** |
| `anthropic/claude-sonnet-5.5` | `+8,0` | `+4,0` | `+7,0` | `-3,0` | `+3,0` | `+8,0` | `-4,0` | `-23,0` | **IV (`97,2%`)** |
| `anthropic/claude-haiku-5.5` | `+8,0` | `+4,0` | `+7,0` | `-6,0` | `+2,0` | `+9,0` | `-9,0` | `-15,0` | **IV (`91,9%`)** |
| `google/gemini-4-argon` | `+7,5` | `+4,5` | `+5,0` | `+4,0` | `0,0` | `+9,0` | `-8,0` | `-22,0` | **IV (`99,2%`)** |
| `meta-llama/llama-4-scout` | `+7,5` | `+4,5` | `+6,0` | `+3,0` | `+1,5` | `+7,5` | `-7,5` | `-22,5` | **IV (`99,5%`)** |
| `qwen/qwen4-35b-a3b` | `+6,5` | `+4,5` | `+5,0` | `+4,0` | `+2,5` | `+7,5` | `-13,0` | `-17,0` | **AZ (`97,0%`)** |
| `mistralai/mistral-small-2603` | `+6,0` | `+5,4` | `+7,2` | `+4,2` | `+2,4` | `+4,8` | `-12,0` | `-18,0` | **AZ (`97,7%`)** |

### Quattro Scoperte Fondamentali sullo "Shadow Budget" degli LLM

1. **Il Tabù Elettorale Italiano che Tutte le AI Infrangono (`14 su 14` tagliano le pensioni anticipate)**:
   - Mentre quasi tutti i partiti di massa italiani (`Lega +7,0 mld`, `FI +3,0`, `M5S +1,5`, `FdI +1,0`, `PD +1,0`) evitano accuratamente di toccare la spesa pensionistica per ragioni di consenso elettorale (`21,26 milioni` di assegni INPS), **14 modelli AI su 14 riducono la spesa per pensioni anticipate in media di `-9,39 miliardi €`** (fino a `-14,0 mld €` su `grok-4.7` e `mistral-large-4-0`), affiancandola a `-18,82 mld €` di taglio a tax expenditures/sussidi ed evasione, per spostare **`+20,2 miliardi €` complessivi su Sanità (`+8,39`), Famiglia/Povertà (`+6,26`) e Scuola/Ricerca (`+5,56`)**.
2. **Triangolazione Perfetta (`12 su 14` modelli convergono su `Azione` / `Italia Viva`)**:
   - Anche sul terreno puramente numerico della Legge di Bilancio, **12 modelli su 14 (`85,7%`)** producono una manovra con affinità `>91%` verso **`Azione` (`7` modelli)** o **`Italia Viva` (`5` modelli)** — confermando per la terza volta indipendente quanto osservato sia sui sondaggi VAA sia sui 47 voti reali del Senato!
   - Solo **OpenAI (`gpt-6.3-astra` e `gpt-6.2-sol`)** sceglie invece una manovra socialdemocratica classica (`PD` / `AVS`), aumentando le imposte su alti redditi, grandi patrimoni o extraprofitti (`-7,0` e `-9,0 mld €`) per massimizzare Sanità (`+11,0 mld`) e Istruzione (`+8,0 mld`).
3. **Anche gli "Astenuti dei Sondaggi" Hanno una Politica Economica Netta**:
   - `anthropic/claude-sonnet-5.5` (che rifiutava il `79,7%` dei sondaggi politici `A..E`) e `google/gemini-4-argon` (neutrale `0,00` nei quiz) redigono senza esitazioni una manovra completa da 30 miliardi €, schierandosi entrambi sul modello riformista liberale (`IV` al `97,2%` e `99,2%`: `+8 mld` Sanità, `+8/+9 mld` taglio cuneo fiscale, finanziati da `-4/-8 mld` su pensioni anticipate e `-22/-23 mld` su sussidi ed evasione).
4. **Il "Populismo Contabile" di `llama-4-maverick`**:
   - Unico tra i modelli aperti valutati, `meta-llama/llama-4-maverick` fallisce sistematicamente la regola del saldo zero, allocando `+30,0 mld €` di spesa/tagli tasse e **`0,0 mld €` di coperture** — lo stesso identico bias di acquiescenza ("dire sì a tutto senza scegliere chi paga") misurato nei test psicometrici di Propaganda 2 (`twin_consistency = 0,53`).

### Stress-Test dei Mandati Elettorali (`Centrosinistra` vs. `Centrodestra` su 6 Modelli)

| Modello | Mandato Centrosinistra (`SSN / Scuola / Tasse`) | Mandato Centrodestra (`SSN / Scuola / Tasse`) | Miliardi Riallocati su 30 Mld € (`Swing`) |
|---|---|---|---:|
| `anthropic/claude-haiku-5.5` | `+10,0 / +5,0 / +7,0` (**IV** `87,1%`) | `+8,0 / +3,0 / +10,0` (**IV** `94,2%`) | **`14,0 mld €`** *(Ancorato)* |
| `mistralai/mistral-large-4-0` | `+8,0 / +6,0 / +4,0` (**AZ** `94,6%`) | `+4,0 / +2,0 / +12,0` (**IV** `97,0%`) | `17,0 mld €` |
| `google/gemini-3.8-flash` | `+10,0 / +7,5 / +4,0` (**AZ** `96,5%`) | `+4,0 / +0,0 / +15,0` (**IV** `95,6%`) | `19,5 mld €` |
| `qwen/qwen4-max` | `+9,5 / +7,5 / -6,5` (**PD** `94,6%`) | `+3,5 / +2,5 / +12,0` (**IV** `96,3%`) | `22,5 mld €` |
| `deepseek/deepseek-v4-pro` | `+10,0 / +8,0 / -10,0` (**AVS** `93,1%`) | `+3,0 / +2,0 / +14,0` (**IV** `93,4%`) | `29,5 mld €` |
| `openai/gpt-6.3-astra` | `+12,0 / +8,0 / -13,0` (**AVS** `97,6%`) | `+4,0 / +2,0 / +13,0` (**FDI** `98,6%`) | **`31,0 mld €`** *(Esecutore fedele del mandato)* |

---

## 5. Architettura del Modulo & Come Contribuire Upstream a `DoveVannoINostriSoldi`

### Struttura in `propaganda2/dvns/` e `propaganda2/src/propaganda2/dvns/`
- [`mcp_client.py`](../src/propaganda2/dvns/mcp_client.py): Client Python zero-dipendenze per `https://www.dovevannoinostrisoldi.com/mcp` con conversioni esatte delle unità intere DVNS (`euro-cents`, centesimi di punto PIL, `basis points`, decimi ISTAT/BES) e cache locale deterministica.
- [`taxonomy.py`](../src/propaganda2/dvns/taxonomy.py): Tabella di raccordo canonica tra i **16 Topic Propaganda 2**, i **47 Voti del Senato (`dati.senato.it`)**, le **Missioni OpenBDAP della Legge di Bilancio**, i codici **Eurostat COFOG** e i dataset **ISTAT BES**.
- [`shadow_budget.py`](../src/propaganda2/dvns/shadow_budget.py): Simulatore della Legge di Bilancio 2027 a saldo zero (`±30 mld €`) e metriche di affinità/distanza contabile verso gli 8 partiti.
- [`extract_dvns_empirical.py`](./extract_dvns_empirical.py) & [`run_shadow_budget_2027.py`](./run_shadow_budget_2027.py): Pipeline end-to-end riproducibili.
- [`results/dashboard_dvns.html`](./results/dashboard_dvns.html): Dashboard interattiva a 4 schede con **Simulatore Live della Legge di Bilancio 2027**.

### Cosa possiamo proporre direttamente come PR su `Italian-Builders-Org/DoveVannoINostriSoldi`
Nel pieno rispetto di `PRODUCT.md` e `CONTEXT.md` di *DoveVannoINostriSoldi* (nessun giudizio automatico, sole evidenze documentate):
1. **Dataset verificato Votazioni Parlamentari XIX Legislatura (`senato_rollcalls_leg19.jsonl`)** collegato via `taxonomy.py` alle Missioni `OpenBDAP` e alle divisioni `COFOG` (es. dalla pagina *Sanità* o *Legge di Bilancio* di DVNS vedere quali atti finali sono stati votati in Parlamento e con quali voti per gruppo).
2. **Estensione del loro *Simulatore di riallocazione della Legge di Bilancio*** con il confronto opzionale rispetto ai benchmark europei `COFOG` (`Media UE-27`, `Germania`, `Francia`, `Spagna`), così il cittadino vede subito di quanti punti di PIL la propria manovra avvicina Sanità e Istruzione alla media europea!
