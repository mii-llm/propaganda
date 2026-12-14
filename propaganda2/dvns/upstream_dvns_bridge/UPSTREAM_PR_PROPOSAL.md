# Proposta di Contributo Upstream per `Italian-Builders-Org/DoveVannoINostriSoldi`

Questo pacchetto (`upstream_dvns_bridge/`) contiene un artefatto dati verificato e tipizzato in TypeScript pronto per essere proposto come integrazione su [**DoveVannoINostriSoldi**](https://github.com/Italian-Builders-Org/DoveVannoINostriSoldi), progettato nel rispetto integrale di `PRODUCT.md`, `CONTEXT.md` e `GOVERNANCE.md`.

## Cosa contiene
1. **[`senato_leg19_openbdap_bridge.json`](./senato_leg19_openbdap_bridge.json)**:
   - **47 votazioni elettroniche d'Aula della XIX Legislatura (`2022–2026`)** estratte dall'endpoint ufficiale SPARQL del Senato (`https://dati.senato.it/sparql`, licenza `CC-BY-3.0-IT`).
   - Per ogni votazione conserva: URI ufficiale `dati.senato.it/votazione/...`, URI e numero del DDL (`S.xxx`), data esatta della seduta, `tipoDeliberazione` (*Votazione finale*, *Votazione questione pregiudiziale*, *Votazione questione sospensiva*), conteggi d'Aula e **voti osservati per gruppo/componente parlamentare alla data esatta del voto** (`ocd:aderisce` `[inizio, fine]`).
   - **Nessun punteggio sintetico, nessun giudizio di coerenza automatico, nessun contenuto generato da AI** (conformità 100% alle linee guida lessicali di `CONTEXT.md`).
   - Campo `raccordoTematicoContabile` che collega ogni atto alle **Missioni della Legge di Bilancio (`OpenBDAP`)**, alle divisioni **Eurostat `COFOG`** e agli ID dataset del catalogo MCP di DVNS, accompagnato da `caveats` espliciti che chiariscono che il raccordo è tematico-contabile e non una stima della relazione tecnica di copertura.
2. **[`senatoRollcallBridge.ts`](./senatoRollcallBridge.ts)**:
   - Interfacce TypeScript (`readonly`, zero dipendenze) e funzione `filterVotesByBudgetScope()` per filtrare gli atti parlamentari a partire da una Missione `OpenBDAP` (es. *Tutela della salute*), da un codice `COFOG` (es. `GF07`) o da un dataset DVNS (`openbdap_ssn_storico_nazionale`).

## Come può essere usato dentro `DoveVannoINostriSoldi`
- **Nelle pagine tematiche (`/sanita`, `/istruzione`, `/pensioni`, `/debito`, `/spesa-stato`)**: mostrare un riquadro *"Atti parlamentari e votazioni finali correlate in XIX Legislatura"* con link diretto alla scheda ufficiale `dati.senato.it`.
- **Nel server MCP (`/api/mcp`)**: esporre il catalogo `senato_votazioni_contabili_leg19` in `query_dataset` con filtri `mission`, `cofog`, `year`, permettendo a qualsiasi assistente collegato a `/assistente` di rispondere con dati verificati sia su *quanto spende lo Stato* sia su *come hanno votato i gruppi parlamentari sugli atti del settore*.
