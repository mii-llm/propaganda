/**
 * TypeScript schema & helper utilities for integrating XIX Legislatura Senate
 * electronic roll-call votes (`dati.senato.it/sparql`) with DoveVannoINostriSoldi
 * OpenBDAP Budget Missions, Eurostat COFOG divisions, and MCP datasets.
 *
 * Conforms strictly to DoveVannoINostriSoldi `PRODUCT.md` and `CONTEXT.md`:
 *   - Explicit official provenance, dates, units, and accounting caveats
 *   - Neutral descriptive terminology ("votiOsservatiPerGruppo", "tipoDeliberazione")
 *   - Zero synthetic scores, zero automatic consistency verdicts
 */

export interface GruppoVotoOsservato {
  readonly favorevoli: number;
  readonly contrari: number;
  readonly astenuti: number;
  readonly votantiOsservati: number;
}

export interface RaccordoTematicoContabile {
  readonly ambito: string;
  readonly openbdapMissions: readonly string[];
  readonly eurostatCofogCodes: readonly string[];
  readonly dvnsDatasetIds: readonly string[];
}

export interface VotazioneSenatoContabile {
  readonly votazioneId: string;
  readonly legislatura: 19;
  readonly camera: "Senato della Repubblica";
  readonly votazioneUri: string;
  readonly dataVotazione: string;
  readonly tipoDeliberazione: string;
  readonly esitoAula: string;
  readonly atto: {
    readonly ddlUri: string;
    readonly numeroFase: string;
    readonly titoloUfficiale: string;
    readonly statoOsservato: string;
  };
  readonly conteggioAula: {
    readonly favorevoli: number;
    readonly contrari: number;
    readonly astenuti: number;
  };
  readonly votiOsservatiPerGruppo: Readonly<Record<string, GruppoVotoOsservato>>;
  readonly raccordoTematicoContabile: RaccordoTematicoContabile;
}

export interface SenatoOpenBdapBridgeCatalog {
  readonly datasetId: "senato-votazioni-contabili-leg19";
  readonly version: string;
  readonly generatedAt: string;
  readonly provenance: {
    readonly owner: string;
    readonly sparqlEndpoint: string;
    readonly ontology: string;
    readonly license: string;
    readonly groupResolutionMethod: string;
  };
  readonly caveats: readonly string[];
  readonly count: number;
  readonly votazioni: readonly VotazioneSenatoContabile[];
}

/**
 * Filter roll-call votes linked to a given OpenBDAP State Budget mission name
 * or Eurostat COFOG code (e.g., "Tutela della salute" or "GF07").
 */
export function filterVotesByBudgetScope(
  catalog: SenatoOpenBdapBridgeCatalog,
  opts: { openbdapMission?: string; cofogCode?: string; dvnsDatasetId?: string },
): VotazioneSenatoContabile[] {
  return catalog.votazioni.filter((v) => {
    const r = v.raccordoTematicoContabile;
    if (opts.openbdapMission && !r.openbdapMissions.includes(opts.openbdapMission)) {
      return false;
    }
    if (opts.cofogCode && !r.eurostatCofogCodes.includes(opts.cofogCode)) {
      return false;
    }
    if (opts.dvnsDatasetId && !r.dvnsDatasetIds.includes(opts.dvnsDatasetId)) {
      return false;
    }
    return true;
  });
}
