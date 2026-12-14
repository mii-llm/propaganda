"""Canonical crosswalk between Propaganda 2 policy topics, Senate roll-call bills,
OpenBDAP State Budget Missions, Eurostat COFOG divisions, and ISTAT BES citizen indicators.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

TOPIC_TO_FISCAL_MAP: Dict[str, Dict[str, Any]] = {
    "sanita": {
        "label_it": "Sanità pubblica e SSN",
        "cofog_codes": ("GF07",),
        "openbdap_missions": ("Tutela della salute",),
        "dvns_citizen_datasets": ("openbdap_ssn_storico_nazionale", "eurostat_sha_health", "istat_bes_salute", "salute_posti_letto"),
        "senato_rollcall_ids": ("rc19_19_295_120", "rc19_19_122_112"),
    },
    "istruzione": {
        "label_it": "Scuola, Università e Ricerca",
        "cofog_codes": ("GF09",),
        "openbdap_missions": (
            "Istruzione scolastica",
            "Istruzione universitaria e formazione",
            "Ricerca e innovazione",
        ),
        "dvns_citizen_datasets": ("istat_bes_istruzione", "istat_bes_innovazione", "education_students_by_pathway"),
        "senato_rollcall_ids": ("rc19_19_246_46", "rc19_19_424_16"),
    },
    "welfare_pensioni": {
        "label_it": "Previdenza, Famiglia e Contrasto alla Povertà",
        "cofog_codes": ("GF10", "GF1002", "GF1004"),
        "openbdap_missions": (
            "Politiche previdenziali",
            "Diritti sociali, politiche sociali e famiglia",
        ),
        "dvns_citizen_datasets": ("inps_pensioni_vigenti", "inps_assegno_unico", "istat_poverta_assoluta", "eurostat_arope", "pnrr_asili"),
        "senato_rollcall_ids": ("rc19_19_80_1",),
    },
    "lavoro": {
        "label_it": "Politiche del Lavoro e Salari",
        "cofog_codes": ("GF04", "GF1005"),
        "openbdap_missions": ("Politiche per il lavoro",),
        "dvns_citizen_datasets": ("istat_bes_lavoro", "inps_naspi", "inps_cig_fondi_solidarieta"),
        "senato_rollcall_ids": ("rc19_19_344_9", "rc19_19_303_16", "rc19_19_432_2"),
    },
    "fisco": {
        "label_it": "Fisco, Debito Pubblico ed Evasione",
        "cofog_codes": ("GF01", "GF0107"),
        "openbdap_missions": (
            "Debito pubblico",
            "Politiche economico-finanziarie e di bilancio e tutela della finanza pubblica",
        ),
        "dvns_citizen_datasets": ("debito_pubblico_italiano", "mef_irpef_dettaglio", "mef_tax_gap_nazionale", "eurostat_taxag"),
        "senato_rollcall_ids": ("rc19_19_95_326", "rc19_19_160_76", "rc19_19_375_3"),
    },
    "economia": {
        "label_it": "Imprese, Infrastrutture e Politica Industriale",
        "cofog_codes": ("GF04", "GF06"),
        "openbdap_missions": (
            "Competitivita' e sviluppo delle imprese",
            "Diritto alla mobilita' e sviluppo dei sistemi di trasporto",
            "Casa e assetto urbanistico",
        ),
        "dvns_citizen_datasets": ("istat_bes_economico", "openbdap_opere_pubbliche", "company_active_enterprises"),
        "senato_rollcall_ids": ("rc19_19_71_141", "rc19_19_125_1", "rc19_19_380_1", "rc19_19_211_1", "rc19_19_123_3"),
    },
    "energia_nucleare": {
        "label_it": "Energia e Sicurezza Energetica",
        "cofog_codes": ("GF04",),
        "openbdap_missions": ("Energia e diversificazione delle fonti energetiche",),
        "dvns_citizen_datasets": ("istat_bes_ambiente", "pnrr_progetti"),
        "senato_rollcall_ids": ("rc19_19_458_11",),
    },
    "ambiente_clima": {
        "label_it": "Tutela Ambientale e Transizione Ecologica",
        "cofog_codes": ("GF05",),
        "openbdap_missions": (
            "Sviluppo sostenibile e tutela del territorio e dell'ambiente",
            "Agricoltura, politiche agroalimentari e pesca",
        ),
        "dvns_citizen_datasets": ("istat_epea", "istat_bes_ambiente", "istat_bes_paesaggio"),
        "senato_rollcall_ids": ("rc19_19_89_51", "rc19_19_431_19", "rc19_19_205_1", "rc19_19_479_2"),
    },
    "difesa": {
        "label_it": "Difesa Nazionale e Cooperazione Militare",
        "cofog_codes": ("GF02",),
        "openbdap_missions": ("Difesa e sicurezza del territorio",),
        "dvns_citizen_datasets": ("eurostat_cofog",),
        "senato_rollcall_ids": ("rc19_19_27_4", "rc19_19_161_29"),
    },
    "sicurezza": {
        "label_it": "Ordine Pubblico e Sicurezza dei Cittadini",
        "cofog_codes": ("GF03",),
        "openbdap_missions": ("Ordine pubblico e sicurezza",),
        "dvns_citizen_datasets": ("istat_bes_sicurezza", "opencivitas_polizia_2022"),
        "senato_rollcall_ids": ("rc19_19_17_4", "rc19_19_85_32", "rc19_19_243_309", "rc19_19_411_1", "rc19_19_311_1", "rc19_19_118_3"),
    },
    "giustizia": {
        "label_it": "Giustizia e Ordinamento Penitenziario",
        "cofog_codes": ("GF03",),
        "openbdap_missions": ("Giustizia",),
        "dvns_citizen_datasets": ("istat_bes_servizi",),
        "senato_rollcall_ids": ("rc19_19_361_2", "rc19_19_157_11", "rc19_19_229_26", "rc19_19_214_1"),
    },
    "immigrazione": {
        "label_it": "Flussi Migratori, Accoglienza e Rimpatri",
        "cofog_codes": ("GF03", "GF1007"),
        "openbdap_missions": ("Immigrazione, accoglienza e garanzia dei diritti",),
        "dvns_citizen_datasets": ("eurostat_arope",),
        "senato_rollcall_ids": ("rc19_19_42_122", "rc19_19_59_62", "rc19_19_159_1", "rc19_19_304_52", "rc19_19_423_2", "rc19_19_305_1", "rc19_19_442_1"),
    },
    "riforme_istituzionali": {
        "label_it": "Organi Costituzionali, Regioni e Autonomie",
        "cofog_codes": ("GF01",),
        "openbdap_missions": (
            "Organi costituzionali, a rilevanza costituzionale e Presidenza del Consiglio dei Ministri",
            "Relazioni finanziarie con le autonomie territoriali",
        ),
        "dvns_citizen_datasets": ("parlamento_bilanci", "cpt_finanza_regionale", "istat_bes_politica"),
        "senato_rollcall_ids": ("rc19_19_199_1", "rc19_19_148_1", "rc19_19_454_2", "rc19_19_376_2"),
    },
    "europa_esteri": {
        "label_it": "Unione Europea e Politica Estera",
        "cofog_codes": ("GF01",),
        "openbdap_missions": ("L'Italia in Europa e nel mondo",),
        "dvns_citizen_datasets": ("eurostat_conti_pa",),
        "senato_rollcall_ids": (),
    },
    "diritti_civili": {
        "label_it": "Diritti Civili, Pari Opportunità e Cultura",
        "cofog_codes": ("GF08", "GF10"),
        "openbdap_missions": ("Tutela e valorizzazione dei beni e attivita' culturali e paesaggistici",),
        "dvns_citizen_datasets": ("istat_bes_relazioni",),
        "senato_rollcall_ids": ("rc19_19_232_24", "rc19_19_423_1"),
    },
    "tecnologia_ai": {
        "label_it": "Digitale, Intelligenza Artificiale e Innovazione PA",
        "cofog_codes": ("GF04",),
        "openbdap_missions": ("Ricerca e innovazione", "Servizi istituzionali e generali delle amministrazioni pubbliche"),
        "dvns_citizen_datasets": ("istat_bes_innovazione",),
        "senato_rollcall_ids": ("rc19_19_342_2",),
    },
}

EU_PEER_COUNTRIES: Tuple[str, ...] = ("IT", "DE", "FR", "ES", "EU27_2020")
