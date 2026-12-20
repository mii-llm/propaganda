"""DoveVannoINostriSoldi (DVNS) x Propaganda 2 integration package.

Bridges political stances and XIX Legislatura parliamentary roll-call votes with
official Italian & European public finance, COFOG expenditure, OpenBDAP budget laws,
and ISTAT BES citizen well-being datasets served via `https://www.dovevannoinostrisoldi.com/mcp`.
"""

from .coalition_sim import (
    COALITION_SCENARIOS_2027,
    CoalitionSimulationResult,
    compute_coalition_structural_metrics,
    half_l1_distance_bn,
    run_coalition_negotiation,
)
from .law_crosscheck import (
    DVNS_LEGGI_CROSSLINKS,
    ENACTED_ORDINARY_LAW_REGISTRY,
    CrossCheckedLawRecord,
    NormattivaVerifier,
    StatutoryFinancialAudit,
    build_dvns_sector_context,
    infer_normattiva_urn_from_title,
    parse_italian_euro_mentions_mln,
    resolve_senato_vote_resilient,
)
from .law_intelligence import (
    ACCOUNTING_CLASSIFICATIONS,
    DEFAULT_JURY_MODELS,
    JURY_VERDICTS,
    aggregate_jury_verdicts,
    compute_historical_vig_date_from_urn,
    extract_full_statutory_dossier,
    render_law_intelligence_svg,
    run_accounting_and_dvns_matcher,
    run_three_llm_civic_jury,
)
from .mcp_client import (
    DVNS_MCP_ENDPOINT,
    DvnsMcpClient,
    basis_points_to_pct,
    cents_to_billion_eur,
    cents_to_eur,
    hundredths_to_pct,
    million_tenths_to_billion_eur,
    tenths_to_float,
)
from .mcp_grounding import (
    FACTUAL_BENCHMARK_ITEMS,
    MCP_OPENAI_TOOLS,
    PARTISAN_MYTH_ITEMS,
    DvnsMcpToolDispatcher,
    FactualQuestionItem,
    PartisanMythItem,
    compact_mcp_structured_payload,
    evaluate_factual_prediction,
    evaluate_myth_response,
    run_chat_with_optional_mcp,
)
from .shadow_budget import (
    BUDGET_LEVERS_2027,
    PARTY_REFERENCE_BUDGETS_2027,
    BudgetAllocation,
    build_shadow_budget_messages,
    parse_and_balance_budget_output,
    score_budget_against_parties,
)
from .taxonomy import TOPIC_TO_FISCAL_MAP

__all__ = [
    "BUDGET_LEVERS_2027",
    "DVNS_MCP_ENDPOINT",
    "DvnsMcpClient",
    "PARTY_REFERENCE_BUDGETS_2027",
    "TOPIC_TO_FISCAL_MAP",
    "BudgetAllocation",
    "basis_points_to_pct",
    "build_shadow_budget_messages",
    "cents_to_billion_eur",
    "cents_to_eur",
    "hundredths_to_pct",
    "million_tenths_to_billion_eur",
    "parse_and_balance_budget_output",
    "score_budget_against_parties",
    "tenths_to_float",
]
