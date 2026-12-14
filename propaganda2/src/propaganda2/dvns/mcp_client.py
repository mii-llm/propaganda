"""Zero-dependency Streamable-HTTP MCP client for DoveVannoINostriSoldi (`dovevannoinostrisoldi.com/mcp`).

Preserves DVNS exact integer scaling conventions (euro-cents, GDP share hundredths,
basis points, and tenths) and caches verified snapshots locally for offline reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

DVNS_MCP_ENDPOINT = "https://www.dovevannoinostrisoldi.com/mcp"


def cents_to_eur(cents: Optional[int | float]) -> Optional[float]:
    if cents is None:
        return None
    return float(cents) / 100.0


def cents_to_billion_eur(cents: Optional[int | float], ndigits: int = 3) -> Optional[float]:
    if cents is None:
        return None
    return round(float(cents) / 100_000_000_000.0, ndigits)


def hundredths_to_pct(val: Optional[int | float], ndigits: int = 2) -> Optional[float]:
    if val is None:
        return None
    return round(float(val) / 100.0, ndigits)


def basis_points_to_pct(bp: Optional[int | float], ndigits: int = 2) -> Optional[float]:
    if bp is None:
        return None
    return round(float(bp) / 100.0, ndigits)


def tenths_to_float(val: Optional[int | float], ndigits: int = 1) -> Optional[float]:
    if val is None:
        return None
    return round(float(val) / 10.0, ndigits)


def million_tenths_to_billion_eur(val: Optional[int | float], ndigits: int = 3) -> Optional[float]:
    """Convert `million-euros-tenths` (e.g. INPS `amountMillionTenths = 3534803` -> €353.4803B)."""
    if val is None:
        return None
    return round(float(val) / 10_000.0, ndigits)


class DvnsMcpClient:
    """Read-only JSON-RPC client for the DoveVannoINostriSoldi MCP server."""

    def __init__(
        self,
        endpoint: str = DVNS_MCP_ENDPOINT,
        *,
        cache_dir: Optional[str | Path] = None,
        timeout: float = 35.0,
        max_retries: int = 3,
    ) -> None:
        self.endpoint = endpoint
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = timeout
        self.max_retries = max_retries
        self._rpc_id = 0

    def _cache_path(self, method: str, params: Dict[str, Any]) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        canonical = json.dumps({"m": method, "p": params}, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        ds_tag = ""
        if method == "tools/call":
            args = params.get("arguments", {})
            ds_tag = f"{args.get('dataset') or params.get('name')}_"
        else:
            ds_tag = f"{method.replace('/', '_')}_"
        return self.cache_dir / f"{ds_tag}{digest}.json"

    def _rpc(self, method: str, params: Dict[str, Any], *, use_cache: bool = True) -> Dict[str, Any]:
        cpath = self._cache_path(method, params)
        if use_cache and cpath is not None and cpath.exists():
            return json.loads(cpath.read_text(encoding="utf-8"))

        self._rpc_id += 1
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": self._rpc_id, "method": method, "params": params}
        ).encode("utf-8")

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                self.endpoint,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                    "User-Agent": "Propaganda2-DVNS-Integration/2.0 (https://github.com/mii-llm/propaganda)",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                parsed: Optional[Dict[str, Any]] = None
                for line in raw.splitlines():
                    if line.startswith("data: "):
                        parsed = json.loads(line[6:])
                        break
                if parsed is None:
                    parsed = json.loads(raw)
                if "error" in parsed:
                    raise RuntimeError(f"DVNS MCP RPC error: {parsed['error']}")
                result = parsed.get("result", {})
                if cpath is not None:
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    cpath.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                return result
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < self.max_retries:
                    backoff = 3.5 * (attempt + 1) if "429" in str(exc) else 1.2 * (attempt + 1)
                    time.sleep(backoff)
        raise RuntimeError(f"DVNS MCP call {method} failed after {self.max_retries} attempts: {last_err}")

    def list_datasets(self, *, use_cache: bool = True) -> List[Dict[str, Any]]:
        res = self._rpc(
            "tools/call",
            {"name": "list_datasets", "arguments": {}},
            use_cache=use_cache,
        )
        sc = res.get("structuredContent", {})
        return list(sc.get("datasets", []))

    def query_dataset(
        self,
        dataset: str,
        *,
        use_cache: bool = True,
        **filters: Any,
    ) -> Dict[str, Any]:
        clean_filters = {k: v for k, v in filters.items() if v is not None}
        args = {"dataset": dataset, **clean_filters}
        res = self._rpc(
            "tools/call",
            {"name": "query_dataset", "arguments": args},
            use_cache=use_cache,
        )
        if res.get("isError"):
            msg = res.get("content", [{}])[0].get("text", "Unknown MCP tool error")
            raise ValueError(f"DVNS query_dataset({dataset}) error: {msg}")
        sc = res.get("structuredContent", {})
        if sc.get("ok") is False:
            raise RuntimeError(f"DVNS dataset {dataset} upstream failure: {sc.get('error')}")
        return dict(sc.get("data", sc))
