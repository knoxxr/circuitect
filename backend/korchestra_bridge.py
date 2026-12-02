"""Bidirectional Zero-Copy integration bridge between PanelCraft AI and KOrchestra Live Hub.

- Receives `notifications/twin_patch` events forwarded by KAgent (mechanical additions/moves/orphans).
- Tracks unwired mechanical device candidates and orphaned entities needing safe Re-bind.
- Pushes deterministic PanelCraft AI SSOT outputs (PLC I/O channels, terminals, wire numbers,
  BOM cost, IEC 60909/60890 ERC status) into KOrchestra `layer:elec` without copying files.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from typing import Any


class KOrchestraInbox:
    """Thread-safe live inbox for KOrchestra notifications/twin_patch events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mech_updates: dict[str, dict[str, Any]] = {}
        self._orphaned: dict[str, dict[str, Any]] = {}
        self._recent: list[dict[str, Any]] = []

    def record_patch(self, patch: dict[str, Any]) -> None:
        if not isinstance(patch, dict):
            return
        uid = str(patch.get("entity_uid", "")).strip()
        layer = str(patch.get("layer", "")).strip()
        op = str(patch.get("op", "")).strip()

        with self._lock:
            self._recent.append(patch)
            if len(self._recent) > 100:
                self._recent = self._recent[-100:]
            if not uid:
                return
            if op == "orphan":
                self._orphaned[uid] = patch
                self._mech_updates.pop(uid, None)
            elif op == "rebind":
                pjson = patch.get("patch_json") or {}
                if isinstance(pjson, dict) and pjson.get("from_uid"):
                    self._orphaned.pop(str(pjson["from_uid"]), None)
            elif layer == "mech" and op in ("upsert", "patch"):
                self._mech_updates[uid] = patch
            elif layer == "elec" and op in ("upsert", "patch"):
                self._mech_updates.pop(uid, None)

    def clear_orphan(self, entity_uid: str) -> None:
        with self._lock:
            self._orphaned.pop(entity_uid, None)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "unwired_mech_updates": list(self._mech_updates.values()),
                "orphaned_entities": list(self._orphaned.values()),
                "recent_count": len(self._recent),
                "recent_patches": list(self._recent[-20:]),
            }

    def clear(self) -> None:
        with self._lock:
            self._mech_updates.clear()
            self._orphaned.clear()
            self._recent.clear()


korchestra_inbox = KOrchestraInbox()


def _post_korchestra_mcp(hub_url: str, tool: str, arguments: dict[str, Any], hub_token: str = "") -> dict[str, Any]:
    url = hub_url.rstrip("/") + "/mcp/elec"
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if hub_token:
        headers["Authorization"] = f"Bearer {hub_token}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _entity_uid_for_tag(tag: str) -> str:
    clean = tag.strip().lower().replace(" ", "_")
    return clean if clean.startswith("ent:") else f"ent:{clean}"


def push_project_to_korchestra(
    *,
    design: Any,
    hub_url: str,
    korchestra_project_id: int,
    hub_token: str = "",
    open_ncr_on_erc_error: bool = True,
) -> dict[str, Any]:
    """Push every load unit's deterministic electrical layer (PLC I/O, terminals, wire numbers, BOM, ERC)
    from a computed PanelCraft AI design into KOrchestra Live Hub (`layer:elec`)."""
    prj = design.project
    erc_errors = sum(1 for r in design.rule_checks if r.severity == "ERROR")
    erc_warnings = sum(1 for r in design.rule_checks if r.severity == "WARNING")

    pushed_entities: list[str] = []
    for unit in prj.loads:
        tag_upper = unit.tag.strip().upper()
        entity_uid = _entity_uid_for_tag(unit.tag)
        matched_channels = [
            ch.model_dump()
            for ch in design.plc_channels
            if tag_upper in str(ch.unit_tag).upper() or tag_upper in str(ch.signal_name).upper()
        ]
        plc_addresses = [f"{ch['io_type']}:{ch['plc_address']}" for ch in matched_channels if ch.get("plc_address")]
        terminals = [ch["terminal_tag"] for ch in matched_channels if ch.get("terminal_tag")]
        wire_numbers = [ch["wire_number"] for ch in matched_channels if ch.get("wire_number")]

        _post_korchestra_mcp(
            hub_url,
            "twin.patch_layer",
            {
                "project_id": korchestra_project_id,
                "entity_uid": entity_uid,
                "kind": _load_type_to_twin_kind(unit.load_type),
                "display_name": unit.name,
                "layer": "elec",
                "patch": {
                    "panelcraft_project_id": prj.id,
                    "load_tag": unit.tag,
                    "load_type": unit.load_type,
                    "voltage": f"{unit.voltage}V",
                    "cable_length_m": unit.cable_length_m,
                    "bom_total_krw": design.bom_total_krw,
                    "plc_vendor": getattr(prj, "preferred_plc_vendor", ""),
                    "plc_addresses": plc_addresses,
                    "terminals": terminals,
                    "wire_numbers": wire_numbers,
                    "plc_channels": matched_channels,
                    "erc_errors": erc_errors,
                    "erc_warnings": erc_warnings,
                    "synced_by": "panelcraft-ai",
                },
            },
            hub_token=hub_token,
        )
        pushed_entities.append(entity_uid)

    ncr_response = None
    if open_ncr_on_erc_error and erc_errors > 0:
        ncr_response = _post_korchestra_mcp(
            hub_url,
            "workflow.open_ncr",
            {
                "project_id": korchestra_project_id,
                "kind": "NCR",
                "severity": "major",
                "to_dept": "DESIGN",
                "title": f"PanelCraft AI ({prj.id}) ERC 검증 오류 {erc_errors}건",
                "payload": {
                    "panelcraft_project_id": prj.id,
                    "erc_errors": erc_errors,
                    "erc_warnings": erc_warnings,
                },
            },
            hub_token=hub_token,
        )

    return {
        "ok": True,
        "panelcraft_project_id": prj.id,
        "korchestra_project_id": korchestra_project_id,
        "pushed_count": len(pushed_entities),
        "pushed_entities": pushed_entities,
        "erc_errors": erc_errors,
        "erc_warnings": erc_warnings,
        "ncr_filed": ncr_response is not None,
    }


def fetch_unwired_from_korchestra(hub_url: str, korchestra_project_id: int, hub_token: str = "") -> dict[str, Any]:
    """Query KOrchestra for active mechanical actuators/sensors lacking an electrical layer."""
    return _post_korchestra_mcp(
        hub_url,
        "twin.query_unwired",
        {"project_id": korchestra_project_id},
        hub_token=hub_token,
    )


def rebind_in_korchestra(
    hub_url: str, korchestra_project_id: int, from_uid: str, to_uid: str, hub_token: str = ""
) -> dict[str, Any]:
    """Re-bind electrical/control layers from an orphaned mechanical entity to its replacement."""
    resp = _post_korchestra_mcp(
        hub_url,
        "twin.rebind_entity",
        {"project_id": korchestra_project_id, "from_uid": from_uid, "to_uid": to_uid},
        hub_token=hub_token,
    )
    korchestra_inbox.clear_orphan(from_uid)
    return resp


def _load_type_to_twin_kind(load_type: str) -> str:
    mapping = {
        "solenoid_group": "cylinder",
        "sensor_group": "sensor",
        "motor_inv": "conveyor",
        "motor_dol": "motor",
        "servo": "robot",
        "heater": "heater",
        "safety_circuit": "safety",
    }
    return mapping.get(load_type, "component")
