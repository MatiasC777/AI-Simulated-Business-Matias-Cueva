import calendar
import copy
import datetime as dt
import io
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ==============================================================================
# 1. CONSTANTS, DEFAULTS & ROB-2 SPECIFICATION
# ==============================================================================

PATHWAY_ID = "ROB-2"
COURSE_NAME = "Precalculus"
BUSINESS_NAME = "Robotics kit and repair studio"
CURRENCY = "USD"
TWO_PLACES = Decimal("0.01")

FIXTURE_ROWS = [
    {"month": "2027-01", "requested": 40, "capacity_override": 30, "ad_cost": Decimal("0.00")},
    {"month": "2027-02", "requested": 44, "capacity_override": 30, "ad_cost": Decimal("100.00")},
    {"month": "2027-03", "requested": 36, "capacity_override": 22, "ad_cost": Decimal("0.00")},
]

FIXTURE_EXPECTED = [
    {"month": "2027-01", "sold": 30, "revenue": Decimal("3600.00"), "total_expense": Decimal("2550.00"), "profit": Decimal("1050.00"), "closing_cash": Decimal("6950.00"), "closing_stock": 70, "closing_inv_val": Decimal("2100.00")},
    {"month": "2027-02", "sold": 30, "revenue": Decimal("3600.00"), "total_expense": Decimal("2650.00"), "profit": Decimal("950.00"), "closing_cash": Decimal("8800.00"), "closing_stock": 40, "closing_inv_val": Decimal("1200.00")},
    {"month": "2027-03", "sold": 22, "revenue": Decimal("2640.00"), "total_expense": Decimal("2030.00"), "profit": Decimal("610.00"), "closing_cash": Decimal("10070.00"), "closing_stock": 18, "closing_inv_val": Decimal("540.00")},
]


def d_money(val: Any) -> Decimal:
    return Decimal(str(val)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def last_day_of_month(ym: str) -> str:
    year, month = map(int, ym.split("-"))
    last_day = calendar.monthrange(year, month)[1]
    return f"{year:04d}-{month:02d}-{last_day:02d}"


def build_initial_snapshot(team_id: str = "TEAM-ROB-01", level: str = "Advanced") -> Dict[str, Any]:
    return {
        "team_id": team_id,
        "course": COURSE_NAME,
        "pathway_id": PATHWAY_ID,
        "business_name": BUSINESS_NAME,
        "snapshot_id": "SNAP-ROB2-V1",
        "state_version": 1,
        "simulation_date": "2026-12-31",
        "base_period": "monthly",
        "working_days": 20,
        "calendar_days": 30,
        "currency": CURRENCY,
        "selected_level": level,
        "level_by_skill": {
            "Rational Average Cost & Asymptotes": level,
            "Function Composition & Piecewise Profit": level,
            "Periodic Seasonality / Exponential Growth": level,
        },
        "teacher_approved_skills": [
            "Rational Average Cost & Asymptotes",
            "Function Composition & Piecewise Profit",
            "Periodic Seasonality / Exponential Growth",
        ],
        "assumptions": [
            "Fictional teaching baseline for Career Venture Lab ROB-2.",
            "Simplified accrual: immediate customer cash collection; no receivables.",
            "Borrowing, interest, refunds, depreciation, and sales tax are disabled at baseline.",
            "ROB rule: variable costs and component inventory are consumed on ATTEMPTED units (including failed builds).",
            "Cash leaves when restocking inventory; startup inventory ($3,000) is already paid.",
        ],
        "sources": [
            {"id": "SRC-01", "label": "Career Venture Lab Student Handbook (Nov 2026), ROB-2 & ROB Package", "type": "supplied"}
        ],
        "offerings": [
            {
                "offering_id": "OFF-KIT-01",
                "name": "Introductory robot kit",
                "unit": "kit",
                "price": "120.00",
                "demand_rule": "q(p) = max(0, 2*D0 - (D0/p0)*p)",
                "capacity_rule": "min(floor(staff_hours/hours_per_unit), available_stock)",
                "primary": True,
            },
            {
                "offering_id": "OFF-SNS-02",
                "name": "Sensor upgrade",
                "unit": "upgrade",
                "price": "45.00",
                "demand_rule": "Optional secondary offering (requires separate allocation)",
                "capacity_rule": "Separate allocation required",
                "primary": False,
            },
            {
                "offering_id": "OFF-RPR-03",
                "name": "Repair service",
                "unit": "repair",
                "price": "60.00",
                "demand_rule": "Optional secondary offering (requires separate allocation)",
                "capacity_rule": "Separate allocation required",
                "primary": False,
            },
        ],
        "funding": [
            {"id": "FND-01", "type": "owner_contribution", "amount": "12000.00", "date": "2026-12-31", "notes": "Initial owner equity"},
        ],
        "balances": {
            "owner_contribution": "12000.00",
            "equipment_assets_gross": "4000.00",
            "pre_opening_expense": "0.00",
            "opening_inventory_value": "3000.00",
            "opening_stock_units": 100,
            "cash": "5000.00",
            "inventory_value": "3000.00",
            "stock_units": 100,
            "debt_principal": "0.00",
            "retained_earnings": "0.00",
        },
        "parameters": {
            "base_price": "120.00",
            "D0": 40,
            "staff_hours": 90.0,
            "hours_per_unit": 3.0,
            "component_unit_cost": "30.00",
            "defect_rate": 0.0,
            "random_seed": 2027,
        },
        "cost_lines": [
            {"id": "VC-01", "name": "components_COGS", "kind": "variable", "amount": "30.00", "unit": "attempted_kit", "is_component": True},
            {"id": "VC-02", "name": "assembly_labor", "kind": "variable", "amount": "20.00", "unit": "attempted_kit", "is_component": False},
            {"id": "VC-03", "name": "packaging", "kind": "variable", "amount": "10.00", "unit": "attempted_kit", "is_component": False},
            {"id": "VC-04", "name": "warranty_consumables", "kind": "variable", "amount": "5.00", "unit": "attempted_kit", "is_component": False},
            {"id": "FC-01", "name": "workspace", "kind": "fixed", "amount": "250.00", "unit": "month", "is_component": False},
            {"id": "FC-02", "name": "software", "kind": "fixed", "amount": "100.00", "unit": "month", "is_component": False},
            {"id": "FC-03", "name": "equipment_maintenance", "kind": "fixed", "amount": "150.00", "unit": "month", "is_component": False},
            {"id": "FC-04", "name": "admin", "kind": "fixed", "amount": "100.00", "unit": "month", "is_component": False},
        ],
        "capacity": {
            "staff_hours": 90.0,
            "hours_per_unit": 3.0,
            "derived_capacity": 30,
            "stock_units": 100,
        },
        "ledger": [],
        "campaigns": [],
        "decisions": [],
        "processed_run_ids": [],
    }


# ==============================================================================
# 2. DETERMINISTIC ROB SIMULATION ENGINE & VALIDATION
# ==============================================================================

def get_cost_totals(snapshot: Dict[str, Any]) -> Tuple[Decimal, Decimal, Decimal, Decimal]:
    comp_unit = d_money(snapshot["parameters"]["component_unit_cost"])
    noncomp_unit = Decimal("0.00")
    fixed_total = Decimal("0.00")

    for line in snapshot["cost_lines"]:
        amt = d_money(line["amount"])
        if line["kind"] == "variable":
            if line.get("is_component"):
                comp_unit = amt
            else:
                noncomp_unit += amt
        elif line["kind"] == "fixed":
            fixed_total += amt

    var_per_unit = comp_unit + noncomp_unit
    return comp_unit, noncomp_unit, var_per_unit, fixed_total


def step_rob_month(
    snapshot: Dict[str, Any],
    *,
    run_id: str,
    sim_month: str,
    requested_units: int,
    price_override: Optional[Decimal] = None,
    restock_units: int = 0,
    defect_rate_override: Optional[float] = None,
    ad_cost: Decimal = Decimal("0.00"),
    campaign_id: Optional[str] = None,
    loan_cash: Decimal = Decimal("0.00"),
    loan_principal_repaid: Decimal = Decimal("0.00"),
    interest_expense: Decimal = Decimal("0.00"),
    additional_capex: Decimal = Decimal("0.00"),
    refund_amount: Decimal = Decimal("0.00"),
    capacity_override: Optional[int] = None,
    mode_label: str = "NORMAL",
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Executes one deterministic monthly step for ROB-2.
    Enforces duplicate run_id protection, campaign_id uniqueness, and exact ROB accounting.
    """
    if run_id in snapshot["processed_run_ids"]:
        return False, f"Duplicate run_id '{run_id}' rejected: no duplicate transactions created.", snapshot

    if campaign_id:
        existing_campaigns = {c["campaign_id"] for c in snapshot["campaigns"]}
        if campaign_id in existing_campaigns:
            return False, f"Duplicate campaign_id '{campaign_id}' rejected: campaign expense already recorded.", snapshot

    if requested_units < 0 or restock_units < 0:
        return False, "Validation error: requested_units and restock_units must be non-negative integers.", snapshot

    defect_rate = float(snapshot["parameters"]["defect_rate"] if defect_rate_override is None else defect_rate_override)
    if not (0.0 <= defect_rate <= 1.0):
        return False, "Validation error: defect_rate must be in [0, 1].", snapshot

    new_snap = copy.deepcopy(snapshot)
    bal = new_snap["balances"]
    params = new_snap["parameters"]

    price = d_money(params["base_price"] if price_override is None else price_override)
    comp_unit, noncomp_unit, var_per_unit, fixed_total = get_cost_totals(new_snap)

    staff_hours = float(params["staff_hours"])
    hours_per_unit = float(params["hours_per_unit"])
    derived_cap = math.floor(staff_hours / hours_per_unit) if hours_per_unit > 0 else 0
    effective_cap = int(capacity_override) if capacity_override is not None else derived_cap

    opening_stock = int(bal["stock_units"])
    opening_inv_val = d_money(bal["inventory_value"])
    opening_cash = d_money(bal["cash"])
    opening_debt = d_money(bal["debt_principal"])
    opening_re = d_money(bal["retained_earnings"])
    opening_equip = d_money(bal["equipment_assets_gross"])

    available_stock = opening_stock + int(restock_units)
    attempted = min(int(requested_units), effective_cap, available_stock)
    failed = math.floor(attempted * defect_rate)
    sold = attempted - failed
    unserved_demand = max(0, int(requested_units) - attempted)

    # Income statement calculations (ROB: variable expenses apply to ATTEMPTED units)
    gross_revenue = d_money(price * sold)
    net_revenue = d_money(gross_revenue - d_money(refund_amount))
    consumed_comp_cost = d_money(comp_unit * attempted)
    noncomp_var_cost = d_money(noncomp_unit * attempted)
    variable_expense = d_money(consumed_comp_cost + noncomp_var_cost)
    failed_writeoff_memo = d_money(var_per_unit * failed)
    marketing_exp = d_money(ad_cost)
    interest_exp = d_money(interest_expense)

    operating_profit = d_money(net_revenue - variable_expense - fixed_total - marketing_exp)
    net_profit = d_money(operating_profit - interest_exp)

    # Cash & Inventory flows (ROB: cash leaves on restock, not on startup inventory consumption)
    restock_cash_out = d_money(comp_unit * int(restock_units))
    ending_cash = d_money(
        opening_cash
        + net_revenue
        - restock_cash_out
        - noncomp_var_cost
        - fixed_total
        - marketing_exp
        - interest_exp
        - d_money(loan_principal_repaid)
        - d_money(additional_capex)
        + d_money(loan_cash)
    )

    if ending_cash < Decimal("0.00"):
        return False, f"Insufficient cash: ending cash would be ${ending_cash} (< $0.00).", snapshot

    ending_stock = available_stock - attempted
    ending_inv_val = d_money(opening_inv_val + restock_cash_out - consumed_comp_cost)
    ending_debt = d_money(opening_debt + d_money(loan_cash) - d_money(loan_principal_repaid))
    ending_equip = d_money(opening_equip + d_money(additional_capex))
    ending_re = d_money(opening_re + net_profit)

    next_ver = int(new_snap["state_version"]) + 1
    tx_date = last_day_of_month(sim_month)

    def add_tx(ev_type: str, cat: str, amt: Decimal, qty: int, u_price: Decimal, fin_type: str = "operating", camp_id: str = ""):
        if amt == Decimal("0.00") and qty == 0 and ev_type not in {"SIM_SUMMARY", "REVENUE"}:
            return
        tx_idx = len(new_snap["ledger"]) + 1
        new_snap["ledger"].append({
            "transaction_id": f"TX-{next_ver:03d}-{tx_idx:04d}",
            "run_id": run_id,
            "date": tx_date,
            "month": sim_month,
            "mode": mode_label,
            "event_type": ev_type,
            "category": cat,
            "amount": str(d_money(amt)),
            "quantity": int(qty),
            "unit_price": str(d_money(u_price)),
            "offering_id": "OFF-KIT-01",
            "campaign_id": camp_id,
            "financing_type": fin_type,
            "state_version": next_ver,
            "meta": {
                "requested": int(requested_units),
                "effective_capacity": int(effective_cap),
                "attempted": int(attempted),
                "failed": int(failed),
                "sold": int(sold),
                "unserved_demand": int(unserved_demand),
                "failed_writeoff_included": str(failed_writeoff_memo),
                "profit": str(net_profit),
                "closing_cash": str(ending_cash),
                "closing_stock": int(ending_stock),
                "closing_inv_val": str(ending_inv_val),
            },
        })

    if d_money(loan_cash) > 0:
        add_tx("FINANCING_INFLOW", "loan_proceeds", d_money(loan_cash), 0, Decimal("0.00"), "financing")
    if d_money(loan_principal_repaid) > 0:
        add_tx("FINANCING_OUTFLOW", "principal_repayment", d_money(loan_principal_repaid), 0, Decimal("0.00"), "financing")
    if d_money(additional_capex) > 0:
        add_tx("INVESTING_OUTFLOW", "equipment_capex", d_money(additional_capex), 0, Decimal("0.00"), "investing")
    if restock_units > 0:
        add_tx("INVENTORY_RESTOCK", "component_purchase", restock_cash_out, restock_units, comp_unit, "working_capital")

    add_tx("REVENUE", "kit_sales", net_revenue, sold, price, "operating")
    add_tx("EXPENSE_VARIABLE", "components_and_build_var", variable_expense, attempted, var_per_unit, "operating")
    add_tx("EXPENSE_FIXED", "monthly_fixed_overhead", fixed_total, 1, fixed_total, "operating")
    if marketing_exp > 0:
        c_id = campaign_id or f"CAMP-{sim_month}"
        add_tx("EXPENSE_MARKETING", "own_advertising", marketing_exp, 1, marketing_exp, "operating", c_id)
        new_snap["campaigns"].append({
            "campaign_id": c_id,
            "month": sim_month,
            "cost": str(marketing_exp),
            "status": "LAUNCHED_SIMULATED",
            "state_version": next_ver,
        })
    if interest_exp > 0:
        add_tx("EXPENSE_INTEREST", "loan_interest", interest_exp, 0, Decimal("0.00"), "financing")

    bal["cash"] = str(ending_cash)
    bal["inventory_value"] = str(ending_inv_val)
    bal["stock_units"] = int(ending_stock)
    bal["debt_principal"] = str(ending_debt)
    bal["equipment_assets_gross"] = str(ending_equip)
    bal["retained_earnings"] = str(ending_re)

    new_snap["capacity"] = {
        "staff_hours": staff_hours,
        "hours_per_unit": hours_per_unit,
        "derived_capacity": derived_cap,
        "effective_capacity": effective_cap,
        "stock_units": int(ending_stock),
    }
    new_snap["state_version"] = next_ver
    new_snap["snapshot_id"] = f"SNAP-ROB2-V{next_ver}"
    new_snap["simulation_date"] = tx_date
    new_snap["processed_run_ids"].append(run_id)

    summary_msg = (
        f"[{sim_month}] Sold {sold}/{attempted} attempted (req {requested_units}, cap {effective_cap}) | "
        f"Rev ${net_revenue:,.2f} | Profit ${net_profit:,.2f} | Cash ${ending_cash:,.2f} | Stock {ending_stock} sets"
    )
    return True, summary_msg, new_snap


def validate_and_import_snapshot(raw_text: str, current_snap: Dict[str, Any]) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON format: {exc}", None

    required = ["team_id", "course", "pathway_id", "snapshot_id", "state_version", "balances", "parameters", "cost_lines", "ledger"]
    missing = [k for k in required if k not in data]
    if missing:
        return False, f"Rejected import: missing required fields {missing}.", None

    if data["team_id"] != current_snap["team_id"]:
        return False, f"Rejected import: team_id '{data['team_id']}' does not match active team '{current_snap['team_id']}'.", None

    if data["pathway_id"] != PATHWAY_ID:
        return False, f"Rejected import: pathway_id '{data['pathway_id']}' does not match '{PATHWAY_ID}'.", None

    if int(data["state_version"]) < int(current_snap["state_version"]):
        return False, (
            f"Rejected stale snapshot/recommendation: imported v{data['state_version']} is older than "
            f"current state v{current_snap['state_version']}."
        ), None

    if int(data["balances"]["stock_units"]) < 0 or d_money(data["balances"]["cash"]) < 0:
        return False, "Rejected import: negative cash or stock_units detected.", None

    return True, f"Restored snapshot {data['snapshot_id']} (v{data['state_version']}) for {data['team_id']}.", data


# ==============================================================================
# 3. PRECALCULUS MATHEMATICAL MODELS (FOUNDATION / APPLIED / ADVANCED)
# ==============================================================================

def precalc_average_cost(s: float, fixed_cost: float, var_cost: float) -> Optional[float]:
    if s <= 0:
        return None
    return fixed_cost / s + var_cost


def precalc_demand_from_price(p: float, d0: float, p0: float) -> float:
    return max(0.0, 2.0 * d0 - (d0 / p0) * p)


def precalc_seasonal_demand(t: int, d0: float) -> float:
    return d0 * (1.0 + 0.20 * math.sin(2.0 * math.pi * (t - 1) / 12.0))


def precalc_exp_growth_demand(t: int, d0: float, monthly_rate: float) -> float:
    return d0 * ((1.0 + monthly_rate) ** (t - 1))


# ==============================================================================
# 4. AUTOMATED STAGE 1 ACCEPTANCE TEST SUITE
# ==============================================================================

def run_all_acceptance_tests(team_id: str) -> List[Dict[str, str]]:
    results = []

    # Test 1: 3-Month Fixture Replay
    s_fix = build_initial_snapshot(team_id, "Advanced")
    fix_ok = True
    fix_notes = []
    for idx, (row, exp) in enumerate(zip(FIXTURE_ROWS, FIXTURE_EXPECTED), start=1):
        ok, msg, s_fix = step_rob_month(
            s_fix,
            run_id=f"FIX-RUN-{idx}",
            sim_month=row["month"],
            requested_units=row["requested"],
            ad_cost=row["ad_cost"],
            capacity_override=row["capacity_override"],
            mode_label="FIXTURE_TEST",
        )
        last_rev = [tx for tx in s_fix["ledger"] if tx["run_id"] == f"FIX-RUN-{idx}" and tx["event_type"] == "REVENUE"][0]
        meta = last_rev["meta"]
        if (
            not ok
            or meta["sold"] != exp["sold"]
            or d_money(last_rev["amount"]) != exp["revenue"]
            or d_money(meta["profit"]) != exp["profit"]
            or d_money(meta["closing_cash"]) != exp["closing_cash"]
            or meta["closing_stock"] != exp["closing_stock"]
        ):
            fix_ok = False
        fix_notes.append(f"{row['month']}: Sold={meta['sold']}, Profit=${meta['profit']}, Cash=${meta['closing_cash']}, Stock={meta['closing_stock']}")
    results.append({"Test": "1. ROB 3-Month Fixture Replay", "Status": "PASS" if fix_ok else "FAIL", "Evidence": " | ".join(fix_notes)})

    # Test 2: Business-Specific Low-Stock Test
    s_stk = build_initial_snapshot(team_id, "Advanced")
    s_stk["balances"]["stock_units"] = 10
    s_stk["balances"]["inventory_value"] = "300.00"
    ok2, _, s_stk = step_rob_month(s_stk, run_id="TEST-STOCK-10", sim_month="2027-01", requested_units=40, restock_units=0)
    meta2 = [tx for tx in s_stk["ledger"] if tx["run_id"] == "TEST-STOCK-10" and tx["event_type"] == "REVENUE"][0]["meta"]
    pass2 = ok2 and meta2["sold"] == 10 and d_money(meta2["profit"]) == Decimal("-50.00") and meta2["closing_stock"] == 0 and d_money(meta2["closing_cash"]) == Decimal("5250.00")
    results.append({"Test": "2. ROB Stock Depletion (10 kits)", "Status": "PASS" if pass2 else "FAIL", "Evidence": f"Sold={meta2['sold']}, Profit=${meta2['profit']}, Closing Stock={meta2['closing_stock']}, Cash=${meta2['closing_cash']}"})

    # Test 3: Precalculus Checks
    a0 = precalc_average_cost(0, 600, 65)
    a30 = precalc_average_cost(30, 600, 65)
    d4 = precalc_seasonal_demand(4, 40)
    d10 = precalc_seasonal_demand(10, 40)
    pass3 = (a0 is None) and abs(a30 - 85.0) < 1e-6 and abs(d4 - 48.0) < 1e-6 and abs(d10 - 32.0) < 1e-6
    results.append({"Test": "3. Precalculus Asymptotes & Seasonality", "Status": "PASS" if pass3 else "FAIL", "Evidence": f"A(0)={a0}, A(30)={a30:.2f}, D(4)={d4:.2f}, D(10)={d10:.2f}"})

    # Test 4: Zero Sales Test
    s_zero = build_initial_snapshot(team_id, "Advanced")
    ok4, _, s_zero = step_rob_month(s_zero, run_id="TEST-ZERO", sim_month="2027-01", requested_units=0)
    meta4 = [tx for tx in s_zero["ledger"] if tx["run_id"] == "TEST-ZERO" and tx["event_type"] == "REVENUE"][0]["meta"]
    pass4 = ok4 and meta4["sold"] == 0 and d_money(meta4["profit"]) == Decimal("-600.00")
    results.append({"Test": "4. Zero Sales & No Div-by-Zero", "Status": "PASS" if pass4 else "FAIL", "Evidence": f"Sold={meta4['sold']}, Profit=${meta4['profit']}"})

    # Test 5: Duplicate run_id & Duplicate Campaign Rejection
    ok5_dup, msg5_dup, _ = step_rob_month(s_zero, run_id="TEST-ZERO", sim_month="2027-01", requested_units=10)
    s_camp = build_initial_snapshot(team_id, "Advanced")
    _, _, s_camp = step_rob_month(s_camp, run_id="TEST-C1", sim_month="2027-01", requested_units=10, ad_cost=Decimal("100.00"), campaign_id="CAMP-01")
    ok5_camp, msg5_camp, _ = step_rob_month(s_camp, run_id="TEST-C2", sim_month="2027-02", requested_units=10, ad_cost=Decimal("100.00"), campaign_id="CAMP-01")
    pass5 = (not ok5_dup) and (not ok5_camp)
    results.append({"Test": "5. Duplicate run_id & Campaign Guard", "Status": "PASS" if pass5 else "FAIL", "Evidence": f"{msg5_dup} | {msg5_camp}"})

    # Test 6: Loan Received
    s_loan = build_initial_snapshot(team_id, "Advanced")
    ok6, _, s_loan = step_rob_month(s_loan, run_id="TEST-LOAN", sim_month="2027-01", requested_units=0, loan_cash=Decimal("2000.00"))
    pass6 = ok6 and d_money(s_loan["balances"]["cash"]) == Decimal("6400.00") and d_money(s_loan["balances"]["debt_principal"]) == Decimal("2000.00")
    results.append({"Test": "6. Loan Proceeds (Cash/Debt vs Revenue)", "Status": "PASS" if pass6 else "FAIL", "Evidence": f"Cash=${s_loan['balances']['cash']}, Debt=${s_loan['balances']['debt_principal']}"})

    # Test 7: Stale Version & Wrong Team Rejection + Valid JSON Restore
    exported = json.dumps(s_zero)
    ok7_valid, _, restored = validate_and_import_snapshot(exported, s_zero)
    stale_obj = copy.deepcopy(s_zero)
    stale_obj["state_version"] = 0
    ok7_stale, msg7_stale, _ = validate_and_import_snapshot(json.dumps(stale_obj), s_zero)
    wrong_team_obj = copy.deepcopy(s_zero)
    wrong_team_obj["team_id"] = "OTHER-TEAM"
    ok7_team, msg7_team, _ = validate_and_import_snapshot(json.dumps(wrong_team_obj), s_zero)
    pass7 = ok7_valid and (not ok7_stale) and (not ok7_team) and restored["balances"] == s_zero["balances"]
    results.append({"Test": "7. JSON Save/Restore & Stale/Team Guard", "Status": "PASS" if pass7 else "FAIL", "Evidence": f"Valid={ok7_valid} | {msg7_stale} | {msg7_team}"})

    return results


# ==============================================================================
if __name__ == "__main__":
    import streamlit as st

    # 5. STREAMLIT USER INTERFACE (STAGE 1)
    # ==============================================================================

    st.set_page_config(page_title="Career Venture Lab | ROB-2 Precalculus", layout="wide")

    if "snapshot" not in st.session_state:
        st.session_state.snapshot = build_initial_snapshot()

    snap = st.session_state.snapshot
    bal = snap["balances"]
    params = snap["parameters"]
    comp_unit, noncomp_unit, var_per_unit, fixed_total = get_cost_totals(snap)
    derived_capacity = math.floor(float(params["staff_hours"]) / float(params["hours_per_unit"]))

    with st.sidebar:
        st.header("ROB-2 Control Panel")
        st.caption(f"**Course:** {snap['course']} | **Pathway:** {snap['pathway_id']}")
        st.caption(f"**State:** `{snap['snapshot_id']}` (v{snap['state_version']}) | **Date:** {snap['simulation_date']}")

        new_team = st.text_input("Team ID", value=snap["team_id"])
        if new_team != snap["team_id"]:
            snap["team_id"] = new_team

        level_choice = st.selectbox(
            "Challenge Level (Teacher Approved)",
            options=["Foundation", "Applied", "Advanced"],
            index=["Foundation", "Applied", "Advanced"].index(snap["selected_level"]),
            help="Changing level updates equations, tasks, visuals, and evidence requirements.",
        )
        if level_choice != snap["selected_level"]:
            snap["selected_level"] = level_choice
            for k in snap["level_by_skill"]:
                snap["level_by_skill"][k] = level_choice
            st.info(f"Updated active level to **{level_choice}** across Precalculus skills.")

        st.divider()
        st.subheader("Durable Save / Load (JSON)")
        st.download_button(
            label="Export Snapshot JSON",
            data=json.dumps(snap, indent=2),
            file_name=f"{snap['team_id']}_{snap['snapshot_id']}.json",
            mime="application/json",
            use_container_width=True,
        )
        uploaded_json = st.file_uploader("Restore Snapshot JSON", type=["json"])
        if uploaded_json is not None:
            if st.button("Validate & Import Snapshot", use_container_width=True):
                ok, msg, imported = validate_and_import_snapshot(uploaded_json.read().decode("utf-8"), snap)
                if ok and imported is not None:
                    st.session_state.snapshot = imported
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        if st.button("Reset to Post-Startup Opening State", use_container_width=True):
            st.session_state.snapshot = build_initial_snapshot(snap["team_id"], snap["selected_level"])
            st.warning("Reset simulation to post-startup baseline ($5,000 cash, 100 kits inventory).")
            st.rerun()

    st.title(f"Career Venture Lab: {BUSINESS_NAME} ({PATHWAY_ID})")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Spendable Cash", f"${d_money(bal['cash']):,.2f}")
    k2.metric("Component Stock", f"{bal['stock_units']} sets", f"${d_money(bal['inventory_value']):,.2f} value")
    k3.metric("Monthly Capacity", f"{derived_capacity} kits", f"{params['staff_hours']}h @ {params['hours_per_unit']}h/kit")
    k4.metric("Retained Earnings", f"${d_money(bal['retained_earnings']):,.2f}")
    k5.metric("Debt Principal", f"${d_money(bal['debt_principal']):,.2f}")

    tabs = st.tabs([
        "1. Overview & System Map",
        "2. Inputs, Funding & Simulation Step",
        "3. Precalculus Math & Levels",
        "4. Ledger & Fixture Tests",
        "5. Stage 2-4 Roadmap (Not Yet Built)",
    ])

    with tabs[0]:
        st.subheader("Startup Balance Sheet & ROB Accounting Rules")
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown(
                f"""
                **Opening Balance Reconciliation (Post-Startup):**
                - **Assets:** Cash `${d_money(bal['cash']):,.2f}` + Component Inventory `${d_money(bal['inventory_value']):,.2f}` ({bal['stock_units']} sets) + Equipment `${d_money(bal['equipment_assets_gross']):,.2f}` = **${d_money(bal['cash']) + d_money(bal['inventory_value']) + d_money(bal['equipment_assets_gross']):,.2f}**
                - **Liabilities & Equity:** Debt `${d_money(bal['debt_principal']):,.2f}` + Owner Contribution `${d_money(bal['owner_contribution']):,.2f}` + Retained Earnings `${d_money(bal['retained_earnings']):,.2f}` = **${d_money(bal['debt_principal']) + d_money(bal['owner_contribution']) + d_money(bal['retained_earnings']):,.2f}**
                - **Excluded at Baseline:** Borrowing/interest, refunds, depreciation, and sales tax are disabled unless explicitly entered.
                """
            )
        with c_right:
            st.info(
                "**Critical Robotics (ROB) Rules:**\n"
                "1. **Attempted vs. Sold:** Components ($30/kit) and noncomponent variable costs ($35/kit) are consumed on every **attempted** build (`min(requested, capacity, stock)`), including failed builds.\n"
                "2. **Cash vs. Profit:** Consuming your 100 starting sets lowers profit by $30/kit, while cash only leaves when purchasing restock sets.\n"
                "3. **Required Disruption Scenario:** Supplier increases component cost by 15% ($30 -> $34.50) and delays delivery 1 week."
            )

        st.subheader("System Map & Human-Approval Feedback Loop")
        st.markdown(
            """
            ```
            [Inputs & Assumptions (Student)] ---> [Precalculus Demand & Cost Engine (Deterministic)]
                           ^                                              |
                           |                                              v
            [Decision Memo & Approval (Student)] <--- [Operations & Finance Ledger (State vN)]
                           ^                                              |
                           |                                              v
            [Independent Reviewer (P4)] <------- [AI Specialists: Finance P1, Ops P2, Mkt P3 (Stage 2)]
            ```
            *Feedback Loop:* Campaign (`campaign_id`) -> Requested Demand (`q(p)` or `D(t)`) -> Capacity & Stock Cap (`attempted`) -> Quality (`defect_rate` -> `sold`) -> Cash & Stock Cover -> Next Period Strategy.
            """
        )

    with tabs[1]:
        st.subheader("Editable Operating Parameters & Cost Lines")
        col_p, col_c = st.columns(2)

        with col_p:
            st.markdown("**Core Parameters (Treat changes as scenario until approved)**")
            new_price = st.number_input("Base Price p0 ($/kit)", min_value=1.0, value=float(params["base_price"]), step=5.0)
            new_d0 = st.number_input("Baseline Demand D0 (kits/month)", min_value=0, value=int(params["D0"]), step=1)
            new_hours = st.number_input("Staff Hours / Month", min_value=0.0, value=float(params["staff_hours"]), step=3.0)
            new_hpu = st.number_input("Hours per Unit", min_value=0.1, value=float(params["hours_per_unit"]), step=0.5)
            new_defect = st.slider("Defect Rate (0.00 to 1.00)", min_value=0.0, max_value=1.0, value=float(params["defect_rate"]), step=0.05)

            if st.button("Apply Parameter Updates to Active State"):
                params["base_price"] = str(d_money(new_price))
                params["D0"] = int(new_d0)
                params["staff_hours"] = float(new_hours)
                params["hours_per_unit"] = float(new_hpu)
                params["defect_rate"] = float(new_defect)
                snap["capacity"]["staff_hours"] = float(new_hours)
                snap["capacity"]["hours_per_unit"] = float(new_hpu)
                snap["capacity"]["derived_capacity"] = math.floor(new_hours / new_hpu)
                st.success("Parameters updated. Advance a simulation month below to record transactions.")
                st.rerun()

        with col_c:
            st.markdown("**Itemized Variable & Fixed Cost Schedule**")
            cost_df = pd.DataFrame(snap["cost_lines"])
            edited_costs = st.data_editor(
                cost_df[["id", "name", "kind", "amount", "unit", "is_component"]],
                disabled=["id", "name", "kind", "unit", "is_component"],
                use_container_width=True,
                hide_index=True,
            )
            if st.button("Save Cost Line Edits"):
                for i, row in edited_costs.iterrows():
                    snap["cost_lines"][i]["amount"] = str(d_money(row["amount"]))
                    if snap["cost_lines"][i].get("is_component"):
                        params["component_unit_cost"] = str(d_money(row["amount"]))
                st.success("Cost schedule saved.")
                st.rerun()
            st.caption(f"Current Totals: Component `${comp_unit}/attempted` + Noncomponent `${noncomp_unit}/attempted` = **${var_per_unit}/attempted** | Fixed = **${fixed_total}/month**")

        st.divider()
        st.subheader("Execute Approved Monthly Operating Cycle (Normal Mode)")
        with st.form("run_month_form"):
            fc1, fc2, fc3, fc4 = st.columns(4)
            sim_month = fc1.text_input("Simulation Month (YYYY-MM)", value="2027-01")
            run_id_in = fc2.text_input("Unique Run ID", value=f"RUN-{snap['state_version']:03d}")
            req_units_in = fc3.number_input("Requested Kits", min_value=0, value=int(params["D0"]), step=1)
            restock_in = fc4.number_input("Restock Component Sets", min_value=0, value=0, step=5)

            fc5, fc6, fc7, fc8 = st.columns(4)
            ad_cost_in = fc5.number_input("Approved Campaign Cost ($)", min_value=0.0, value=0.0, step=25.0)
            camp_id_in = fc6.text_input("Campaign ID (if ad > 0)", value="")
            loan_in = fc7.number_input("New Loan Proceeds ($)", min_value=0.0, value=0.0, step=500.0)
            capex_in = fc8.number_input("Equipment CapEx ($)", min_value=0.0, value=0.0, step=100.0)

            submitted = st.form_submit_button("Approve & Advance Simulation One Month")
            if submitted:
                ok, msg, updated = step_rob_month(
                    snap,
                    run_id=run_id_in.strip(),
                    sim_month=sim_month.strip(),
                    requested_units=int(req_units_in),
                    restock_units=int(restock_in),
                    ad_cost=d_money(ad_cost_in),
                    campaign_id=camp_id_in.strip() or None,
                    loan_cash=d_money(loan_in),
                    additional_capex=d_money(capex_in),
                    mode_label="NORMAL",
                )
                if ok:
                    st.session_state.snapshot = updated
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with tabs[2]:
        lvl = snap["selected_level"]
        p0_val = float(params["base_price"])
        d0_val = float(params["D0"])
        v_val = float(var_per_unit)
        f_val = float(fixed_total)
        cap_val = derived_capacity

        st.subheader(f"Precalculus Analysis Panel — Level: {lvl}")
        st.markdown(f"**Course:** Precalculus | **Pathway:** ROB-2 | **Approved Skills:** {', '.join(snap['teacher_approved_skills'])}")

        if lvl == "Foundation":
            st.markdown(
                rf"""
                **Skill:** Rational Average Cost Function & Asymptotes  
                **Equations:** $C(s) = {f_val:.0f} + {v_val:.2f}s$ and $A(s) = \frac{{C(s)}}{{s}} = \frac{{{f_val:.0f}}}{{s}} + {v_val:.2f}$  
                **Practical Domain:** $0 < s \le {cap_val}$ completed kits/month (at $s = 0$, $A(0)$ is **undefined**).  
                **Asymptotes:** Vertical asymptote at $s = 0$ (fixed cost spread over near-zero kits); horizontal asymptote at $y = {v_val:.2f}$ $/kit (minimum unit variable cost).
                """
            )
            s_grid = np.linspace(1, max(cap_val, 30), 60)
            a_grid = [precalc_average_cost(s, f_val, v_val) for s in s_grid]

            fig_f = go.Figure()
            fig_f.add_trace(go.Scatter(x=s_grid, y=a_grid, mode="lines+markers", name="Average Cost A(s) ($/kit)"))
            fig_f.add_hline(y=v_val, line_dash="dash", annotation_text=f"Horizontal Asymptote y = ${v_val:.2f}/kit")
            fig_f.add_vline(x=cap_val, line_dash="dot", annotation_text=f"Capacity Limit s = {cap_val}")
            fig_f.update_layout(
                title=f"ROB-2 Average Cost A(s) | {snap['snapshot_id']} (v{snap['state_version']}) | Forecast/Model",
                xaxis_title="Completed Kits s (units/month)",
                yaxis_title="Average Cost A(s) ($/kit)",
            )
            st.plotly_chart(fig_f, use_container_width=True)
            st.info(f"**Check:** $C({cap_val}) = \\${f_val + v_val * cap_val:,.2f}$ total monthly cost, whereas $A({cap_val}) = \\${precalc_average_cost(cap_val, f_val, v_val):,.2f}$ per kit. Why is $s = 0$ excluded from $A(s)$?")

        elif lvl == "Applied":
            breakpoint_p = p0_val * (2.0 - cap_val / d0_val) if d0_val > 0 else 0.0
            st.markdown(
                rf"""
                **Skill:** Function Composition & Piecewise Constrained Profit  
                **Equations:**  
                - Demand: $q(p) = \max\left(0,\; {2*d0_val:.0f} - \frac{{{d0_val:.0f}}}{{{p0_val:.0f}}}p\right)$ on $0 \le p \le {2*p0_val:.0f}$  
                - Constrained Sales: $s(p) = \min({cap_val},\; q(p))$ (capacity breakpoint at $p = \${breakpoint_p:.2f}$)  
                - Composed Revenue & Profit: $R(p) = p \cdot s(p)$, $C(s(p)) = {f_val:.0f} + {v_val:.2f}s(p)$, $P(p) = R(p) - C(s(p))$  
                **Note:** Continuous curves show real-valued analysis; actual ledger transactions use integer units.
                """
            )
            p_grid = np.linspace(0, 2.0 * p0_val, 81)
            q_grid = [precalc_demand_from_price(p, d0_val, p0_val) for p in p_grid]
            s_grid = [min(float(cap_val), q) for q in q_grid]
            r_grid = [p * s for p, s in zip(p_grid, s_grid)]
            c_grid = [f_val + v_val * s for s in s_grid]
            prof_grid = [r - c for r, c in zip(r_grid, c_grid)]

            fig_a = go.Figure()
            fig_a.add_trace(go.Scatter(x=p_grid, y=r_grid, mode="lines", name="Revenue R(p) ($)"))
            fig_a.add_trace(go.Scatter(x=p_grid, y=c_grid, mode="lines", name="Cost C(s(p)) ($)", line=dict(dash="dash")))
            fig_a.add_trace(go.Scatter(x=p_grid, y=prof_grid, mode="lines", name="Profit P(p) ($)", line=dict(width=3)))
            fig_a.add_hline(y=0, line_color="gray", annotation_text="Zero Profit Line ($0)")
            if 0 <= breakpoint_p <= 2.0 * p0_val:
                fig_a.add_vline(x=breakpoint_p, line_dash="dot", annotation_text=f"Capacity Breakpoint p = ${breakpoint_p:.2f}")
            fig_a.update_layout(
                title=f"ROB-2 Composed Price-to-Profit Model | {snap['snapshot_id']} (v{snap['state_version']})",
                xaxis_title="Kit Price p ($/kit)",
                yaxis_title="Monthly Dollars ($)",
            )
            st.plotly_chart(fig_a, use_container_width=True)

            io_df = pd.DataFrame({
                "Price p ($)": [80, 100, 120, 150, 180, 210],
                "Demand q(p)": [round(precalc_demand_from_price(p, d0_val, p0_val), 2) for p in [80, 100, 120, 150, 180, 210]],
                "Constrained s(p)": [round(min(float(cap_val), precalc_demand_from_price(p, d0_val, p0_val)), 2) for p in [80, 100, 120, 150, 180, 210]],
                "Profit P(p) ($)": [round(p * min(float(cap_val), precalc_demand_from_price(p, d0_val, p0_val)) - (f_val + v_val * min(float(cap_val), precalc_demand_from_price(p, d0_val, p0_val))), 2) for p in [80, 100, 120, 150, 180, 210]],
            })
            st.dataframe(io_df, use_container_width=True, hide_index=True)

        else:  # Advanced
            st.markdown(
                """
                **Skill (Advanced):** Periodic Seasonality OR Exponential Growth Under Capacity & Cost Disruption  
                *Select ONE extension below (per Precalculus adapter rules, only one extension is active at a time).*
                """
            )
            ext_choice = st.radio(
                "Select Active Precalculus Extension (Teacher-Unlocked)",
                options=["Seasonal Trigonometric Model (Trigonometry)", "Exponential Growth Target (Exponentials/Logarithms)"],
                horizontal=True,
            )
            disruption_on = st.checkbox("Simulate Required Disruption: Supplier +15% Component Cost ($30 -> $34.50/kit)")
            eff_v = v_val + (0.15 * float(comp_unit) if disruption_on else 0.0)

            months_t = list(range(1, 13))
            if ext_choice.startswith("Seasonal"):
                st.latex(r"D(t) = D_0 \left(1 + 0.20 \sin\left(\frac{2\pi(t - 1)}{12}\right)\right), \quad t \in \{1, \dots, 12\}")
                st.caption("Assumed fictional seasonality: period = 12 months, peak at t = 4 (1.20 * D0), minimum at t = 10 (0.80 * D0). Extrapolation beyond 12 months requires verified market data.")
                unclipped = [precalc_seasonal_demand(t, d0_val) for t in months_t]
            else:
                g_rate = st.slider("Assumed Monthly Demand Growth Rate r", min_value=0.01, max_value=0.15, value=0.05, step=0.01)
                st.latex(r"D(t) = D_0 (1 + r)^{t - 1}, \quad \text{Solve } t = 1 + \frac{\ln(D_{\text{target}} / D_0)}{\ln(1 + r)}")
                unclipped = [precalc_exp_growth_demand(t, d0_val, g_rate) for t in months_t]

            realized_s = [min(float(cap_val), d) for d in unclipped]
            unserved = [max(0.0, d - s) for d, s in zip(unclipped, realized_s)]
            monthly_profit = [p0_val * s - (f_val + eff_v * s) for s in realized_s]

            fig_adv = go.Figure()
            fig_adv.add_trace(go.Scatter(x=months_t, y=unclipped, mode="lines+markers", name="Unclipped Modeled Demand D(t)"))
            fig_adv.add_trace(go.Bar(x=months_t, y=realized_s, name="Capacity-Clipped Sales s(t)", opacity=0.75))
            fig_adv.add_hline(y=cap_val, line_dash="dash", annotation_text=f"Capacity Cap = {cap_val} kits/mo")
            fig_adv.update_layout(
                title=f"ROB-2 Advanced Demand vs. Capacity-Clipped Sales | {snap['snapshot_id']} (Assumed Model)",
                xaxis_title="Month Index t (1 = Jan)",
                yaxis_title="Robot Kits (units/month)",
            )
            st.plotly_chart(fig_adv, use_container_width=True)

            adv_df = pd.DataFrame({
                "Month t": months_t,
                "Unclipped D(t)": [round(x, 2) for x in unclipped],
                "Clipped Sales s(t)": [round(x, 2) for x in realized_s],
                "Lost Demand": [round(x, 2) for x in unserved],
                f"Projected Profit @ v=${eff_v:.2f} ($)": [round(x, 2) for x in monthly_profit],
            })
            st.dataframe(adv_df, use_container_width=True, hide_index=True)

            st.download_button(
                label="Export Advanced Model Table (CSV with Assumptions)",
                data=adv_df.to_csv(index=False),
                file_name=f"{snap['team_id']}_ROB2_Advanced_Model_v{snap['state_version']}.csv",
                mime="text/csv",
            )

    with tabs[3]:
        st.subheader("Dated Event Ledger (Single Source of Truth)")
        if snap["ledger"]:
            led_df = pd.DataFrame(snap["ledger"]).drop(columns=["meta"], errors="ignore")
            st.dataframe(led_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Export Ledger CSV",
                data=led_df.to_csv(index=False),
                file_name=f"{snap['team_id']}_ledger_v{snap['state_version']}.csv",
                mime="text/csv",
            )
        else:
            st.info("No transactions recorded yet. Run a month in Tab 2 or replay the sample fixture below.")

        st.divider()
        st.subheader("Fixture Replay (`sample_data/monthly_fixture.csv`) & Acceptance Checks")
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            st.markdown("**Supplied 3-Month ROB Fixture (`monthly_fixture.csv`)**")
            st.dataframe(pd.DataFrame(FIXTURE_ROWS), use_container_width=True, hide_index=True)
            if st.button("Reset to Opening State & Replay 3-Month Fixture"):
                s_rep = build_initial_snapshot(snap["team_id"], snap["selected_level"])
                for idx, r in enumerate(FIXTURE_ROWS, start=1):
                    _, _, s_rep = step_rob_month(
                        s_rep,
                        run_id=f"FIXTURE-2027-0{idx}",
                        sim_month=r["month"],
                        requested_units=r["requested"],
                        ad_cost=r["ad_cost"],
                        capacity_override=r["capacity_override"],
                        mode_label="FIXTURE_TEST",
                    )
                st.session_state.snapshot = s_rep
                st.warning("FIXTURE-TEST MODE ACTIVE: Capacity was overridden by monthly_fixture.csv. Reset before running normal mode.")
                st.rerun()

        with col_f2:
            st.markdown("**Automated Stage 1 Acceptance Suite**")
            if st.button("Run All 7 Automated Stage 1 Checks"):
                test_results = run_all_acceptance_tests(snap["team_id"])
                st.dataframe(pd.DataFrame(test_results), use_container_width=True, hide_index=True)

    with tabs[4]:
        st.warning("Stage 1 is active. Per handbook rules, Stage 2-4 modules unlock only after Stage 1 deterministic math and save/restore tests pass.")
        st.markdown(
            """
            - **Stage 2 (Next):** Departmental AI Tabs (Finance P1, Operations P2, Market/Marketing P3, Independent Reviewer P4), Reconciled Report Center (PDF/CSV), Decision Memos, and Costed Marketing Studio.
            - **Stage 3:** Frozen-Snapshot Practice Assessment Generator and Cross-Course Connections Panel (Sensor/Controller engineering model + defect safety analysis).
            - **Stage 4 (Optional):** Fictional Storefront (`DEMONSTRATION BUSINESS — NO REAL PURCHASES`).
            """
        )
