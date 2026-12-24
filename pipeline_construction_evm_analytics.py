"""StrataBIM Analytics — Gestão de Obras, EVM (PMBOK) & BIM 4D/5D.

Pipeline executivo de auditoria analítica (PEP 8) com NumPy/Pandas vetorizado,
Seaborn (300 DPI) e Plotly Dark interativo via CDN para 500 pacotes de obra
(STR-9001 a STR-9500) seguindo padrões PMI PMBOK (EVM: CPI/SPI), CBIC / Lean
Construction (Last Planner System), NR-18 e INCC.

Uso:
    $ python pipeline_construction_evm_analytics.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import seaborn as sns  # noqa: E402

# ---------------------------------------------------------------------------
# Constantes & Regras de Negócio (PMI PMBOK EVM · CBIC Lean · NR-18)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = BASE_DIR / "dataset_construcao_evm_stratabim.csv"
OUTPUT_DIR = BASE_DIR / "outputs_stratabim"

CPI_ELITE_TARGET: float = 1.00
CPI_CRITICAL_THRESHOLD: float = 0.88

SPI_ON_TIME_TARGET: float = 0.95
SPI_CRITICAL_THRESHOLD: float = 0.85

REWORK_LEAN_TARGET_PCT: float = 2.50
REWORK_CRITICAL_THRESHOLD_PCT: float = 5.00

NR18_HEALTHY_TARGET_SCORE: float = 90.0
NR18_CRITICAL_THRESHOLD_SCORE: float = 75.0

TIER_CPI_ELITE = "Orçamento Elite (>= 1,00)"
TIER_CPI_WARN = "Desvio Controlável (0,88–0,99)"
TIER_CPI_CRIT = "Estouro Crítico (< 0,88)"

TIER_SPI_ONTIME = "No Prazo (>= 0,95)"
TIER_SPI_WARN = "Atraso Moderado (0,85–0,94)"
TIER_SPI_CRIT = "Atraso Crítico (< 0,85)"

TIER_WS_LEAN = "Canteiro Enxuto (<= 2,5%)"
TIER_WS_WARN = "Desperdício Moderado (2,6%–5,0%)"
TIER_WS_CRIT = "Vazamento Severo (> 5,0%)"

TRUE_TOKENS = frozenset({"sim", "s", "true", "1", "yes"})
FALSE_TOKENS = frozenset({"nao", "não", "n", "false", "0", "no"})

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "site_id",
    "month",
    "typology",
    "region",
    "has_bim_lean",
    "planned_budget_brl",
    "cpi",
    "spi",
    "rework_waste_pct",
    "nr18_safety_score",
    "schedule_delay_days",
    "incc_deviation_pct",
    "cost_overrun_brl",
    "rework_waste_brl",
    "delay_penalty_brl",
    "total_overrun_loss_brl",
    "avoidable_loss_brl",
    "cpi_tier",
    "spi_tier",
    "waste_safety_tier",
)


@dataclass(frozen=True)
class PlanoObra40Config:
    """Parâmetros CAPEX para a simulação executiva do Plano Obra 4.0."""

    enable_bim_clash: bool = True
    enable_lean_lps: bool = True
    enable_procurement_iot: bool = True
    bim_clash_capex_brl: float = 52_000_000.0
    lean_lps_capex_brl: float = 36_000_000.0
    procurement_iot_capex_brl: float = 32_000_000.0


def parse_bool_flag(series: pd.Series) -> np.ndarray:
    """Converte com segurança flags Sim/Não, 0/1 ou bool para ndarray bool."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series.dtype):
        return series.to_numpy(dtype=float) != 0

    normalized = series.astype(str).str.strip().str.lower()
    invalid = sorted(set(normalized.unique()) - TRUE_TOKENS - FALSE_TOKENS)
    if invalid:
        bad = ", ".join(invalid)
        raise ValueError(f"Valores booleanos inválidos em flag: {bad}")
    return normalized.isin(TRUE_TOKENS).to_numpy(dtype=bool)


def classify_cpi_tier(cpi: float) -> str:
    """Regra 1: Classifica o Índice de Desempenho de Custo (CPI = EV / AC)."""
    if cpi >= CPI_ELITE_TARGET:
        return TIER_CPI_ELITE
    if cpi >= CPI_CRITICAL_THRESHOLD:
        return TIER_CPI_WARN
    return TIER_CPI_CRIT


def classify_spi_tier(spi: float) -> str:
    """Regra 2: Classifica o Índice de Desempenho de Prazo (SPI = EV / PV)."""
    if spi >= SPI_ON_TIME_TARGET:
        return TIER_SPI_ONTIME
    if spi >= SPI_CRITICAL_THRESHOLD:
        return TIER_SPI_WARN
    return TIER_SPI_CRIT


def classify_waste_safety_tier(rework_pct: float, nr18_score: float) -> str:
    """Regra 3: Classifica eficiência de canteiro (Retrabalho CBIC + NR-18)."""
    if (
        rework_pct > REWORK_CRITICAL_THRESHOLD_PCT
        or nr18_score < NR18_CRITICAL_THRESHOLD_SCORE
    ):
        return TIER_WS_CRIT
    if (
        rework_pct <= REWORK_LEAN_TARGET_PCT
        and nr18_score >= NR18_HEALTHY_TARGET_SCORE
    ):
        return TIER_WS_LEAN
    return TIER_WS_WARN


def classify_cpi_tiers(values: pd.Series | np.ndarray) -> np.ndarray:
    """Classificador vetorizado de CPI (PMI PMBOK)."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [arr >= CPI_ELITE_TARGET, arr >= CPI_CRITICAL_THRESHOLD],
        [TIER_CPI_ELITE, TIER_CPI_WARN],
        default=TIER_CPI_CRIT,
    )


def classify_spi_tiers(values: pd.Series | np.ndarray) -> np.ndarray:
    """Classificador vetorizado de SPI (PMI PMBOK)."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [arr >= SPI_ON_TIME_TARGET, arr >= SPI_CRITICAL_THRESHOLD],
        [TIER_SPI_ONTIME, TIER_SPI_WARN],
        default=TIER_SPI_CRIT,
    )


def classify_waste_safety_tiers(
    rework_pct: pd.Series | np.ndarray, nr18_score: pd.Series | np.ndarray
) -> np.ndarray:
    """Classificador vetorizado de Retrabalho CBIC e Segurança NR-18."""
    rew = np.asarray(rework_pct, dtype=float)
    nr = np.asarray(nr18_score, dtype=float)
    return np.select(
        [
            (rew > REWORK_CRITICAL_THRESHOLD_PCT)
            | (nr < NR18_CRITICAL_THRESHOLD_SCORE),
            (rew <= REWORK_LEAN_TARGET_PCT)
            & (nr >= NR18_HEALTHY_TARGET_SCORE),
        ],
        [TIER_WS_CRIT, TIER_WS_LEAN],
        default=TIER_WS_WARN,
    )


def _validate_schema(df: pd.DataFrame) -> None:
    """Valida se todas as 20 colunas canônicas estão presentes."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        cols_str = ", ".join(missing)
        raise ValueError(f"Colunas obrigatórias ausentes: {cols_str}")


def load_and_enrich_data(csv_path: Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Carrega CSV calibrado sem sobrescrevê-lo e aplica regras vetorizadas."""
    df = pd.read_csv(Path(csv_path))
    _validate_schema(df)

    has_bim = parse_bool_flag(df["has_bim_lean"])
    df["faixa_cpi"] = classify_cpi_tiers(df["cpi"])
    df["faixa_spi"] = classify_spi_tiers(df["spi"])
    df["faixa_eficiencia_nr18"] = classify_waste_safety_tiers(
        df["rework_waste_pct"], df["nr18_safety_score"]
    )
    df["modelo_gestao"] = np.where(
        has_bim,
        "BIM 4D/5D + Last Planner (Lean)",
        "CAD 2D + Planilhas Manuais",
    )
    return df


def compute_executive_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Calcula os KPIs executivos consolidados do baseline auditado."""
    _validate_schema(df)
    has_bim = parse_bool_flag(df["has_bim_lean"])
    total_loss = float(df["total_overrun_loss_brl"].sum())
    avoidable_loss = float(df["avoidable_loss_brl"].sum())

    return {
        "n_sites": int(len(df)),
        "planned_budget_brl": round(float(df["planned_budget_brl"].sum())),
        "total_loss_brl": round(total_loss),
        "avoidable_loss_brl": round(avoidable_loss),
        "avoidable_pct": round((avoidable_loss / total_loss) * 100.0, 1)
        if total_loss
        else 0.0,
        "cost_overrun_brl": round(float(df["cost_overrun_brl"].sum())),
        "rework_waste_brl": round(float(df["rework_waste_brl"].sum())),
        "delay_penalty_brl": round(float(df["delay_penalty_brl"].sum())),
        "mean_cpi": round(float(df["cpi"].mean()), 3),
        "cpi_critical_count": int((df["cpi"] < CPI_CRITICAL_THRESHOLD).sum()),
        "mean_spi": round(float(df["spi"].mean()), 3),
        "spi_critical_count": int((df["spi"] < SPI_CRITICAL_THRESHOLD).sum()),
        "mean_delay_days": round(float(df["schedule_delay_days"].mean()), 1),
        "mean_rework_pct": round(float(df["rework_waste_pct"].mean()), 2),
        "severe_waste_count": int(
            (df["waste_safety_tier"] == TIER_WS_CRIT).sum()
        ),
        "mean_nr18_score": round(float(df["nr18_safety_score"].mean()), 1),
        "bim_sites": int(has_bim.sum()),
        "bim_coverage_pct": round(float(has_bim.mean() * 100.0), 1),
    }


def _aggregate_overrun(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Agrega estouro evitável e participação Pareto por dimensão."""
    total_avoidable = float(df["avoidable_loss_brl"].sum())
    agg = (
        df.groupby(group_col, as_index=False)
        .agg(
            obras=("site_id", "count"),
            orcamento_brl=("planned_budget_brl", "sum"),
            estouro_evitavel_brl=("avoidable_loss_brl", "sum"),
            cpi_medio=("cpi", "mean"),
            spi_medio=("spi", "mean"),
            retrabalho_medio_pct=("rework_waste_pct", "mean"),
        )
        .sort_values("estouro_evitavel_brl", ascending=False)
        .reset_index(drop=True)
    )
    agg["share_pct"] = (
        (agg["estouro_evitavel_brl"] / total_avoidable) * 100.0
        if total_avoidable
        else 0.0
    )
    return agg


def responder_pergunta_1(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Q1: Concentração Pareto do estouro evitável por tipologia e região."""
    _validate_schema(df)
    return {
        "by_typology": _aggregate_overrun(df, "typology"),
        "by_region": _aggregate_overrun(df, "region"),
    }


def responder_pergunta_2(df: pd.DataFrame) -> Dict[str, float]:
    """Q2: Impacto causal de BIM 4D/5D + Last Planner System vs CAD 2D."""
    _validate_schema(df)
    has_bim = parse_bool_flag(df["has_bim_lean"])
    bim_df = df[has_bim]
    cad_df = df[~has_bim]

    bim_rework = float(bim_df["rework_waste_pct"].mean())
    cad_rework = float(cad_df["rework_waste_pct"].mean())
    bim_loss = float(bim_df["total_overrun_loss_brl"].mean())
    cad_loss = float(cad_df["total_overrun_loss_brl"].mean())

    return {
        "bim_sites": int(len(bim_df)),
        "cad_sites": int(len(cad_df)),
        "bim_cpi_mean": round(float(bim_df["cpi"].mean()), 3),
        "cad_cpi_mean": round(float(cad_df["cpi"].mean()), 3),
        "bim_spi_mean": round(float(bim_df["spi"].mean()), 3),
        "cad_spi_mean": round(float(cad_df["spi"].mean()), 3),
        "bim_rework_pct": round(bim_rework, 2),
        "cad_rework_pct": round(cad_rework, 2),
        "rework_multiplier": round(cad_rework / bim_rework, 1),
        "bim_avg_loss_brl": round(bim_loss),
        "cad_avg_loss_brl": round(cad_loss),
        "loss_multiplier": round(cad_loss / bim_loss, 1),
    }


def simulate_plano_obra_40(
    df: pd.DataFrame,
    config: PlanoObra40Config = PlanoObra40Config(),
) -> Dict[str, Any]:
    """Q3: Simulação vetorizada do Plano Obra 4.0 (CPI/SPI/Retrabalho)."""
    _validate_schema(df)

    cpi = df["cpi"].to_numpy(dtype=float).copy()
    spi = df["spi"].to_numpy(dtype=float).copy()
    rework = df["rework_waste_pct"].to_numpy(dtype=float).copy()
    nr18 = df["nr18_safety_score"].to_numpy(dtype=float).copy()
    cost_loss = df["cost_overrun_brl"].to_numpy(dtype=float).copy()
    rework_loss = df["rework_waste_brl"].to_numpy(dtype=float).copy()
    delay_loss = df["delay_penalty_brl"].to_numpy(dtype=float).copy()
    has_bim = parse_bool_flag(df["has_bim_lean"])
    typology = df["typology"].to_numpy()
    base_total = df["total_overrun_loss_brl"].to_numpy(dtype=float)
    base_avoidable = df["avoidable_loss_brl"].to_numpy(dtype=float)

    n_rows = len(df)
    m1 = np.zeros(n_rows, dtype=bool)
    m2 = np.zeros(n_rows, dtype=bool)
    m3 = np.zeros(n_rows, dtype=bool)

    if config.enable_bim_clash:
        m1 = (
            (~has_bim)
            | (cpi < CPI_ELITE_TARGET)
            | (rework > REWORK_LEAN_TARGET_PCT)
        )
        cpi = np.where(
            m1, np.minimum(1.14, cpi + np.maximum(0.0, 1.04 - cpi) * 0.56), cpi
        )
        spi = np.where(
            m1, np.minimum(1.08, spi + np.maximum(0.0, 0.98 - spi) * 0.34), spi
        )
        rework = np.where(
            m1,
            np.maximum(1.20, rework - np.maximum(0.0, rework - 1.80) * 0.62),
            rework,
        )
        nr18 = np.where(
            m1,
            np.minimum(98.5, nr18 + np.maximum(0.0, 95.0 - nr18) * 0.35),
            nr18,
        )
        cost_loss = np.where(m1, cost_loss * 0.46, cost_loss)
        rework_loss = np.where(m1, rework_loss * 0.28, rework_loss)
        delay_loss = np.where(m1, delay_loss * 0.72, delay_loss)

    if config.enable_lean_lps:
        m2 = (~has_bim) | (spi < SPI_ON_TIME_TARGET)
        spi = np.where(
            m2, np.minimum(1.09, spi + np.maximum(0.0, 1.01 - spi) * 0.68), spi
        )
        cpi = np.where(
            m2, np.minimum(1.14, cpi + np.maximum(0.0, 1.03 - cpi) * 0.32), cpi
        )
        rework = np.where(
            m2,
            np.maximum(1.10, rework - np.maximum(0.0, rework - 1.60) * 0.38),
            rework,
        )
        nr18 = np.where(
            m2,
            np.minimum(99.0, nr18 + np.maximum(0.0, 96.0 - nr18) * 0.52),
            nr18,
        )
        delay_loss = np.where(m2, delay_loss * 0.26, delay_loss)
        cost_loss = np.where(m2, cost_loss * 0.74, cost_loss)

    if config.enable_procurement_iot:
        is_top_typ = np.isin(
            typology,
            [
                "Infraestrutura Pesada & Obras Viárias",
                "Torres Residenciais Alto Padrão",
            ],
        )
        m3 = (
            (cpi < CPI_ELITE_TARGET)
            | (rework > REWORK_LEAN_TARGET_PCT)
            | is_top_typ
        )
        cpi = np.where(
            m3, np.minimum(1.15, cpi + np.maximum(0.0, 1.05 - cpi) * 0.54), cpi
        )
        spi = np.where(
            m3, np.minimum(1.09, spi + np.maximum(0.0, 1.00 - spi) * 0.32), spi
        )
        rework = np.where(
            m3,
            np.maximum(1.00, rework - np.maximum(0.0, rework - 1.40) * 0.54),
            rework,
        )
        cost_loss = np.where(m3, cost_loss * 0.42, cost_loss)
        rework_loss = np.where(m3, rework_loss * 0.44, rework_loss)
        delay_loss = np.where(m3, delay_loss * 0.78, delay_loss)

    proj_total = cost_loss + rework_loss + delay_loss
    safe_base = np.where(base_total > 0, base_total, 1.0)
    residual = np.where(
        base_total > 0,
        np.minimum(base_avoidable, base_avoidable * (proj_total / safe_base)),
        0.0,
    )

    total_capex = (
        (config.bim_clash_capex_brl if config.enable_bim_clash else 0.0)
        + (config.lean_lps_capex_brl if config.enable_lean_lps else 0.0)
        + (
            config.procurement_iot_capex_brl
            if config.enable_procurement_iot
            else 0.0
        )
    )
    baseline_avoidable = float(base_avoidable.sum())
    gross_savings = max(0.0, baseline_avoidable - float(residual.sum()))
    net_gain = gross_savings - total_capex

    return {
        "impacted_sites": int((m1 | m2 | m3).sum()),
        "projected_cpi": round(float(cpi.mean()), 3),
        "projected_spi": round(float(spi.mean()), 3),
        "projected_rework_pct": round(float(rework.mean()), 2),
        "projected_nr18_score": round(float(nr18.mean()), 1),
        "projected_critical_cpi_count": int(
            (cpi < CPI_CRITICAL_THRESHOLD).sum()
        ),
        "gross_annual_savings_brl": round(gross_savings),
        "total_capex_brl": round(total_capex),
        "net_annual_gain_brl": round(net_gain),
        "roi_multiple": round(
            gross_savings / total_capex if total_capex > 0 else 0.0, 2
        ),
        "payback_months": round(
            (total_capex / gross_savings) * 12.0 if gross_savings > 0 else 0.0,
            2,
        ),
    }


def generate_visualizations(
    df: pd.DataFrame, output_dir: Path = OUTPUT_DIR
) -> Tuple[Path, Path, Path]:
    """Gera 2 gráficos Seaborn (300 DPI) e matriz EVM Plotly Dark CDN."""
    _validate_schema(df)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df_plot = df.copy()
    if "modelo_gestao" not in df_plot.columns:
        df_plot["modelo_gestao"] = np.where(
            parse_bool_flag(df_plot["has_bim_lean"]),
            "BIM 4D/5D + Last Planner (Lean)",
            "CAD 2D + Planilhas Manuais",
        )

    # --- Q1: Pareto de Estouro Evitável por Tipologia (300 DPI) ---
    typ_summary = responder_pergunta_1(df_plot)["by_typology"].copy()
    typ_summary["estouro_mi"] = typ_summary["estouro_evitavel_brl"] / 1e6
    top2_share = float(typ_summary["share_pct"].iloc[:2].sum())
    top2_mi = float(typ_summary["estouro_mi"].iloc[:2].sum())

    q1_path = out / "01_pareto_estouro_tipologia_stratabim.png"
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=typ_summary,
        y="typology",
        x="estouro_mi",
        hue="typology",
        palette="YlOrBr_r",
        legend=False,
        ax=ax1,
    )
    max_val = float(typ_summary["estouro_mi"].max())
    ax1.set_xlim(0, max_val * 1.28)
    for idx, row in typ_summary.iterrows():
        ax1.text(
            row["estouro_mi"] + max_val * 0.015,
            idx,
            f"R$ {row['estouro_mi']:.1f}M ({row['share_pct']:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.set_title(
        "StrataBIM (Q1) — Estouro Evitável Anual por Tipologia de Obra "
        "(R$ Milhões)",
        fontsize=13,
        fontweight="bold",
        pad=24,
    )
    ax1.text(
        0.5,
        1.02,
        f"Pareto: Top 2 tipologias concentram {top2_share:.1f}% "
        f"(R$ {top2_mi:.1f}M) do estouro evitável",
        transform=ax1.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#475569",
    )
    ax1.set_xlabel("Estouro Evitável Anual (R$ Milhões)", fontsize=11)
    ax1.set_ylabel("")
    ax1.tick_params(axis="y", labelsize=10)
    sns.despine(ax=ax1, top=True, right=True)
    fig1.tight_layout()
    fig1.savefig(q1_path, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # --- Q2: Impacto Causal BIM 4D/5D + Lean vs CAD 2D (300 DPI) ---
    q2_stats = responder_pergunta_2(df_plot)
    pal_q2 = {
        "BIM 4D/5D + Last Planner (Lean)": "#10B981",
        "CAD 2D + Planilhas Manuais": "#E11D48",
    }
    order_q2 = [
        "BIM 4D/5D + Last Planner (Lean)",
        "CAD 2D + Planilhas Manuais",
    ]
    q2_path = out / "02_impacto_bim_lean_cpi_spi_stratabim.png"
    fig2, axes = plt.subplots(1, 2, figsize=(13.5, 6))
    fig2.suptitle(
        "StrataBIM (Q2) — Impacto Causal: BIM 4D/5D + Lean vs CAD 2D Manual",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig2.text(
        0.5,
        0.915,
        f"CPI: {q2_stats['bim_cpi_mean']:.3f} vs "
        f"{q2_stats['cad_cpi_mean']:.3f}  |  "
        f"SPI: {q2_stats['bim_spi_mean']:.3f} vs "
        f"{q2_stats['cad_spi_mean']:.3f}  |  "
        f"Perda média {q2_stats['loss_multiplier']:.1f}× menor com BIM/Lean",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )

    sns.boxplot(
        data=df_plot,
        x="modelo_gestao",
        y="cpi",
        hue="modelo_gestao",
        palette=pal_q2,
        legend=False,
        order=order_q2,
        ax=axes[0],
    )
    axes[0].axhline(CPI_ELITE_TARGET, ls="--", color="#0F172A", lw=1.4)
    axes[0].text(
        0.98,
        CPI_ELITE_TARGET + 0.012,
        f"Meta CPI >= {CPI_ELITE_TARGET:.2f}",
        transform=axes[0].get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=9,
        color="#0F172A",
        bbox={
            "boxstyle": "round,pad=0.2",
            "fc": "white",
            "ec": "none",
            "alpha": 0.90,
        },
    )
    axes[0].set_title("CPI — Desempenho de Custo (EV / AC)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("CPI")

    sns.boxplot(
        data=df_plot,
        x="modelo_gestao",
        y="spi",
        hue="modelo_gestao",
        palette=pal_q2,
        legend=False,
        order=order_q2,
        ax=axes[1],
    )
    axes[1].axhline(SPI_ON_TIME_TARGET, ls="--", color="#0F172A", lw=1.4)
    axes[1].text(
        0.98,
        SPI_ON_TIME_TARGET + 0.012,
        f"Meta SPI >= {SPI_ON_TIME_TARGET:.2f}",
        transform=axes[1].get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=9,
        color="#0F172A",
        bbox={
            "boxstyle": "round,pad=0.2",
            "fc": "white",
            "ec": "none",
            "alpha": 0.90,
        },
    )
    axes[1].set_title("SPI — Desempenho de Prazo (EV / PV)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("SPI")

    for ax in axes:
        ax.tick_params(axis="x", labelsize=9.5)
        sns.despine(ax=ax, top=True, right=True)
    fig2.tight_layout(rect=[0, 0, 1, 0.89])
    fig2.savefig(q2_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # --- Q3: Matriz Interativa EVM (Plotly Dark + CDN) ---
    q3_path = out / "03_matriz_evm_interativa_stratabim.html"
    fig_plotly = px.scatter(
        df_plot,
        x="cpi",
        y="spi",
        size="planned_budget_brl",
        color="modelo_gestao",
        hover_name="site_id",
        hover_data={
            "typology": True,
            "region": True,
            "rework_waste_pct": ":.2f",
            "nr18_safety_score": ":.1f",
            "avoidable_loss_brl": ":,.0f",
        },
        color_discrete_map=pal_q2,
        template="plotly_dark",
        title="StrataBIM — Mapa Interativo EVM (CPI × SPI) por Obra Auditada",
        labels={
            "cpi": "CPI — Desempenho de Custo (EV / AC)",
            "spi": "SPI — Desempenho de Prazo (EV / PV)",
            "modelo_gestao": "Modelo de Gestão",
            "planned_budget_brl": "Orçamento Planejado (R$)",
        },
    )
    fig_plotly.add_vline(
        x=CPI_ELITE_TARGET,
        line_dash="dash",
        line_color="#10b981",
        annotation_text="Meta CPI >= 1,00",
        annotation_position="top left",
    )
    fig_plotly.add_hline(
        y=SPI_ON_TIME_TARGET,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Meta SPI >= 0,95",
        annotation_position="bottom right",
    )
    fig_plotly.update_layout(
        margin={"l": 60, "r": 40, "t": 70, "b": 60},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
    )
    fig_plotly.write_html(str(q3_path), include_plotlyjs="cdn")

    return q1_path, q2_path, q3_path


def _configure_stdout_utf8() -> None:
    """Garante saída UTF-8 segura em consoles Windows."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")


def run_pipeline(
    csv_path: Path = DEFAULT_CSV_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Executa o pipeline completo StrataBIM e imprime o sumário executivo."""
    _configure_stdout_utf8()

    df = load_and_enrich_data(csv_path=csv_path)
    kpis = compute_executive_kpis(df)
    q1 = responder_pergunta_1(df)
    q2 = responder_pergunta_2(df)
    sim = simulate_plano_obra_40(df, PlanoObra40Config())
    artifacts = generate_visualizations(df, output_dir=output_dir)

    by_typ = q1["by_typology"]
    by_reg = q1["by_region"]

    print("=" * 80)
    print(
        "STRATABIM ANALYTICS — GESTÃO DE OBRAS, EVM (PMBOK) & BIM 4D/5D"
    )
    print("=" * 80)
    print(
        f"Obras Auditadas:      {kpis['n_sites']} | "
        f"Orçamento: R$ {kpis['planned_budget_brl'] / 1e9:.2f} Bi | "
        f"BIM/Lean: {kpis['bim_sites']}/{kpis['n_sites']} "
        f"({kpis['bim_coverage_pct']:.1f}%)"
    )
    print(
        f"Perda / Evitável:     R$ {kpis['total_loss_brl'] / 1e6:,.2f}M / "
        f"R$ {kpis['avoidable_loss_brl'] / 1e6:,.2f}M "
        f"({kpis['avoidable_pct']:.1f}%)"
    )
    print(
        f"Baseline EVM:         CPI {kpis['mean_cpi']:.3f} "
        f"({kpis['cpi_critical_count']} crít.) | "
        f"SPI {kpis['mean_spi']:.3f} ({kpis['spi_critical_count']} crít.) | "
        f"Retrabalho {kpis['mean_rework_pct']:.2f}% | "
        f"NR-18 {kpis['mean_nr18_score']:.1f}"
    )
    print("-" * 80)
    print(
        f"Q1 Top 2 Tipologias:  {by_typ['share_pct'].iloc[:2].sum():.1f}% "
        f"(R$ {by_typ['estouro_evitavel_brl'].iloc[:2].sum() / 1e6:.2f}M)"
    )
    print(
        f"Q1 Top 2 Regionais:   {by_reg['share_pct'].iloc[:2].sum():.1f}% "
        f"(R$ {by_reg['estouro_evitavel_brl'].iloc[:2].sum() / 1e6:.2f}M)"
    )
    print(
        f"Q2 BIM vs CAD:        CPI {q2['bim_cpi_mean']:.3f} vs "
        f"{q2['cad_cpi_mean']:.3f} | "
        f"SPI {q2['bim_spi_mean']:.3f} vs {q2['cad_spi_mean']:.3f} | "
        f"Retrabalho {q2['rework_multiplier']:.1f}x | "
        f"Perda {q2['loss_multiplier']:.1f}x"
    )
    print("-" * 80)
    print(
        f"Q3 Plano Obra 4.0 ({sim['impacted_sites']} obras | "
        f"CAPEX R$ {sim['total_capex_brl'] / 1e6:.1f}M):"
    )
    print(
        f"   CPI {sim['projected_cpi']:.3f} | "
        f"SPI {sim['projected_spi']:.3f} | "
        f"Retrabalho {sim['projected_rework_pct']:.2f}% | "
        f"NR-18 {sim['projected_nr18_score']:.1f} | "
        f"Críticos CPI: {sim['projected_critical_cpi_count']}"
    )
    print(
        f"   Economia R$ {sim['gross_annual_savings_brl'] / 1e6:.2f}M | "
        f"Líquido R$ {sim['net_annual_gain_brl'] / 1e6:.2f}M | "
        f"ROI {sim['roi_multiple']:.2f}x | "
        f"Payback {sim['payback_months']:.2f}m"
    )
    print("-" * 80)
    print("Artefatos: " + " | ".join(path.name for path in artifacts))
    print("=" * 80)

    return {
        "kpis": kpis,
        "q1": q1,
        "q2": q2,
        "sim": sim,
        "artifacts": artifacts,
    }


if __name__ == "__main__":
    run_pipeline()
