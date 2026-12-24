"""Testes unitários e de integridade analítica do StrataBIM Analytics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline_construction_evm_analytics import (
    DEFAULT_CSV_PATH,
    REQUIRED_COLUMNS,
    PlanoObra40Config,
    classify_cpi_tiers,
    classify_spi_tiers,
    classify_waste_safety_tiers,
    compute_executive_kpis,
    generate_visualizations,
    load_and_enrich_data,
    parse_bool_flag,
    responder_pergunta_1,
    responder_pergunta_2,
    simulate_plano_obra_40,
)


@pytest.fixture(scope="module")
def calibrated_df() -> pd.DataFrame:
    """Carrega uma única vez a base calibrada de 500 pacotes de obra."""
    return load_and_enrich_data(DEFAULT_CSV_PATH)


def test_load_calibrated_csv_schema_and_integrity(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida contagem, 20 colunas canônicas, nulos e chave única."""
    assert len(calibrated_df) == 500
    for col in REQUIRED_COLUMNS:
        assert col in calibrated_df.columns
    assert int(calibrated_df[list(REQUIRED_COLUMNS)].isna().sum().sum()) == 0
    assert calibrated_df["site_id"].nunique() == 500


def test_parse_bool_flag_handles_sim_nao_int_and_bool() -> None:
    """Valida conversão segura de Sim/Não, 0/1, bool e erro em inválido."""
    assert parse_bool_flag(pd.Series(["Sim", "Nao", "Não"])).tolist() == [
        True,
        False,
        False,
    ]
    assert parse_bool_flag(pd.Series([1, 0, 1])).tolist() == [
        True,
        False,
        True,
    ]
    assert parse_bool_flag(pd.Series([True, False])).tolist() == [True, False]
    with pytest.raises(ValueError, match="inválidos"):
        parse_bool_flag(pd.Series(["talvez"]))


def test_mathematical_overrun_loss_identity(
    calibrated_df: pd.DataFrame,
) -> None:
    """Garante identidade exata entre perda total e soma dos 3 vetores."""
    components = (
        calibrated_df["cost_overrun_brl"]
        + calibrated_df["rework_waste_brl"]
        + calibrated_df["delay_penalty_brl"]
    )
    max_diff = float(
        (calibrated_df["total_overrun_loss_brl"] - components).abs().max()
    )
    assert max_diff == 0.0


def test_tier_classifications_match_csv(calibrated_df: pd.DataFrame) -> None:
    """Valida 100% de aderência dos classificadores vetorizados ao CSV."""
    cpi_ok = calibrated_df["cpi_tier"].to_numpy() == classify_cpi_tiers(
        calibrated_df["cpi"]
    )
    spi_ok = calibrated_df["spi_tier"].to_numpy() == classify_spi_tiers(
        calibrated_df["spi"]
    )
    ws_ok = (
        calibrated_df["waste_safety_tier"].to_numpy()
        == classify_waste_safety_tiers(
            calibrated_df["rework_waste_pct"],
            calibrated_df["nr18_safety_score"],
        )
    )
    assert bool(cpi_ok.all())
    assert bool(spi_ok.all())
    assert bool(ws_ok.all())


def test_executive_kpis_baseline_accuracy(calibrated_df: pd.DataFrame) -> None:
    """Confirma KPIs executivos do baseline auditado."""
    kpis = compute_executive_kpis(calibrated_df)
    assert kpis["planned_budget_brl"] / 1e9 == pytest.approx(10.99, abs=0.01)
    assert kpis["total_loss_brl"] / 1e6 == pytest.approx(1282.19, abs=0.1)
    assert kpis["avoidable_loss_brl"] / 1e6 == pytest.approx(1110.04, abs=0.1)
    assert kpis["avoidable_pct"] == pytest.approx(86.6, abs=0.1)
    assert kpis["mean_cpi"] == pytest.approx(0.915, abs=0.002)
    assert kpis["mean_spi"] == pytest.approx(0.877, abs=0.002)
    assert kpis["mean_rework_pct"] == pytest.approx(4.57, abs=0.01)
    assert kpis["mean_nr18_score"] == pytest.approx(82.2, abs=0.1)
    assert kpis["bim_coverage_pct"] == pytest.approx(44.4, abs=0.1)


def test_q1_pareto_concentration_typology_and_region(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida concentração Pareto nas Top 2 tipologias e Top 2 regionais."""
    q1 = responder_pergunta_1(calibrated_df)
    by_typ = q1["by_typology"]
    by_reg = q1["by_region"]

    assert by_typ["share_pct"].iloc[:2].sum() == pytest.approx(72.9, abs=0.2)
    assert "Infraestrutura Pesada" in str(by_typ["typology"].iloc[0])
    assert "Torres Residenciais" in str(by_typ["typology"].iloc[1])

    assert by_reg["share_pct"].iloc[:2].sum() == pytest.approx(55.7, abs=0.2)
    assert "Grande São Paulo" in str(by_reg["region"].iloc[0])
    assert "Rio de Janeiro" in str(by_reg["region"].iloc[1])


def test_q2_causal_bim_vs_cad_impact(calibrated_df: pd.DataFrame) -> None:
    """Valida impacto causal de BIM 4D/5D + Lean vs CAD 2D manual."""
    q2 = responder_pergunta_2(calibrated_df)
    assert q2["bim_cpi_mean"] == pytest.approx(1.061, abs=0.002)
    assert q2["cad_cpi_mean"] == pytest.approx(0.798, abs=0.002)
    assert q2["bim_spi_mean"] == pytest.approx(1.006, abs=0.002)
    assert q2["cad_spi_mean"] == pytest.approx(0.774, abs=0.002)
    assert q2["rework_multiplier"] == pytest.approx(3.6, abs=0.1)
    assert q2["loss_multiplier"] == pytest.approx(44.8, abs=0.2)


def test_q3_vectorized_plano_obra_40_targets_and_roi(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida metas EVM/NR-18, CAPEX e payback do Plano Obra 4.0."""
    sim = simulate_plano_obra_40(calibrated_df, PlanoObra40Config())
    assert sim["impacted_sites"] == 368
    assert sim["total_capex_brl"] == 120_000_000
    assert sim["projected_cpi"] >= 1.00
    assert sim["projected_cpi"] == pytest.approx(1.035, abs=0.002)
    assert sim["projected_spi"] >= 0.95
    assert sim["projected_spi"] == pytest.approx(0.988, abs=0.002)
    assert sim["projected_rework_pct"] == pytest.approx(1.94, abs=0.02)
    assert sim["projected_nr18_score"] == pytest.approx(91.1, abs=0.2)
    assert sim["projected_critical_cpi_count"] == 0
    assert sim["gross_annual_savings_brl"] / 1e6 == pytest.approx(
        955.16, abs=0.5
    )
    assert sim["roi_multiple"] == pytest.approx(7.96, abs=0.05)
    assert sim["payback_months"] == pytest.approx(1.51, abs=0.05)


def test_simulation_handles_sim_nao_bool_and_int_safely(
    calibrated_df: pd.DataFrame,
) -> None:
    """Garante paridade entre has_bim_lean Sim/Nao, bool e int64."""
    bim_bool = parse_bool_flag(calibrated_df["has_bim_lean"])
    df_str = calibrated_df.copy()
    df_bool = calibrated_df.copy()
    df_int = calibrated_df.copy()
    df_bool["has_bim_lean"] = bim_bool
    df_int["has_bim_lean"] = bim_bool.astype(np.int64)

    cfg = PlanoObra40Config()
    res_str = simulate_plano_obra_40(df_str, cfg)
    assert res_str == simulate_plano_obra_40(df_bool, cfg)
    assert res_str == simulate_plano_obra_40(df_int, cfg)


def test_generate_visualizations_creates_pngs_and_cdn_html(
    calibrated_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Confirma geração dos 2 PNGs 300 DPI e HTML Plotly CDN em tmp_path."""
    q1_path, q2_path, q3_path = generate_visualizations(
        calibrated_df, output_dir=tmp_path
    )
    assert q1_path.exists() and q1_path.stat().st_size > 1_000
    assert q2_path.exists() and q2_path.stat().st_size > 1_000
    assert q3_path.exists() and q3_path.stat().st_size > 1_000
    assert q3_path.stat().st_size < 300_000
    assert "cdn.plot.ly" in q3_path.read_text(encoding="utf-8")
