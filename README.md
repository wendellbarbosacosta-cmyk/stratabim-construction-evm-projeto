# StrataBIM Analytics — Inteligência de Obras, EVM (PMBOK) & BIM 4D/5D

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.1%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.13%2B-4C72B0?style=for-the-badge)](https://seaborn.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18%2B-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Frameworks](https://img.shields.io/badge/PMI%20PMBOK%20EVM-BIM%204D%2F5D%20%2B%20Lean-6366F1?style=for-the-badge)](#2-regras-de-negócio--kpis-principais-analisados)
[![PEP 8](https://img.shields.io/badge/PEP%208-Compliant-10B981?style=for-the-badge)](#auditoria-e-certificação-técnica)
[![Pytest](https://img.shields.io/badge/Pytest-10%2F10%20Passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_construction_evm_analytics.py)
[![CI Pipeline](https://github.com/wendellbarbosacosta-cmyk/stratabim-construction-evm-projeto/actions/workflows/ci.yml/badge.svg?style=for-the-badge)](https://github.com/wendellbarbosacosta-cmyk/stratabim-construction-evm-projeto/actions/workflows/ci.yml)

> **Segmento:** Construção Civil, Incorporação Imobiliária & Infraestrutura — Auditoria de **500 pacotes de obra (`STR-9001` a `STR-9500`)** totalizando **R$ 10,99 Bilhões em orçamento planejado**, quantificando estouros de custo vs. INCC, atrasos de cronograma, desperdício de canteiro e o ROI da digitalização com **BIM 4D/5D + Last Planner System (Lean Construction)**.

---

## 1. Contexto do Problema de Negócio

Grandes construtoras e incorporadoras brasileiras operam sob margens pressionadas pela inflação de insumos (**INCC**), baixa produtividade em canteiro, incompatibilidades entre projetos estruturais/MEP e multas contratuais por atraso na entrega (*habite-se* e marcos de infraestrutura).

Ao auditar **500 pacotes de obra** (`R$ 10,99 Bi` em orçamento base), a diretoria de engenharia identificou uma erosão financeira anual de **R$ 1,28 Bilhão** (`R$ 1.282,19 Mi`), dos quais **R$ 1,11 Bilhão (`86,6%`) são estouros e desperdícios totalmente evitáveis** distribuídos em 3 vetores críticos:

1. **Estouro Orçamentário Direto (Materiais & Mão de Obra vs. INCC):** `R$ 720,98 Mi` (`56,2%`)
2. **Retrabalho, Incompatibilidade de Projetos & Entulho:** `R$ 293,25 Mi` (`22,9%`)
3. **Multas Contratuais de Atraso & Juros de Obra:** `R$ 267,96 Mi` (`20,9%`)

---

## 2. Regras de Negócio & KPIs Principais Analisados

| Regra de Governança | Indicador / Benchmark | Faixa Elite / Meta | Faixa de Atenção | Alerta Crítico |
| :--- | :--- | :--- | :--- | :--- |
| **Regra 1 — Custo (EVM)** | **CPI** (*Earned Value / Actual Cost*) | `Orçamento Elite (>= 1,00)` | `Desvio Controlável (0,88–0,99)` | `Estouro Crítico (< 0,88)` |
| **Regra 2 — Prazo (EVM)** | **SPI** (*Earned Value / Planned Value*) | `No Prazo (>= 0,95)` | `Atraso Moderado (0,85–0,94)` | `Atraso Crítico (< 0,85)` |
| **Regra 3 — Canteiro & NR-18** | **Retrabalho & Segurança NR-18** | `Canteiro Enxuto (<= 2,5% e NR-18 >= 90)` | `Desperdício Moderado (2,6%–5,0%)` | `Vazamento Severo (> 5,0% ou NR-18 < 75)` |

### Panorama Baseline da Carteira (500 Obras Auditadas)
- **Orçamento Planejado Total:** `R$ 10,99 Bilhões` (`R$ 10.991.935.883`)
- **CPI Médio:** `0,915` *(Meta >= 1,00 — `278` obras em Estouro Crítico `< 0,88`)*
- **SPI Médio:** `0,877` *(Meta >= 0,95 — `262` obras em Atraso Crítico `< 0,85`, atraso médio de `31,1 dias`)*
- **Retrabalho & Desperdício:** `4,57%` *(Meta Lean <= 2,50% — `272` obras em Vazamento Severo)*
- **Score NR-18:** `82,2 pts` *(Meta >= 90,0 pts)*
- **Cobertura BIM 4D/5D + Lean:** `44,4%` (`222` obras vs. `278` obras em CAD 2D + Planilhas)
- **Estouro Evitável Total:** **`R$ 1.110,04 Mi`** (`86,6%` das perdas totais de `R$ 1.282,19 Mi`)

---

## 3. Principais Insights Visuais & Storytelling (Q1, Q2 e Q3)

### Q1 — Onde se concentra o estouro evitável anual (Pareto)?
- **Top 2 Tipologias:** **Infraestrutura Pesada & Obras Viárias** (`R$ 523,00 Mi` / `47,1%`) + **Torres Residenciais Alto Padrão** (`R$ 286,08 Mi` / `25,8%`) concentram **`72,9%` (`R$ 809,08 Mi`)** de todo o estouro evitável.
- **Top 2 Regionais:** **Grande São Paulo** (`R$ 325,73 Mi` / `29,3%`) + **Rio de Janeiro & Litoral** (`R$ 292,39 Mi` / `26,3%`) concentram **`55,7%` (`R$ 618,12 Mi`)**.

![Pareto de Estouro Evitável por Tipologia](outputs_stratabim/01_pareto_estouro_tipologia_stratabim.png)

### Q2 — Qual o impacto causal do BIM 4D/5D + Last Planner System?
- **BIM 4D/5D + Lean (`222` obras):** CPI médio **`1,061`**, SPI médio **`1,006`**, Retrabalho **`1,86%`** e perda média de **`R$ 101,2 mil/obra`**.
- **CAD 2D + Planilhas (`278` obras):** CPI médio **`0,798`**, SPI médio **`0,774`**, Retrabalho **`6,74%` (`3,6×` maior)** e perda média de **`R$ 4,53 Mi/obra` (`44,8×` maior)**.

![Impacto BIM 4D/5D + Lean em CPI e SPI](outputs_stratabim/02_impacto_bim_lean_cpi_spi_stratabim.png)

### Q3 — Plano Obra 4.0 (CAPEX `R$ 120,0 Mi` = `1,09%` do orçamento total)
- **368 obras impactadas** nas 3 alavancas integradas (**BIM Clash Detection**, **Lean Construction / LPS** e **Suprimentos IoT**):
- **CPI Projetado:** `0,915 -> 1,035` *(Meta CPI OK >= 1,00)*
- **SPI Projetado:** `0,877 -> 0,988` *(Meta SPI OK >= 0,95)*
- **Retrabalho Projetado:** `4,57% -> 1,94%` | **NR-18:** `82,2 -> 91,1 pts`
- **Obras em Estouro Crítico (`CPI < 0,88`):** `278 -> 0` (`-100%`)
- **Economia Bruta Anual:** `R$ 955,16 Mi` | **Ganho Líquido Ano 1:** `R$ 835,16 Mi` | **ROI:** `7,96×` | **Payback:** `1,51 meses`

Explorar matriz interativa EVM (Plotly Dark + CDN): [03_matriz_evm_interativa_stratabim.html](outputs_stratabim/03_matriz_evm_interativa_stratabim.html)

---

## 4. Como Executar Localmente

```bash
git clone https://github.com/wendellbarbosacosta-cmyk/stratabim-construction-evm-projeto.git
cd stratabim-construction-evm-projeto

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
# python -m venv .venv
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest -v
python pipeline_construction_evm_analytics.py
```

**Artefatos gerados em `outputs_stratabim/`:**
- `01_pareto_estouro_tipologia_stratabim.png` (Seaborn 300 DPI — Q1)
- `02_impacto_bim_lean_cpi_spi_stratabim.png` (Seaborn 300 DPI — Q2)
- `03_matriz_evm_interativa_stratabim.html` (Plotly Dark interativo via CDN — Q3)

**Base calibrada preservada na raiz:**
- `dataset_construcao_evm_stratabim.csv` (500 obras, 20 colunas, 0 nulos — nunca sobrescrita pelo pipeline)

---

## 5. Próximos Passos — Fase 2 do Projeto

1. **Previsão de Custo Final (EAC) via Machine Learning:** XGBoost/LightGBM integrando curvas S mensais e séries do INCC/SINAPI para antecipar desvios de CPI com 90 dias.
2. **Visão Computacional em Canteiro (Drones & LiDAR vs. BIM 4D):** Medição automática de avanço físico comparando nuvens de pontos 3D com o modelo BIM 4D.
3. **Integração ERP (Sienge / Totvs RM / SAP) em Tempo Real:** Pipeline dbt + Airflow disparando alertas sempre que uma obra cruzar `CPI < 0,92` ou `SPI < 0,90`.
4. **Hedge de Suprimentos com Monte Carlo:** Otimização de janelas de compra antecipada para aço, cimento e concreto usinado.

---

## Auditoria e Certificação Técnica

Auditoria técnica concluída em **24/12/2026** com as seguintes validações e melhorias aplicadas:
- **Alinhamento de schema canônico:** corrigidas 18 referências de colunas divergentes no script original em relação ao CSV calibrado (`dataset_construcao_evm_stratabim.csv`, 500 obras, 20 colunas, 0 nulos, identidade `total_overrun_loss_brl == cost_overrun_brl + rework_waste_brl + delay_penalty_brl` com erro máximo `0.0`).
- **Parser booleano seguro (`parse_bool_flag`):** `has_bim_lean` vem codificada como `"Sim"`/`"Nao"` no CSV — corrigido com `pd.api.types.is_numeric_dtype` (`StringDtype`-safe no Pandas 3 / Python 3.14) e mapeamento explícito, impedindo coerções errôneas (`bool("Nao") == True`).
- **Vetorização completa (NumPy/Pandas):** substituídos `.apply()`, `.apply(..., axis=1)` e `itertuples()` por classificadores vetorizados (`np.select`) e simulação vetorizada do Plano Obra 4.0; removidos dicionários mortos não utilizados.
- **Qualidade visual e CLI:** backend headless `matplotlib.use("Agg")`, proteção UTF-8 no `stdout`, adição do gráfico comparativo Q2 em 300 DPI (`CPI` e `SPI`), rótulos sem sobreposição e matriz EVM Plotly Dark leve via `include_plotlyjs="cdn"`.
- **Qualidade automatizada:** suíte com **10 testes unitários Pytest (10/10 aprovados)** cobrindo integridade de schema, identidades financeiras, parser booleano, classificadores de tier, Q1/Q2/Q3 e exportação visual, integrada ao **GitHub Actions CI**.

---

## Autor

**Wendell Barbosa Costa**  
Data Analyst  
GitHub: [@wendellbarbosacosta-cmyk](https://github.com/wendellbarbosacosta-cmyk)
