# Plano de Implementação: Grid Plots por Agente, Sharpe Scatter Colorido, Skill/Agente de Análise de Resultados e Auditoria de Código & Abordagens

- **Timestamp:** 20261121_202200_000
- **Objetivo:**
  1. Adicionar gráficos em grid (1 subplot por agente em uma única imagem) para séries temporais e métricas acumulativas em `src/plots/main.py`, mantendo os plots combinados.
  2. Colorir individualmente as linhas de iso-Sharpe em `sharpe_scatter.png`.
  3. Criar uma **Skill de IA + extrator compacto de métricas** para gerar automaticamente um relatório qualitativo e quantitativo (`analysis.md`) dentro da pasta do experimento, **sem nunca carregar os CSVs brutos completos no contexto**.
  4. Apresentar a auditoria completa de erros encontrados no código C++/Python e nas abordagens atuais, além de propor correções, novas baselines e novos modelos ML/RL para aprovação antes de editar o código.

---

## 1. User Review Required & Open Questions

> [!IMPORTANT]
> **Decisão 1 — Pasta de destino do relatório `.md`:**
> Pela regra do projeto em `AGENTS.md`, `_results/<timestamp>/` contém os CSVs brutos de saída do C++ (somente leitura) e `_plots/<timestamp>/` recebe os artefatos derivados em Python.
> - **Opção A (Recomendada):** Salvar em `_plots/<timestamp>/analysis.md` (junto aos gráficos e `metrics_summary.csv`).
> - **Opção B:** Salvar também ou exclusivamente em `_results/<timestamp>/analysis.md`.
> Confirme qual pasta prefere. 
> - PREFIRO A OPÇÃO A, SALVA EM _PLOTS

> [!IMPORTANT]
> **Decisão 2 — Escopo da execução após aprovação deste plano:**
> Este plano cobre:
> 1. Melhorias de plots (`src/plots/main.py`).
> 2. Nova Skill `.agents/skills/analyze-run-report/SKILL.md` (com extrator `analysis_metrics.json` em Python).
> 3. **Correção dos bugs críticos encontrados em C++** (Seção 4) e **implementação de novas abordagens/baselines** (Seção 5).
> Confirme se deseja executar tudo junto (Plots + Skill + Correções C++ + Novas Abordagens/Baselines + Re-run completo) ou em fases (ex.: primeiro Plots + Skill, depois Correções C++ + Novas Abordagens).
> - EXECUTE EM PARTES,  primeiro Plots + Skill, depois Correções C++ + Novas Abordagen

> [!NOTE]
> **Decisão 3 — Quais gráficos ganham versão Grid:**
> Aplicaremos grid por agente (`*_grid.png`) aos gráficos acumulativos / de séries temporais:
> - `equity_curve_grid.png`
> - `drawdown_grid.png`
> - `rolling_sharpe_grid.png`
> (Opcional: `return_distribution_grid.png` se quiser comparar histogramas individuais; `sharpe_scatter.png` não recebe grid, conforme solicitado.)
> - ADICIONE GRID NO RETURN DISTRIBUTION POR FAVOR

---

## 2. Proposed Changes — Parte 1: Melhorias nos Gráficos (`src/plots/main.py`)

### [MODIFY] `src/plots/main.py`

1. **Helper genérico `save_agent_grid(...)`**:
   - Calcula dinamicamente o layout `(ncols, nrows)` (ex.: `ncols = min(4, math.ceil(math.sqrt(n_agents)))`, `nrows = math.ceil(n_agents / ncols)`).
   - Cria figura única com `sharex=True` (e `sharey=True` opcional por tipo de gráfico para facilitar comparação visual entre agentes; em `equity_curve_grid.png`, escala log opcional ou `sharey=True` para evidenciar quem realmente descola).
   - Plota cada agente em seu próprio subplot com título individual (nome do agente + métrica-chave no subtítulo, ex. `CAGR` ou `MaxDD` ou `Sharpe`), cor da `PALETTE`, linha de referência (`STARTING_CASH` / `0.0`), e oculta eixos sobressalentes quando `nrows * ncols > n_agents`.
   - Gera em uma única imagem por métrica temporal/acumulativa:
     - `equity_curve_grid.png` (além de `equity_curve.png`)
     - `drawdown_grid.png` (além de `drawdown.png`)
     - `rolling_sharpe_grid.png` (além de `rolling_sharpe.png`)

2. **Linhas coloridas no `sharpe_scatter.png`**:
   - Substituir `color="gray"` por um mapa de cores distinto por linha de iso-Sharpe (ex.: `SHARPE_LINE_COLORS = {0.5: "#D55E00", 1.0: "#0072B2", 1.5: "#009E73"}` ou paleta dedicada com `linewidth=1.3`, `linestyle="--"`, `alpha=0.85` e legenda clara).
   - Garantir que os pontos dos agentes continuem legíveis com `zorder=5` e `adjustText`/offset simples para evitar sobreposição.

3. **Cálculo real de métricas faltantes + JSON compacto para análise de IA**:
   - Calcular `turnover` real a partir das colunas `percent_stock_*` (`0.5 * sum(|w_t - w_{t-1}|)`) em vez de `0.0` fixo.
   - Corrigir Sortino para usar downside deviation em torno de `0` (`sqrt(mean(min(r, 0)^2)) * sqrt(252)`).
   - Gerar `_plots/<run_id>/analysis_metrics.json` contendo apenas métricas agregadas (sem séries diárias nem CSV bruto):
     - Métricas globais por agente (`metrics_summary.csv` + HHI médio de concentração, peso máximo médio, frequência top-1 ativo, turnover diário médio e anualizado).
     - Breakdown por regime/ano (retorno anualizado, Sharpe e MaxDD por ano civil e por regimes bull/bear/alta volatilidade derivados da média equiponderada do universo).
     - Detalhes do pior drawdown de cada agente (início, fundo, recuperação ou aberto, duração em pregões).
     - Matriz de correlação de retornos diários entre agentes (para identificar estratégias redundantes vs. descorrelacionadas).
     - Resumo compacto de convergência de treinamento extraído do último valor de `policy_loss` / `value_loss` em `_logs/<run_id>.txt` (se existir).

---

## 3. Proposed Changes — Parte 2: Skill / Agente de IA para Análise de Resultados

### Por que Skill + Subagente + Script Determinístico?
- Um script Python puro gera textos engessados; por outro lado, passar CSVs de 5.800+ linhas × 20 colunas × 14 agentes (~1,6 milhão de células) para um LLM estoura o contexto e gera alucinações.
- A melhor arquitetura neste workspace é uma **Skill dedicada** (`.agents/skills/evaluate-experiment/SKILL.md`, invocável diretamente ou delegada a um subagente isolado com contexto limpo) acoplada ao extrator determinístico em `src/plots/main.py`:
  1. **Regra absoluta anti-CSV-bruto:** O agente/skill é explicitamente proibido de ler `_results/<timestamp>/*.csv` ou `_data/*.csv`. Ele consome **exclusivamente**:
     - `_plots/<timestamp>/metrics_summary.csv` (~15 linhas)
     - `_plots/<timestamp>/analysis_metrics.json` (resumo estruturado compacto)
     - `_agents_descriptions/*.md` (para cruzar desempenho empírico com arquitetura/premissas)
  2. **Saída padronizada (`_plots/<timestamp>/analysis.md`):**
     - Ranking geral (Retorno Ajustado ao Risco, Retorno Absoluto, Proteção contra Drawdown, Eficiência de Turnover).
     - Classificação explícita: **Melhores abordagens**, **Piores abordagens**, **Mais eficientes / menor risco** e **Anomalias ou suspeitas de colapso/bug** (ex.: concentração HHI ≈ 1.0 ou retornos artificialmente idênticos).
     - Análise individual por agente: **Qualidade geral**, **Pontos Fortes**, **Pontos Fracos**, **Comportamento por regime** e **Diagnóstico técnico** (ligando métricas ao mecanismo do modelo).
     - Recomendações acionáveis para a próxima iteração.

### [NEW] `.agents/skills/evaluate-experiment/SKILL.md`
- Define gatilho, restrições estritas (nunca ler CSVs brutos), passos de execução (rodar `.venv/bin/python src/plots/main.py <timestamp>` caso `analysis_metrics.json` não exista, ler apenas JSON/CSV de resumo + descrições, redigir `_plots/<timestamp>/analysis.md`).

### [MODIFY] `.agents/skills/analyze-run-results/SKILL.md`
- Referenciar `analysis_metrics.json` e a geração de `analysis.md` para manter os workflows alinhados.

---

## 4. Auditoria Completa de Código e Abordagens (Erros Encontrados)

Durante a inspeção dos arquivos em `src/` e dos outputs em `_results/20261119_224210_720/` e `_plots/20261119_224210_720/metrics_summary.csv`, foram identificados **erros críticos de implementação e modelagem**:

### A. Bugs Críticos no Ambiente e Simulador
1. **Teto absoluto de variação diária em dólar (`src/environment/portfolio.cpp:34`, `src/config.hpp:14`)**:
   - `if (std::abs(next_money - money) > Config::MAX_DAILY_VALUE_CHANGE) next_money = money;` com `MAX_DAILY_VALUE_CHANGE = 5000.0` e `STARTING_CASH = 10000.0`.
   - **Erro grave:** Quando o portfólio cresce acima de ~$100k–$500k (o que ocorre ao longo de 2003–2026), qualquer oscilação diária normal de 1%–5% ultrapassa $5.000 e é **zerada silenciosamente (`next_money = money`)**! Isso explica por que quase todas as 14 estratégias em `20261119_224210_720/metrics_summary.csv` apresentam volatilidade quase idêntica (~21%), drawdown quase idêntico (~-55%) e retorno total artificialmente comprimido entre 37x e 55x.
   - **Correção proposta:** Remover o clamp absoluto em dólar (ou substituir por sanity check percentual extremo apenas contra dados corrompidos, ex. retorno diário > 200% ou < -95%, logando aviso em vez de zerar silenciosamente).
2. **Ordem de reset no `experiment_runner.cpp:107-114`**:
   - Escreve `day_results[index].money` no CSV antes de checar `RESET_CASH_THRESHOLD` (`1e8`), gerando queda artificial de 99,99% no dia seguinte caso o threshold seja atingido.
3. **Ausência de custos de transação e slippage (`src/environment/portfolio.cpp`)**:
   - Rebalanceamento diário tem custo zero, favorecendo artificialmente estratégias de alto turnover (ex.: `best_performing`, `online_linear`, RL diário).
   - **Correção proposta:** Adicionar `Config::TRANSACTION_COST_BPS` (ex.: `0.0005` = 5 bps ou `0.0010` = 10 bps sobre o turnover unilateral `0.5 * sum(|w_target - w_drifted|)`), parametrizável em `Config`.

### B. Bugs Críticos de Matriz Transposta e Chave de Feature nos Agentes
4. **`MeanReversionAgent::act` (`src/agents/baseline_agents.cpp:141-167`) — Matriz Transposta**:
   - `close_prices` tem shape `[OBS_LEN=50][stock_count=18]` (`closes[dia][acao]`).
   - O código faz `for (i = 0..stock_count-1) { series = closes[i]; ... }` e compara `series.front()` (`AXIA3` no dia `i`) com `series.back()` (`WEGE3` no dia `i`)! Ignora os últimos 32 dias e compara preços entre **ações diferentes no mesmo dia**!
5. **`MinVarianceAgent::act` (`src/agents/baseline_agents.cpp:175-233`) — Matriz Transposta**:
   - Mesmo erro: `T = closes.front().size() - 1` (= 17 em vez de 49) e calcula `closes[i][t+1] / closes[i][t] - 1`, ou seja, "retornos" entre tickers adjacentes em ordem alfabética nos primeiros 18 dias! A matriz de covariância é completamente inválida.
6. **`A2CMatrixAgent`, `TD3MatrixAgent`, `PPOAttentionAgent`, `OnlineLinearAgent` — Todos os 4 têm o mesmo bug de Matriz Transposta (`extractClosesTensor` / `extractClosesMatrix`)**:
   - Em `a2c_agent.cpp:16-32`, `td3_agent.cpp:17-33`, `online_linear_agent.cpp:14-30`, `ppo_attention_agent.cpp:15-31`:
     `rows = stock_count (18)`, `cols = m.front().size() (18)`.
   - Todos os 4 agentes descartam os **32 dias mais recentes** (dias 18..49), leem apenas os 18 dias mais antigos (0..17) e normalizam cada dia pelo preço da primeira ação (`AXIA3`)! No `PPOAttentionAgent`, a atenção "cross-stock" na verdade faz atenção **cross-day** mapeando dia `0` → `AXIA3`, dia `1` → `BBDC3`, etc.
7. **`InverseVolatilityAgent` e `MomentumTopKAgent` (`src/agents/baseline_agents.cpp:72, 116`) — Chave de feature inexistente**:
   - Ambos chamam `requireMatrix(input, "price_matrix")`, mas `FeatureExtractor::extract` exporta `"close_prices"`. Se habilitados em `Config::ENABLED_AGENTS`, lançam `std::invalid_argument` e abortam a execução.

### C. Bugs Algorítmicos e de Modelagem nos Agentes Treináveis
8. **`OnlineLinearAgent::updatePolicy()` (`src/agents/online_linear_agent.cpp:104-109`) — Função objetivo quebrada**:
   - `loss = -(torch::log(probs + 1e-8).mean(-1) * rb).mean() - 0.01 * entropy;`
   - Tira a média de `log(probs)` igualmente sobre todas as ações (que é maximizada quando os pesos são uniformes `1/N`), sem ponderar pelos retornos de cada ativo nem usar uma política estocástica amostrada! Na prática não aprende alocação diferenciada por retorno.
   - **Correção:** Substituir por otimização diferenciável direta de retorno logarítmico do portfólio (ou Sharpe diferenciável) com base nos retornos realizados por ativo, ou REINFORCE válido com política estocástica.
9. **`A2CMatrixAgent` (`src/agents/a2c_agent.cpp:127-173`) — Colapso de política**:
   - Faz apenas **1 passo de gradiente por episódio de 756 dias** sem GAE e sem minibatches. No CSV `_results/20261119_224210_720/a2c_matrix.csv`, observa-se colapso imediato para **100% em `POMO4`** desde o primeiro dia de teste (`percent_stock_POMO4 = 100`).
10. **`TD3MatrixAgent` (`src/agents/td3_agent.cpp:180-239`) — Sub-treinamento severo**:
    - `updatePolicy()` só é chamado 1 vez por episódio (= 16 updates de crítico e 8 de ator por janela de 3 anos!). Além disso, falta clamping/normalização de estado por retorno temporal.
    - **Correção:** Executar múltiplas iterações de gradiente por episódio (ex.: `N_UPDATES = 64` ou por passo) quando `replay.size() >= batch_size`.
11. **`PPOAttentionAgent` (`src/agents/ppo_attention_agent.cpp:174-194`)**:
    - Sem bônus de entropia na loss (favorece colapso prematuro) e sem minibatches.
12. **`PPOAgent` (`src/agents/ppo_matrix_agent.cpp`) — Normalização não-estacionária e Pooling destrutivo**:
    - `makeState` faz z-score global de preços brutos sobre toda a matriz `[50, 18]`: ações com preço nominal alto (ex.: R$80) ficam sempre positivas e ações baratas (ex.: R$5) sempre negativas, independente da variação recente. O correto para séries de preços/volumes é normalizar **por coluna (cada ação)** por retorno acumulado `p_t / p_0 - 1` ou retornos logarítmicos diários.
    - Nos agentes convolucionais (`convolutional*`), `AdaptiveAvgPool2d({1, 1})` colapsa a dimensão espacial `[18, 18]` antes da cabeça linear `[128 -> 18]`, destruindo a identidade dos nós (ações) do grafo de correlação!
    - **Nota sobre `FeatureExtractor` (`src/features/feature_extractor.cpp:37-40`)**: Calcula diariamente 8 métricas de nó + 8 métricas de aresta (incluindo Floyd-Warshall $O(N^3)$ e edge betweenness $O(N^4)$) que **nenhum agente atual consome**.

---

## 5. Novas Abordagens e Baselines Propostas

### Novas Baselines Quantitativas (`src/agents/baseline_agents.*`)
1. **`buy_and_hold` (Passive Equal-Weight Drift)**:
   - Começa com peso `1/N` e **não rebalanceia** dentro da janela (pesos evoluem organicamente conforme os preços relativos). Serve como benchmark passivo de **turnover mínimo** para testar se o rebalanceamento diário do `same_percent` agrega valor líquido ou apenas gera custos.
2. **`risk_parity` (Equal Risk Contribution - ERC)**:
   - Calcula matriz de covariância regularizada sobre retornos diários `[OBS_LEN - 1]` e resolve numericamente (via Newton/coordinate descent projetado) os pesos tais que cada ativo contribua igualmente para a variância total ($w_i (\Sigma w)_i = \text{const}$). Corrige a superconcentração do `min_variance` e considera correlações ausentes no `inverse_volatility`.
3. **`sharpe_momentum` (Risk-Adjusted Cross-Sectional Momentum)**:
   - Ranqueia ações pelo Sharpe realizado na janela (`mean(r) / std(r)` nos últimos `OBS_LEN` dias), alocando proporcionalmente aos Top-K positivos ponderados por volatilidade inversa (evita que `momentum_top_k` escolha ações puramente de alto beta).
4. **`network_peripheral` (Low-Centrality Diversification)**:
   - Consome `price_node_features` já extraídas pelo `FeatureExtractor` (eigenvector centrality + weighted degree) e pondera inversamente à centralidade na rede de correlação (`w_i ∝ 1 / (centrality_i + eps)`), testando a hipótese de que ativos periféricos reduzem drawdown sistêmico em crises.

### Novas Abordagens ML / RL / Redes Complexas
1. **`ppo_graph_attention` (Graph Attention + Node Features PPO)**:
   - Consome sequência de retornos por ação + `price_node_features` + `volume_node_features` `[N, F]` e usa a matriz `price_network` como viés/máscara de atenção multi-head entre ações (preservando equivariância de nó — sem pooling destrutivo!).
2. **`direct_sharpe` (ou correção estrutural de `online_linear` para Otimização Diferenciável Direta)**:
   - Política linear/MLP que otimiza diretamente o **Sharpe Ratio diferenciável / Log-Wealth líquido de turnover** sobre a janela de treino em PyTorch usando os retornos realizados $r_{t+1}$, eliminando a alta variância de estimadores Policy Gradient.
3. **`ppo_dirichlet` (Política Dirichlet no Simplex)**:
   - Substitui `Normal(mean, std) + softmax` (que sofre de invariância aditiva nos logits e distorção jacobiana) por parâmetros de concentração $\alpha_\theta(s) = \text{softplus}(\text{logits}) + 1$, amostrando diretamente no simplex de portfólio com log-probabilidade e entropia analíticas da Dirichlet.

---

## 6. Verification Plan

### Testes Automatizados & Build
1. Compilar em Release após alterações C++:
   ```bash
   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
   ```
2. Verificar sintaxe e lint Python:
   ```bash
   .venv/bin/python -m py_compile src/plots/main.py
   .venv/bin/ruff check src/plots/main.py
   ```
3. Rodar pipeline completo (`./build/QuantSearch`) ou smoke test em janela reduzida, seguido de `.venv/bin/python src/plots/main.py <timestamp>` para validar:
   - Geração de `equity_curve_grid.png`, `drawdown_grid.png`, `rolling_sharpe_grid.png` e `sharpe_scatter.png` (linhas coloridas).
   - Geração de `metrics_summary.csv` (com `turnover` não-nulo) e `analysis_metrics.json`.
   - Execução da skill `evaluate-experiment` gerando `_plots/<timestamp>/analysis.md` sem ler CSVs brutos.
   - Verificação de que `mean_reversion`, `min_variance`, `inverse_volatility`, `momentum_top_k`, `a2c_matrix`, `td3_matrix`, `ppo_attention`, `online_linear` e novos agentes produzem pesos coerentes e não colapsam/lançam exceções.

NÃO EXECUTE O CÓDIGO C++, AO TERMINAR TODAS AS MODIFICAÇÕES INCLUINDO PARTE 1 E 2 ME AVISE, QUE EU RODO E TE RETORNO SOBRE O RESULTADO

---

## 7. Results

### Status Geral: Concluído (Aguardando Execução C++ pelo Usuário)

- **Parte 1 — Gráficos em Grid, Scatter Colorido & Extrator Compacto (`src/plots/main.py`):**
  - Implementado helper genérico `save_agent_grid(...)` gerando `equity_curve_grid.png`, `drawdown_grid.png`, `rolling_sharpe_grid.png` e `return_distribution_grid.png` além dos gráficos combinados.
  - Coloridas individualmente as linhas de iso-Sharpe (`0.5`, `1.0`, `1.5`) em `sharpe_scatter.png`.
  - Corrigidos os cálculos de `turnover` (a partir de `percent_stock_*`) e `sortino` (downside deviation em torno de `0`).
  - Implementada exportação de métricas compactas em `analysis_metrics.json` (métricas globais, estrutura de portfólio, pior drawdown, breakdown por regime, matriz de correlação de retornos e convergência de treino via `_logs/<run_id>.txt`) e registro automático em `_results/experiments.csv`.
  - Executado em `20261119_224210_720` gerando todos os artefatos em `_plots/20261119_224210_720/`.
  - Validação: `.venv/bin/python -m py_compile src/plots/main.py` e `.venv/bin/ruff check src/plots/main.py` passaram sem erros.

- **Parte 2 — Skill de Análise de IA (`evaluate-experiment` & `analyze-run-results`):**
  - Criada `.agents/skills/evaluate-experiment/SKILL.md` com regra estrita anti-CSV-bruto (consome apenas `metrics_summary.csv`, `analysis_metrics.json` e `_agents_descriptions/*.md`).
  - Atualizada `.agents/skills/analyze-run-results/SKILL.md` referenciando os novos grids, `analysis_metrics.json` e `evaluate-experiment`.
  - Gerado relatório completo `_plots/20261119_224210_720/analysis.md`.

- **Parte 3 — Correções de Auditoria C++ & Novas Abordagens (`src/`, `CMakeLists.txt`):**
  - **Ambiente / Simulador:** Removido o clamp silencioso `MAX_DAILY_VALUE_CHANGE` em `src/environment/portfolio.cpp` e `src/config.hpp`; adicionado suporte a custo de transação configurável via `Config::TRANSACTION_COST_BPS` (atualmente `0.0` em `src/config.hpp`) usando `evolvePortfolioWeights(...)` em `src/agents/experiment_runner.cpp`. *(Nota: `Config::RESET_CASH_THRESHOLD = 1e8` mantido como proteção de teto; caso seja atingido no teste, ainda reseta após gravar o dia.)*
  - **Correções de matriz transposta e chaves:** Criado `src/agents/agent_utils.hpp` (`extractStockReturnMatrix`, `extractStandardizedNodeFeatures`, `extractSquareMatrix`, `extractLastPrices`, `computeGae`) e corrigidos `MeanReversionAgent`, `MinVarianceAgent`, `InverseVolatilityAgent`, `MomentumTopKAgent`, `A2CMatrixAgent`, `TD3MatrixAgent`, `PPOAttentionAgent`, `OnlineLinearAgent` e `PPOAgent` (`ppo_matrix_agent.cpp` com normalização por ativo e pooling por nó preservando identidade das ações).
  - **Correções algorítmicas:** `OnlineLinearAgent` (otimização diferenciável direta de log-wealth), `A2CMatrixAgent` (GAE + minibatches + 3 epochs), `TD3MatrixAgent` (32 updates por episódio) e `PPOAttentionAgent` (bônus de entropia + GAE + minibatches).
  - **Novas Baselines & Agentes ML/RL:** Adicionados `buy_and_hold`, `risk_parity`, `sharpe_momentum` e `network_peripheral` em `src/agents/baseline_agents.*`; adicionados `ppo_graph_attention` (`src/agents/ppo_graph_attention_agent.*`), `ppo_dirichlet` (`src/agents/ppo_dirichlet_agent.*`) e `direct_sharpe` (`src/agents/direct_sharpe_agent.*`); todos registrados em `src/agents/agent_factory.cpp`, `CMakeLists.txt` e `Config::ENABLED_AGENTS` em `src/config.hpp`.
  - **Compilação C++:** `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j` compilou e linkou `./build/QuantSearch` com código de saída `0`.
  - **Execução C++:** `./build/QuantSearch` **não** foi executado, conforme solicitado.