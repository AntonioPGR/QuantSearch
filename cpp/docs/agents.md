# Agentes do QuantSearch

Este documento descreve a estratégia de cada agente habilitado em `Config::ENABLED_AGENTS` ([config.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/config.hpp)). Tudo aqui foi extraído do código-fonte C++ em `src/agents/` e `src/features/`. O diretório `_agents_descriptions/` está desatualizado e não deve ser usado como referência. Os números de desempenho foram omitidos de propósito, porque mudam a cada execução. Consulte `_results/` e `_plots/` para vê-los.

Notação: $N$ = número de ativos, $L$ = `Config::OBS_LEN` = 50, $p_{t,i}$ = preço de fechamento do ativo $i$ no dia $t$ e $w_i$ = peso do ativo $i$ na carteira.

---

## 1. Framework comum

### 1.1 Interfaces ([agent.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/agent.hpp))

- `Agent` expõe dois métodos: `name()` e `Vector act(const AgentInput&)`. O segundo devolve um vetor de $N$ pesos.
- `TrainableAgent` herda de `Agent` e acrescenta:
  - `setTraining(bool)`, que liga ou desliga a exploração e a coleta de transições;
  - `beginEpisode()`, que limpa o buffer do episódio;
  - `recordReward(r, terminal)`, que registra a recompensa da última ação;
  - `updatePolicy()`, que treina com o episódio coletado e devolve `TrainingStats{policy_loss, value_loss}`.
- A fábrica é `createAgent(name, stock_count)` ([agent_factory.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/agent_factory.cpp)). Os nomes resolvidos precisam ser únicos.

### 1.2 Entrada (`AgentInput`)

`AgentInput` é um `std::map<std::string, std::variant<Vector, Matrix, Matrix3D>>` produzido por `FeatureExtractor::extract(prices, volumes)` ([feature_extractor.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/features/feature_extractor.cpp)).

**Janela de observação.** Os dados vêm de `TradingEnv::getPriceObservation()` e `getVolumeObservation()`. Cada um é uma matriz $[L \times N]$ com as linhas de `current_step - L + 1` até `current_step`. O dia atual entra na janela. As colunas usadas do CSV são `CLOSE_COLUMN = 1` e `VOLUME_COLUMN = 5`.

**Cache.** As features são calculadas uma única vez por dia e compartilhadas por todos os agentes (`feature_cache` em `experiment_runner.cpp`).

| Chave | Tipo / forma | Conteúdo |
|---|---|---|
| `close_prices` | Matrix $[L\times N]$ | Fechamentos brutos |
| `volumes` | Matrix $[L\times N]$ | Volumes brutos |
| `price_network` / `volume_network` | Matrix $[N\times N]$ | Grafo de correlação, gerado por `NetworkBuilder::build` |
| `price_node_features` / `volume_node_features` | Matrix $[N\times 8]$ | Métricas de nó do grafo |
| `price_link_features` / `volume_link_features` | Matrix3D $[N\times N\times 8]$ | Métricas de aresta. Nenhum agente habilitado usa |
| `average_price_returns` | Vector $[N]$ | Média dos retornos simples na janela. Nenhum agente usa |
| `average_volume` | Vector $[N]$ | Volume médio na janela. Nenhum agente usa |

**Grafo de correlação** ([network_builder.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/features/network_builder.cpp)):

- Calcula a correlação de Pearson entre as colunas da janela. A correlação é feita sobre **níveis** de preço ou de volume, e não sobre retornos.
- Mantém $\rho_{ij}$ somente se $|\rho_{ij}|$ está entre os 50% maiores das correlações fora da diagonal **e** se $|\rho_{ij}| \ge$ `NETWORK_THRESHOLD` = 0.5. O valor zero é atribuído nos demais casos.
- O sinal da correlação é preservado.
- A diagonal permanece igual a 1.

**Features de nó** ([network_feature_extractor.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/features/network_feature_extractor.cpp)). Os índices 0 a 7 são:

| Índice | Métrica |
|---|---|
| 0 | Grau |
| 1 | Força: $\sum_j \lvert\rho_{ij}\rvert$ |
| 2 | Grau médio dos vizinhos |
| 3 | Grau dividido pela força |
| 4 | Betweenness, calculada por Floyd–Warshall com contagem de caminhos |
| 5 | Closeness: $(n-1)/\sum d$ |
| 6 | Centralidade de autovetor, com 20 iterações de potência sobre a matriz de adjacência binária |
| 7 | Coeficiente de clustering |

**Pré-processamentos auxiliares** ([agent_utils.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/agent_utils.hpp)):

- `extractStockReturnMatrix` produz um tensor $[N, L-1] = [N, 49]$ com $x_{i,t} = \mathrm{clip}\big(10\cdot\ln(p_{t,i}/p_{t-1,i}),\,-5,\,5\big)$. O valor é 0 se algum dos preços for $\le 0$.
- `extractStandardizedNodeFeatures` aplica z-score a cada coluna de features de nó, calculado entre os ativos (*cross-sectional*).
- `extractSquareMatrix` copia uma matriz $N\times N$, como `price_network`, para um tensor.

### 1.3 Saída (pesos)

- Todos os agentes são **long-only**: $w_i \ge 0$ e $\sum_i w_i = 1$. Isso significa carteira 100% investida, sem caixa e sem posição vendida.
- **Baselines.** Usam `normalizePositiveWeights`, que aplica $\max(0,w)$ e divide pela soma. Se a soma for $\le 0$ ou não for finita, devolvem pesos iguais ($1/N$).
- **Agentes neurais.** Usam `softmax` sobre logits. A exceção é o `ppo_dirichlet`, que amostra de uma Dirichlet no treino e usa a média $\alpha/\sum\alpha$ na avaliação.
- **Família PPO matricial.** Se `Config::WINNER_TAKES_ALL` (atualmente `false`) for ativado, o softmax é substituído por one-hot no argmax.
- **Validação no runner.** O runner verifica apenas o tamanho do vetor. `applyPortfolioAction` rejeita pesos negativos ou não finitos e renormaliza pela soma.

### 1.4 Esquema walk-forward ([experiment_runner.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/experiment_runner.cpp))

A janela começa em `window_start = firstUsableDay() = OBS_LEN` e avança de `TEST_DAYS` em `TEST_DAYS`.

1. **Treino.** Cobre `[window_start, window_start + TRAIN_DAYS)`, com `TRAIN_DAYS` = 3·252 = 756 dias.
   - Cada `TrainableAgent` executa `EPISODES_PER_WINDOW` = 16 episódios completos sobre esse intervalo. São cerca de 756 passos por episódio.
   - Fluxo de cada episódio: `beginEpisode()` → em cada dia, `act()` → `applyPortfolioAction` → `recordReward()` → ao final, `updatePolicy()`.
   - Cada episódio começa com `STARTING_CASH` = 10 000 e sem pesos anteriores, então o primeiro passo não paga taxa.
2. **Teste.** Cobre os `TEST_DAYS` = 252 dias seguintes, com `setTraining(false)`.
   - Todos os agentes, baselines incluídos, atuam no mesmo dia.
   - O patrimônio de teste é **contínuo entre janelas**. Os pesos anteriores também são mantidos entre janelas, para o cálculo da taxa.
   - Se o patrimônio chegar a `BANKRUPTCY_THRESHOLD` (≤ 0) ou a `RESET_CASH_THRESHOLD` (≥ 1e8), ele volta para `STARTING_CASH` e a base fiscal é zerada.
3. **Sem reinicialização entre janelas.** Os agentes treináveis **não são reinicializados**. Os pesos da rede, o otimizador e o replay buffer (no caso do TD3) acumulam aprendizado de uma janela para a seguinte (*warm start*).
4. **Sem look-ahead.** A ação tomada no dia $t$, com observação até o fechamento de $t$, recebe o retorno de $p_t \to p_{t+1}$. Assim, o teste começa exatamente onde o treino parou.

### 1.5 Recompensa

$$r_t = \log_2\frac{V_{t+1}}{V_t}$$

- $V_{t+1}$ é o patrimônio **líquido de taxas**.
- Se $V_{t+1} \le$ `BANKRUPTCY_THRESHOLD`, então $r_t = -1$ e `terminal = true`.
- Se $V_t \le 0$, então $r_t = 0$.
- `terminal` também é `true` no último passo da janela.
- O `online_linear` e o `direct_sharpe` **ignoram** essa recompensa. Eles otimizam diretamente sobre retornos realizados, conforme a §3.4.

### 1.6 Taxas ([config.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/config.hpp), [portfolio.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/environment/portfolio.cpp), [agent_utils.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/agent_utils.hpp))

O simulador aplica **dois mecanismos independentes de tributação/custo** a cada passo diário: uma **taxa fixa de negociação** (sobre o giro do rebalanceamento) e um **imposto sobre lucro** (sobre ganhos líquidos).

#### Parâmetros padrão (`Config` em [config.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/config.hpp#L20-L30))

| Parâmetro | Valor padrão | Significado |
|---|---|---|
| `FIXED_TRADING_TAX_RATE` | `0.01` (1%) | Alíquota $\tau_{\text{fix}} \in [0, 1)$ aplicada sobre a fração negociada da carteira em cada rebalanceamento |
| `TWO_SIDED_TRADING_TAX` | `true` | Quando `true`, cobra sobre compras + vendas ($\sum_i \lvert w_i - \tilde{w}_i\rvert$). Quando `false`, cobra apenas sobre o giro unilateral ($0{,}5 \sum_i \lvert w_i - \tilde{w}_i\rvert$) |
| `PROFIT_TAX_RATE` | `0.01` (1%) | Alíquota $\tau_{\text{profit}} \in [0, 1]$ aplicada sobre o ganho líquido positivo |
| `PROFIT_TAX_USE_LOSS_CARRYFORWARD` | `true` | Quando `true`, perdas anteriores compensam ganhos futuros via *high-water mark* (`tax_basis`). Quando `false`, todo ganho diário positivo é tributado |

---

#### Ordem exata de execução diária (`applyPortfolioAction` em [portfolio.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/environment/portfolio.cpp#L37-L82))

Seja $V_t$ o patrimônio no início do dia $t$, $w = (w_1, \dots, w_N)$ os pesos-alvo escolhidos pelo agente (normalizados para somar 1) e $\tilde{w} = (\tilde{w}_1, \dots, \tilde{w}_N)$ os pesos do dia anterior após a deriva de preços.

1. **Deriva dos pesos do dia anterior (`evolvePortfolioWeights`):**
   Antes do agente atuar no dia $t$, os pesos escolhidos no dia $t-1$ ($w^{(t-1)}$) evoluíram conforme o retorno bruto de cada ativo entre $t-1$ e $t$:
   $$\tilde{w}_i = \frac{w^{(t-1)}_i \cdot \frac{p_{t,i}}{p_{t-1,i}}}{\sum_{j=1}^N w^{(t-1)}_j \cdot \frac{p_{t,j}}{p_{t-1,j}}}$$
   *(Se o agente não rebalancear — isto é, escolher $w_i = \tilde{w}_i$ — a diferença é zero e nenhuma taxa de negociação é cobrada. É por isso que `buy_and_hold` só paga na eventual primeira alocação ou nunca paga após o dia 0.)*

2. **Cálculo do giro (*turnover*):**
   Calcula-se a distância $L_1$ entre o portfólio-alvo e o portfólio derivado:
   $$\ell_1 = \sum_{i=1}^N \lvert w_i - \tilde{w}_i \rvert \in [0, 2]$$
   - Se `two_sided_trading_tax == true` (padrão): $\text{giro} = \ell_1$ (soma o volume financeiro de venda e de compra; trocar 100% do ativo A pelo ativo B gera $\ell_1 = |0 - 1| + |1 - 0| = 2$, ou seja, 200% de giro bilateral).
   - Se `two_sided_trading_tax == false`: $\text{giro} = 0{,}5 \cdot \ell_1$ (giro unilateral, no máximo $1{,}0$).
   - **Exceção do primeiro passo:** se `previous_weights == nullptr` (primeiro dia de um episódio de treino ou primeiro dia da simulação de teste), $\text{giro} = 0$ e nenhuma taxa fixa de negociação é cobrada na entrada inicial.

3. **Desconto da taxa fixa de negociação:**
   A taxa é descontada do capital **antes** de aplicar a variação de preços de $t \to t+1$:
   $$V_{\text{pós-corretagem}} = V_t \cdot \max\big(0,\; 1 - \tau_{\text{fix}} \cdot \text{giro}\big)$$

4. **Retorno bruto do dia ($t \to t+1$):**
   $$G_t = \sum_{i=1}^N w_i \cdot \frac{p_{t+1,i}}{p_{t,i}}, \qquad V_{\text{pré-IR}} = V_{\text{pós-corretagem}} \cdot G_t$$

5. **Imposto sobre lucro (`PROFIT_TAX_RATE`):**
   Aplicado somente se $\tau_{\text{profit}} > 0$ e $V_{\text{pré-IR}}$ for finito:
   - **Com compensação de prejuízos (`profit_tax_use_loss_carryforward == true`, padrão):**
     O ambiente mantém uma marca d'água máxima (*high-water mark*) chamada `tax_basis` (iniciada em `STARTING_CASH` = 10 000 no começo de cada episódio de treino e da janela de teste):
     - Se $V_{\text{pré-IR}} > \text{tax\_basis}$:
       $$\Delta = V_{\text{pré-IR}} - \text{tax\_basis}$$
       $$V_{t+1} = V_{\text{pré-IR}} - \tau_{\text{profit}} \cdot \Delta$$
       $$\text{tax\_basis} \leftarrow V_{t+1}$$
       *(Ou seja, o novo high-water mark passa a ser o patrimônio **já líquido** do imposto pago.)*
     - Se $V_{\text{pré-IR}} \le \text{tax\_basis}$:
       $$V_{t+1} = V_{\text{pré-IR}}, \qquad \text{tax\_basis permanece inalterado}$$
       *(Perdas acumuladas geram crédito implícito: nenhum imposto é cobrado enquanto a carteira apenas recupera o prejuízo até ultrapassar o `tax_basis`.)*
   - **Sem compensação de prejuízos (`profit_tax_use_loss_carryforward == false`):**
     Todo ganho diário em relação ao patrimônio de abertura $V_t$ é tributado independentemente:
     $$V_{t+1} = \begin{cases} V_{\text{pré-IR}} - \tau_{\text{profit}} \cdot (V_{\text{pré-IR}} - V_t), & \text{se } V_{\text{pré-IR}} > V_t \\ V_{\text{pré-IR}}, & \text{caso contrário} \end{cases}$$

6. **Falência e reset de patrimônio ([experiment_runner.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/experiment_runner.cpp)):**
   Se $V_{t+1} \le$ `BANKRUPTCY_THRESHOLD` (`0.0`), `applyPortfolioAction` retorna `0.0`. No `experiment_runner.cpp`, se o patrimônio cair a `<= 0` ou atingir `RESET_CASH_THRESHOLD` (`1e8`), o caixa é reiniciado para `STARTING_CASH` (`10 000`) e `tax_basis` também volta para `STARTING_CASH`.

---

#### Exemplo numérico passo a passo ($\tau_{\text{fix}} = 1\%$, `two_sided = true`, $\tau_{\text{profit}} = 1\%$, *carryforward* = `true`)

Suponha $N = 2$ ativos, $V_0 = 10\,000$, $\text{tax\_basis} = 10\,000$, e pesos derivados $\tilde{w} = (0{,}50,\, 0{,}50)$.

- **Dia 1 (rebalanceamento com lucro):** O agente escolhe $w = (0{,}80,\, 0{,}20)$.
  1. Giro bilateral: $\ell_1 = |0{,}80 - 0{,}50| + |0{,}20 - 0{,}50| = 0{,}30 + 0{,}30 = 0{,}60$.
  2. Taxa fixa (1% sobre 0,60 = 0,60%): $V_{\text{pós-corretagem}} = 10\,000 \cdot (1 - 0{,}01 \cdot 0{,}60) = 9\,940{,}00$.
  3. Suponha retorno bruto $G_1 = 1{,}02$ (+2%): $V_{\text{pré-IR}} = 9\,940{,}00 \cdot 1{,}02 = 10\,138{,}80$.
  4. Como $10\,138{,}80 > \text{tax\_basis} = 10\,000$: ganho tributável $\Delta = 138{,}80$; imposto $= 0{,}01 \cdot 138{,}80 = 1{,}388$; patrimônio final $V_1 = 10\,137{,}412$ e $\text{tax\_basis} \leftarrow 10\,137{,}412$.

- **Dia 2 (queda):** Sem giro ($\text{giro} = 0$), mercado cai $-3\%$ ($G_2 = 0{,}97$).
  - $V_2 = 10\,137{,}412 \cdot 0{,}97 = 9\,833{,}29$. Como $9\,833{,}29 \le 10\,137{,}412$, **não há imposto** e `tax_basis` segue em $10\,137{,}412$.

- **Dia 3 (recuperação parcial):** Sem giro, mercado sobe $+2\%$ ($G_3 = 1{,}02$).
  - $V_3 = 9\,833{,}29 \cdot 1{,}02 = 10\,029{,}96$. Apesar do ganho positivo no dia (+2%), o patrimônio ainda está abaixo de `tax_basis` ($10\,137{,}412$), portanto **não há imposto** até superar a marca d'água.

---

#### Versão diferenciável para otimização direta (`applyDifferentiableTradingTaxes` em [agent_utils.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/agent_utils.hpp#L130-L152))

Os agentes `online_linear` e `direct_sharpe` otimizam suas políticas por gradiente sobre a sequência inteira de retornos do episódio, sem passar por `applyPortfolioAction`. Para isso, usam `applyDifferentiableTradingTaxes`:
- Calcula os pesos derivados $\tilde{w}_t$ de forma idêntica ao ambiente: $\tilde{w}_t \propto w_{t-1} \odot (1 + r_{t-1})$ normalizado, e $\text{w\_diff}_t = \sum_i \lvert w_{t,i} - \tilde{w}_{t,i} \rvert$ para $t \ge 1$ (passo $t = 0$ sem taxa).
- Multiplica $(1 + r_{p,t})$ por $\max(0,\, 1 - \tau_{\text{fix}} \cdot \text{traded\_frac}_t)$, respeitando `two_sided_trading_tax`.
- Aplica `profit_tax_rate` sobre retornos líquidos diários positivos (`net_ret = where(net_ret > 0, net_ret * (1 - profit_tax_rate), net_ret)`). **Diferença importante:** para manter o cálculo totalmente diferenciável e vetorizado no tensor, essa função **não** modela o *high-water mark* (`profit_tax_use_loss_carryforward`), tributando cada retorno diário positivo de forma independente durante o treino (enquanto a avaliação fora da amostra no `experiment_runner.cpp` continua usando `applyPortfolioAction` com *carryforward* quando ativo).

---

#### Ajustes em tempo de execução

Todos os parâmetros podem ser sobrescritos sem recompilar via flags de linha de comando (`--fixed-tax <rate>`, `--fixed-tax-bps <bps>`, `--profit-tax <rate>`, `--two-sided-tax`, `--one-sided-tax`, `--loss-carryforward`, `--no-loss-carryforward`) ou via variáveis de ambiente (`QUANTSEARCH_FIXED_TAX_RATE`, `QUANTSEARCH_PROFIT_TAX_RATE`, `QUANTSEARCH_TWO_SIDED_TAX`, `QUANTSEARCH_PROFIT_TAX_LOSS_CARRYFORWARD`). A configuração efetiva é registrada no início do log com o prefixo `TaxConfig:`.

### 1.7 Hiperparâmetros globais de aprendizado (`Config`)

| Constante | Valor |
|---|---|
| `LEARNING_RATE` | 3e-4 |
| `WEIGHT_DECAY` | 1e-4 |
| `PPO_EPOCHS` | 5 |
| `PPO_MINIBATCH_SIZE` | 64 |
| `PPO_GAMMA` | 0.99 |
| `PPO_LAMBDA` | 0.95 |
| `PPO_CLIP_RANGE` | 0.2 |
| `PPO_VALUE_COEF` | 0.5 |
| `PPO_ENTROPY_COEF` | 0.01 |
| `PPO_MAX_GRAD_NORM` | 0.5 |

Todos os agentes usam Adam e rodam em CUDA quando ela está disponível.

---

## 2. Tabela-resumo

| Agente | Família | Entradas | Treinável? | Estratégia em uma linha |
|---|---|---|---|---|
| `same_percent` | Baseline | — | Não | Pesos iguais $1/N$ todo dia |
| `buy_and_hold` | Baseline | `close_prices` | Não | Começa com $1/N$ e deixa os pesos derivarem com os preços |
| `best_performing` | Baseline | `close_prices` | Não | 100% no ativo de maior retorno na janela |
| `inverse_volatility` | Baseline | `close_prices` | Não | $w_i \propto 1/\sigma_i$ |
| `momentum_top_k` | Baseline | `close_prices` | Não | Pesos iguais nos 3 maiores retornos da janela |
| `sharpe_momentum` | Baseline | `close_prices` | Não | Top-5 por Sharpe positivo, $w_i\propto \mathrm{SR}_i/\sigma_i$ |
| `mean_reversion` | Baseline | `close_prices` | Não | $w_i \propto$ queda na janela (somente perdedores) |
| `min_variance` | Baseline | `close_prices` | Não | Mínima variância long-only por gradiente projetado |
| `risk_parity` | Baseline | `close_prices` | Não | Contribuição de risco igual (ERC) |
| `network_peripheral` | Baseline | `price_node_features` | Não | Favorece ativos periféricos (pouco centrais) no grafo de preços |
| `convolutional` | PPO matricial | `price_network` + `volume_network` | Sim | CNN sobre os grafos de preço e volume → logits por nó |
| `convolutional_price` | PPO matricial | `price_network` | Sim | CNN sobre o grafo de preços |
| `convolutional_volume` | PPO matricial | `volume_network` | Sim | CNN sobre o grafo de volumes |
| `price_matrix` | PPO matricial | `close_prices` | Sim | MLP sobre a janela de preços normalizados |
| `volume_matrix` | PPO matricial | `volumes` | Sim | MLP sobre a janela de log-volumes relativos |
| `dual_matrix` | PPO matricial | `close_prices` + `volumes` | Sim | MLP sobre preços e volumes concatenados |
| `a2c_matrix` | Outros RL | Matriz de log-retornos | Sim | Ator-crítico (A2C) gaussiano + softmax |
| `td3_matrix` | Outros RL | Matriz de log-retornos | Sim | TD3 determinístico (logits limitados) + softmax |
| `ppo_attention` | Outros RL | Matriz de log-retornos | Sim | PPO com self-attention entre ativos |
| `ppo_graph_attention` | Outros RL | Log-retornos + features de nó + `price_network` | Sim | PPO com atenção enviesada pela adjacência do grafo |
| `ppo_dirichlet` | Outros RL | Matriz de log-retornos | Sim | PPO com política Dirichlet direto no simplex |
| `online_linear` | Otimização direta | Matriz de log-retornos | Sim | Linear + softmax que maximiza log-riqueza líquida de taxas |
| `direct_sharpe` | Otimização direta | Log-retornos + `price_node_features` | Sim | Rede por ativo com contexto de mercado que maximiza Sharpe diferenciável |

---

## 3. Agentes

### 3.1 Baselines

Arquivo-fonte de todas as baselines: [baseline_agents.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/baseline_agents.cpp) (declarações em [baseline_agents.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/baseline_agents.hpp)).

Características comuns:

- Nenhuma é treinável.
- Todas recalculam os pesos todos os dias a partir da janela de $L = 50$ dias.
- `min_variance` e `risk_parity` usam a mesma função auxiliar, `computeAnnualizedCovariance`. Ela calcula a covariância amostral dos retornos simples, multiplica por 252 e soma $10^{-4}$ à diagonal como regularização.

#### `same_percent`
- **Ideia:** diversificação ingênua (1/N), que serve de referência neutra.
- **Entradas:** nenhuma.
- **Regra de alocação:** $w_i = 1/N$ todo dia. O giro existe apenas para desfazer a deriva dos preços.
- **Treinamento:** não há.

#### `buy_and_hold`
- **Ideia:** comprar uma carteira 1/N e não rebalancear mais, o que dá giro zero.
- **Entradas:** `close_prices`.
- **Regra de alocação:**
  - Se a observação atual é contígua à anterior, ou seja, se a penúltima linha é igual aos últimos preços vistos, aplica $w_i \leftarrow w_i\cdot p_{t,i}/p_{t-1,i}$ e renormaliza. Isso reproduz exatamente a deriva da carteira.
  - Se não houver continuidade, ou na primeira chamada, volta para $1/N$.
  - Como as janelas de teste são consecutivas, a carteira persiste entre elas.
- **Treinamento:** não há (o estado é interno).

#### `best_performing`
- **Ideia:** momentum extremo, concentrando tudo no vencedor recente.
- **Entradas:** `close_prices`.
- **Regra de alocação:** $i^* = \arg\max_i \sum_t \ln(p_{t,i}/p_{t-1,i})$, com $w_{i^*}=1$ e os demais pesos iguais a 0.
  - Se encontrar um preço inválido (≤ 0 ou não finito), **lança uma exceção** em vez de ignorar o ativo.
- **Treinamento:** não há.

#### `inverse_volatility`
- **Ideia:** dar mais peso aos ativos menos voláteis, uma aproximação simples de paridade de risco.
- **Entradas:** `close_prices`.
- **Regra de alocação:**
  - $\sigma_i$ é o desvio-padrão amostral (com $n-1$) dos retornos simples na janela.
  - $w_i \propto 1/\sigma_i$.
  - Usa 1 como fator para o ativo se $\sigma_i \le 10^{-8}$.
- **Treinamento:** não há.

#### `momentum_top_k`
- **Ideia:** momentum de seção cruzada na janela de 50 dias.
- **Entradas:** `close_prices`.
- **Regra de alocação:**
  - Calcula $R_i = p_{L,i}/p_{1,i} - 1$.
  - Escolhe os $k=3$ maiores valores (`top_k` padrão = 3, limitado a $[1, N]$) e dá $w=1/k$ a cada um.
  - Um preço inicial inválido recebe score $-10^9$.
- **Treinamento:** não há.

#### `sharpe_momentum`
- **Ideia:** momentum ajustado ao risco.
- **Entradas:** `close_prices`.
- **Regra de alocação:**
  - $\mathrm{SR}_i = \bar r_i/\sigma_i$, calculado sobre retornos simples diários, sem anualizar e com $\sigma$ amostral.
  - Entre os top $k = 5$ (`top_k` padrão = 5), somente os que têm $\mathrm{SR}_i > 0$ recebem peso $w_i \propto \mathrm{SR}_i/\sigma_i = \bar r_i/\sigma_i^2$.
  - Se nenhum tiver Sharpe positivo, cai em $1/N$.
  - Usa $1/N$ também quando há menos de 3 linhas.
- **Treinamento:** não há.

#### `mean_reversion`
- **Ideia:** reversão à média, comprando os perdedores recentes.
- **Entradas:** `close_prices`.
- **Regra de alocação:** $R_i = (p_{L,i}-p_{1,i})/p_{1,i}$ e $w_i \propto \max(0, -R_i)$. Se nenhum ativo caiu, usa $1/N$.
- **Treinamento:** não há.

#### `min_variance`
- **Ideia:** carteira de mínima variância global, long-only.
- **Entradas:** `close_prices`.
- **Regra de alocação:**
  - Minimiza $w^\top\Sigma w$ por 200 iterações de gradiente projetado, com passo $\eta = 1/\max(\mathrm{tr}\,\Sigma, 10^{-3})$.
  - Em cada iteração: $w \leftarrow \max(0,\,w - 2\eta\Sigma w)$, seguido de renormalização para somar 1.
  - Começa em $1/N$.
  - A projeção é aproximada (clip + renormalização), e não uma projeção euclidiana exata no simplex.
- **Treinamento:** não há.

#### `risk_parity`
- **Ideia:** igualar a contribuição de risco de cada ativo (*Equal Risk Contribution*).
- **Entradas:** `close_prices`.
- **Regra de alocação:** 60 iterações de ponto fixo multiplicativo, partindo de $1/N$:
  - $m_i = \max((\Sigma w)_i, 10^{-12})$;
  - $\sigma_p^2 = \sum_i w_i m_i$;
  - $\mathrm{RC}^* = \sigma_p^2/N$;
  - $w_i \leftarrow w_i\sqrt{\mathrm{RC}^*/(w_i m_i)}$, seguido de renormalização.
- **Treinamento:** não há.

#### `network_peripheral`
- **Ideia:** ativos periféricos no grafo de correlações seriam menos sistêmicos e diversificariam melhor. A heurística é uma "carteira periférica".
- **Entradas:** `price_node_features` (exige pelo menos 7 colunas).
- **Regra de alocação:** $w_i \propto \dfrac{1}{1 + |s_i| + 5\,|e_i|}$, em que $s_i$ é a força (feature 1) e $e_i$ é a centralidade de autovetor (feature 6).
- **Treinamento:** não há.

---

### 3.2 Família PPO matricial

Arquivo-fonte: [ppo_matrix_agent.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/ppo_matrix_agent.cpp) (classe base `PPOAgent` e 6 subclasses declaradas em [ppo_matrix_agent.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/ppo_matrix_agent.hpp)).

#### Implementação compartilhada

**Política.** Gaussiana diagonal sobre os logits $a\in\mathbb R^N$:

- `log_std` é aprendível e tem um valor por ativo, com inicialização −0.5 e clamp em $[-5, 2]$.
- No treino, a ação é $a = \mu + \sigma\epsilon$. Na avaliação, $a=\mu$.
- Os pesos são $w=\mathrm{softmax}(a)$.
- A camada do ator é inicializada com pesos ×0.01 e bias 0. Assim, a política começa perto de $1/N$.

**Estado** (`makeState`). Para cada matriz de entrada:

- No modo MLP com `close_prices`: $x_{t,i} = p_{t,i}/p_{1,i} - 1$, ou seja, o preço relativo ao início da janela.
- No modo MLP com `volumes`: $x_{t,i} = \ln\frac{v_{t,i}+1}{\bar v_i + 1}$, em que $\bar v_i$ é a média do ativo na janela.
- No modo convolucional (grafos $N\times N$): os valores entram brutos.
- Em seguida, cada canal recebe **z-score global** (média e desvio sobre todos os elementos da matriz).
- O estado é zerado se $\sigma\le10^{-8}$.

**Treinamento** (PPO-clip, `PPOConfig` = constantes `Config::PPO_*`):

- **Vantagem:** GAE($\gamma$ = 0.99, $\lambda$ = 0.95), calculada sobre o episódio inteiro e depois normalizada (média 0, desvio 1).
- **Perda:** $L = -\min(\rho A,\ \mathrm{clip}(\rho,0.8,1.2)A) + 0.5\,\mathrm{MSE}(V, R) - 0.01\,\mathcal H$.
- **Entropia:** $\mathcal H = \sum_i(\log\sigma_i + 1.4189)$.
- **Otimização:** 5 épocas com minibatches de 64 amostras embaralhadas, clip de gradiente com norma 0.5 e Adam (lr 3e-4, weight decay 1e-4).
- **Consistência:** `recordReward` lança exceção se a recompensa não corresponder a uma ação ainda sem recompensa.

#### Arquitetura MLP (`price_matrix`, `volume_matrix`, `dual_matrix`)

- **Entrada:** $C\cdot L\cdot N$, em que $C$ é o número de matrizes (1 ou 2).
- **Tronco:** Linear(·, 256) → ReLU → Linear(256, 128) → ReLU.
- **Cabeças:** ator Linear(128, N) e crítico Linear(128, 1).

#### Arquitetura convolucional (`convolutional`, `convolutional_price`, `convolutional_volume`)

- **Entrada:** $[B, C, N, N]$ (os grafos de correlação).
- **Convoluções:** Conv2d(C, 16, 3, pad 1) → ReLU → Conv2d(16, 16, 3, pad 1) → ReLU.
- **Pooling por nó:** média ao longo da última dimensão, resultando em $[B, N, 16]$.
- **MLP por nó:** Linear(16, 32) → ReLU → Linear(32, 32) → ReLU.
- **Ator:** Linear(32, 1) por nó, o que gera os logits $[B, N]$.
- **Crítico:** Linear(32, 1) aplicado sobre a média dos nós.

#### `price_matrix`
- **Ideia:** aprender padrões temporais na trajetória de preços de toda a cesta.
- **Entradas:** `close_prices`, normalizados pelo preço inicial e com z-score global.
- **Arquitetura:** MLP, com entrada de dimensão $50N$.
- **Treinamento:** PPO compartilhado.
- **Arquivo-fonte:** [ppo_matrix_agent.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/ppo_matrix_agent.cpp).

#### `volume_matrix`
- **Ideia:** o volume relativo (atenção do mercado e liquidez) conteria sinal de alocação.
- **Entradas:** `volumes`, como log-razão sobre a média do ativo e com z-score global.
- **Arquitetura:** MLP, com entrada de dimensão $50N$.
- **Treinamento:** PPO compartilhado.
- **Arquivo-fonte:** idem.

#### `dual_matrix`
- **Ideia:** combinar a informação de preço e de volume.
- **Entradas:** `close_prices` + `volumes`, cada canal normalizado separadamente.
- **Arquitetura:** MLP, com entrada de dimensão $100N$.
- **Treinamento:** PPO compartilhado.
- **Arquivo-fonte:** idem.

#### `convolutional`
- **Ideia:** a estrutura de correlação entre ativos, em preço e volume, indicaria onde alocar.
- **Entradas:** `price_network` e `volume_network` como 2 canais $N\times N$.
- **Arquitetura:** CNN com pooling por nó, $C=2$.
- **Treinamento:** PPO compartilhado.
- **Arquivo-fonte:** idem.

#### `convolutional_price`
- **Ideia:** igual à do `convolutional`, usando apenas o grafo de preços.
- **Entradas:** `price_network`.
- **Arquitetura:** CNN, $C=1$.
- **Treinamento:** PPO compartilhado.
- **Arquivo-fonte:** idem.

#### `convolutional_volume`
- **Ideia:** igual à do `convolutional`, usando apenas o grafo de volumes.
- **Entradas:** `volume_network`.
- **Arquitetura:** CNN, $C=1$.
- **Treinamento:** PPO compartilhado.
- **Arquivo-fonte:** idem.

---

### 3.3 Outros agentes de RL

Pontos comuns aos agentes desta seção:

- Todos usam `extractStockReturnMatrix`, que produz $[N, 49]$ com $10\ln$-retornos limitados a ±5.
- As redes são criadas preguiçosamente (`ensureInitialized`) na primeira chamada de `act`.
- O otimizador é Adam (lr 3e-4, weight decay 1e-4).
- A GAE vem de `agent_utils::computeGae` ($\gamma$ = 0.99, $\lambda$ = 0.95).

#### `a2c_matrix`
- **Ideia:** ator-crítico de vantagem com política gaussiana sobre os logits da carteira.
- **Entradas:** matriz de log-retornos achatada, de dimensão $49N$.
- **Arquitetura:**
  - fc1 Linear(49N, 128) → ReLU → fc2 Linear(128, 64) → ReLU;
  - ator `actor_mean` Linear(64, N), com pesos iniciais ×0.05 e bias 0;
  - crítico Linear(64, 1);
  - `log_std` por ativo, com inicialização −0.5 e clamp em $[-5, 1]$;
  - no treino, $a=\mu+\sigma\epsilon$; na avaliação, $a = \mu$;
  - $w=\mathrm{softmax}(a)$.
- **Treinamento:**
  - GAE normalizada;
  - perda $-\mathbb E[\log\pi(a|s)\,A] - 0.01\,\mathcal H + 0.5\,\mathrm{MSE}(V,R)$, **sem razão de importância nem clip**;
  - `A2C_EPOCHS` = 3 épocas com minibatches de 64 sobre o mesmo episódio;
  - clip de gradiente com norma 0.5.
- **Arquivo-fonte:** [a2c_agent.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/a2c_agent.cpp).

#### `td3_matrix`
- **Ideia:** ator-crítico determinístico off-policy (Twin Delayed DDPG), com replay buffer.
- **Entradas:** matriz de log-retornos achatada, de dimensão $49N$.
- **Arquitetura:**
  - **Ator:** Linear(49N, 128) → ReLU → Linear(128, 64) → ReLU → Linear(64, N) → $2.5\cdot\tanh$. Os logits ficam em $[-2.5, 2.5]$, o que limita a razão entre o maior e o menor peso a $e^5\approx148$.
  - **Dois críticos** Q(s, a): Linear(49N+N, 128) → ReLU → Linear(128, 64) → ReLU → Linear(64, 1).
  - Há redes-alvo para o ator e para os dois críticos.
  - Saída: $w=\mathrm{softmax}(a)$.
  - **Exploração no treino:** ruído $\mathcal N(0, 0.1)$, com clamp em ±2.5.
- **Treinamento:**
  - O replay buffer (`MAX_REPLAY` = 8192) persiste entre episódios e janelas.
  - O `next_state` de cada transição é preenchido no `act` seguinte.
  - Em cada `updatePolicy` são feitas `GRADIENT_UPDATES_PER_EPISODE` = 32 atualizações com batch de 64. Nenhuma atualização é feita enquanto o buffer tiver menos de 64 transições.
  - **Alvo:** $y = r + 0.99(1-d)\min(Q_1',Q_2')(s', \pi'(s')+\mathrm{clip}(\mathcal N(0,0.2),\pm0.5))$.
  - **Perda dos críticos:** $\mathrm{MSE}(Q_1,y)+\mathrm{MSE}(Q_2,y)$, com clip de gradiente com norma 1.0 em cada crítico.
  - **Ator atrasado:** atualizado a cada 2 passos, com perda $-Q_1(s,\pi(s))$ e clip 1.0. Logo depois vem o soft update com $\tau$ = 0.005.
- **Arquivo-fonte:** [td3_agent.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/td3_agent.cpp).

#### `ppo_attention`
- **Ideia:** modelar interações entre ativos com self-attention. A política é equivariante a permutações dos ativos, ou seja, um mesmo cabeçote é aplicado a cada ativo.
- **Entradas:** matriz de log-retornos $[N, 49]$. Cada ativo é um token, e a série de 49 retornos é o seu vetor de entrada.
- **Arquitetura** ($d$ = 32):
  - $h=\mathrm{ReLU}(\mathrm{Linear}(49,d)(x))$;
  - $Q,K,V$ = Linear(d, d);
  - $\mathrm{ctx}=h+\mathrm{softmax}(QK^\top/\sqrt d)V$ (atenção de uma cabeça com resíduo);
  - logits = `actor_head` Linear(d, 1) por ativo;
  - $V$ = `critic_head` Linear(d, 1) sobre a média dos tokens;
  - `log_std` é um **escalar** compartilhado, com inicialização −0.5 e clamp em $[-5,1]$;
  - $w=\mathrm{softmax}(a)$.
- **Treinamento:**
  - PPO-clip padrão: 5 épocas, minibatch 64, clip 0.2, value coef 0.5, entropia 0.01, clip de gradiente 0.5;
  - a entropia gaussiana é $N(0.5+0.5\ln 2\pi+\log\sigma)$.
- **Arquivo-fonte:** [ppo_attention_agent.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/ppo_attention_agent.cpp).

#### `ppo_graph_attention`
- **Ideia:** atenção entre ativos guiada pelo grafo de correlação de preços. A adjacência entra como viés aditivo nos scores.
- **Entradas:** features por nó $[N, 65]$, formadas pela concatenação de:
  - 49 log-retornos;
  - 8 features de nó do grafo de preços, com z-score cross-sectional;
  - 8 features de nó do grafo de volumes, com z-score cross-sectional.
  
  A adjacência é a `price_network` bruta, $N\times N$, com sinal e com diagonal igual a 1.
- **Arquitetura** ($d$ = 32):
  - $h=\mathrm{ReLU}(\mathrm{Linear}(65,d))$;
  - scores $=QK^\top/\sqrt d + \beta\cdot A$, com $\beta$ = `adj_scale` aprendível (inicializado em 1.0);
  - $\mathrm{ctx}=h+\mathrm{FFN}(\mathrm{softmax}(\text{scores})V)$, com FFN = Linear(d, d) → ReLU;
  - ator Linear(d, 1) por nó, com pesos ×0.05 e bias 0;
  - crítico sobre a média dos nós;
  - `log_std` escalar, com inicialização −0.5 e clamp em $[-5, 1]$;
  - $w=\mathrm{softmax}(a)$.
- **Treinamento:** PPO-clip idêntico ao do `ppo_attention`.
- **Arquivo-fonte:** [ppo_graph_attention_agent.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/ppo_graph_attention_agent.cpp).

#### `ppo_dirichlet`
- **Ideia:** usar uma política que vive diretamente no simplex, com uma distribuição Dirichlet sobre os pesos. Assim, não é preciso passar uma gaussiana por um softmax.
- **Entradas:** matriz de log-retornos achatada, de dimensão $49N$.
- **Arquitetura:**
  - tronco Linear(49N, 128) → ReLU → Linear(128, 64) → ReLU;
  - `alpha_head` Linear(64, N), com pesos ×0.05 e bias 0;
  - $\alpha=\mathrm{clip}(\mathrm{softplus}(\cdot)+1,\ 1,\ 200)$, o que garante concentração ≥ 1 e uma distribuição unimodal;
  - crítico Linear(64, 1).
  - **No treino:** $w\sim\mathrm{Dir}(\alpha)$, amostrado na CPU com `_sample_dirichlet`, depois clamp em $[10^{-6},1]$ e renormalização.
  - **Na avaliação:** $w=\alpha/\sum\alpha$ (a média da Dirichlet).
- **Treinamento:**
  - PPO-clip com log-prob analítico da Dirichlet: $\sum(\alpha_i-1)\ln w_i - \ln B(\alpha)$;
  - razão $\rho=\exp(\mathrm{clip}(\Delta\log\pi, \pm10))$;
  - entropia analítica da Dirichlet (coeficiente 0.01);
  - 5 épocas, minibatch 64, value coef 0.5, clip de gradiente 0.5.
- **Arquivo-fonte:** [ppo_dirichlet_agent.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/ppo_dirichlet_agent.cpp).

---

### 3.4 Otimização direta e online

Estes dois agentes **não usam RL**. Características comuns:

- No treino, guardam os estados e os retornos simples realizados $r_{t} = p_{t+1}/p_t - 1$, calculados a partir dos últimos preços de observações consecutivas.
- Ao final do episódio, otimizam por gradiente uma função-objetivo financeira diferenciável sobre a sequência inteira.
- Essa função já desconta as taxas (`applyDifferentiableTradingTaxes`).
- `recordReward` é ignorado.
- Na avaliação, a política é determinística.

#### `online_linear`
- **Ideia:** uma política linear simples (logits lineares nos retornos passados), treinada para maximizar o crescimento logarítmico da riqueza, no espírito de Kelly e das carteiras universais.
- **Entradas:** matriz de log-retornos achatada, de dimensão $49N$.
- **Arquitetura:** uma única Linear(49N, N), seguida de softmax.
- **Treinamento:**
  - Perda: $L = -100\cdot\overline{\ln(1+r^{\text{net}}_{p,t})} - 0.01\cdot\overline{\mathcal H(w_t)}$.
  - $r^{\text{net}}_p$ é o retorno da carteira líquido de taxa de giro e de imposto. O termo $1+r$ é limitado inferiormente a $10^{-4}$.
  - 8 épocas de batch completo por episódio.
  - Adam (lr 3e-4, **weight decay 1e-3**) e clip de gradiente 0.5.
- **Arquivo-fonte:** [online_linear_agent.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/online_linear_agent.cpp).

#### `direct_sharpe`
- **Ideia:** maximizar diretamente o Sharpe ratio da carteira, como em *direct policy search* e *differentiable portfolio optimization*. Penaliza concentração e giro.
- **Entradas:** $[N, 57]$, formado por 49 log-retornos e 8 `price_node_features` com z-score cross-sectional.
- **Arquitetura** (`CrossStockPolicy`, hidden = 32):
  - $h=\mathrm{ReLU}(\mathrm{Linear}(57,32))$ por ativo;
  - contexto de mercado $c=\mathrm{mean}_i(h)$, replicado para cada ativo;
  - $\mathrm{ReLU}(\mathrm{Linear}(64,32)([h, c]))$;
  - Linear(32, 1);
  - softmax entre os ativos.
- **Treinamento** (exige pelo menos 5 retornos no episódio):
  - Perda: $L = -\sqrt{252}\,\dfrac{\bar r^{\text{net}}_p}{\sqrt{\mathrm{Var}(r^{\text{net}}_p)+10^{-6}}} + 0.5\cdot\overline{\textstyle\sum_i w_i^2} + 0.05\cdot\overline{\text{giro}}$.
  - Os três termos são o Sharpe anualizado (com sinal negativo), uma penalidade HHI de concentração e uma penalidade de giro.
  - 8 épocas de batch completo.
  - Adam (lr 3e-4, weight decay 1e-3) e clip de gradiente 0.5.
- **Arquivo-fonte:** [direct_sharpe_agent.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/direct_sharpe_agent.cpp).

---

## 4. Aliases ([agent_factory.cpp](file:///home/antonio/Codes/QuantSearch/cpp/src/agents/agent_factory.cpp))

Os nomes abaixo, aceitos em `ENABLED_AGENTS`, criam a mesma classe. O `name()` resultante é sempre o nome canônico, e por isso dois aliases do mesmo agente juntos causam erro de nome duplicado.

| Alias | Agente canônico |
|---|---|
| `convolutional_both`, `convolutional_dual` | `convolutional` |
| `convolutional_close`, `convolutional_closes` | `convolutional_price` |
| `convolutional_volumes` | `convolutional_volume` |

Qualquer outro nome desconhecido lança `std::invalid_argument("Unknown configured agent: ...")`.
