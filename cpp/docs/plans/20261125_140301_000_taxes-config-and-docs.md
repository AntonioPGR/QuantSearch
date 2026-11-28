# Plan: Profit Tax 1%, Two-Sided Trading & Detailed Tax Documentation

## Goal Description

1. **Enable 1% profit tax & verify two-sided trading in `src/config.hpp`**:
   - Set `Config::PROFIT_TAX_RATE = 0.01` (currently `0.0`).
   - Confirm `Config::TWO_SIDED_TRADING_TAX = true` (already `true`, kept enabled).
2. **Expand `docs/agents.md` (§ 1.6 Taxas)** with an explicit, step-by-step mathematical and operational explanation of how trading and profit taxes work in both the simulation environment (`src/environment/portfolio.cpp`, `src/agents/experiment_runner.cpp`) and the differentiable training path (`src/agents/agent_utils.hpp`), including worked numerical examples and runtime overrides.

## Proposed Changes

### Configuration (`src/`)

#### [MODIFY] [config.hpp](file:///home/antonio/Codes/QuantSearch/cpp/src/config.hpp#L20-L30)

Update `PROFIT_TAX_RATE` from `0.0` to `0.01`:

```diff
-	static constexpr double PROFIT_TAX_RATE = 0.0;
+	static constexpr double PROFIT_TAX_RATE = 0.01;
```

(`TWO_SIDED_TRADING_TAX` is already `true` and `FIXED_TRADING_TAX_RATE` is already `0.01`.)

---

### Documentation (`docs/`)

#### [MODIFY] [agents.md](file:///home/antonio/Codes/QuantSearch/cpp/docs/agents.md#L98-L116)

Rewrite Section **1.6 Taxas** in Portuguese (pt-BR) to cover explicitly and in detail:

1. **Parâmetros de configuração** (`Config` em `src/config.hpp`):
   - `FIXED_TRADING_TAX_RATE = 0.01` (1% sobre o giro)
   - `TWO_SIDED_TRADING_TAX = true` (giro bilateral: soma compras + vendas)
   - `PROFIT_TAX_RATE = 0.01` (1% sobre o ganho líquido tributável)
   - `PROFIT_TAX_USE_LOSS_CARRYFORWARD = true` (compensação de prejuízos via *high-water mark*)
2. **Ordem exata de execução a cada dia** (`applyPortfolioAction` em `src/environment/portfolio.cpp`):
   - **Passo 1 — Deriva dos pesos (`evolvePortfolioWeights`)**: evolução dos pesos do dia anterior pelos retornos de preço até o fechamento atual ($\tilde{w}_i$).
   - **Passo 2 — Cálculo do giro (*turnover*)**: $\ell_1 = \sum_{i=1}^N |w_i - \tilde{w}_i|$; bilateral (`two_sided = true`, giro $= \ell_1 \in [0, 2]$) vs. unilateral (`two_sided = false`, giro $= 0.5\ell_1 \in [0, 1]$); ausência de taxa no primeiro dia sem pesos anteriores.
   - **Passo 3 — Desconto da taxa fixa de negociação**: $V_{\text{pós-corretagem}} = V_t \cdot \max(0,\, 1 - \tau_{\text{fix}} \cdot \text{giro})$.
   - **Passo 4 — Retorno bruto da carteira**: $G_t = \sum_{i=1}^N w_i \frac{p_{t+1,i}}{p_{t,i}}$ e $V_{\text{pré-IR}} = V_{\text{pós-corretagem}} \cdot G_t$.
   - **Passo 5 — Imposto sobre lucro (`PROFIT_TAX_RATE`)**:
     - Modo *loss carryforward* (`true`): comparação contra `tax_basis` (*high-water mark*), cálculo de $\Delta = V_{\text{pré-IR}} - \text{tax\_basis}$, imposto $\tau_{\text{profit}} \cdot \Delta$, atualização de `tax_basis` para o novo $V_{t+1}$ pós-imposto, e preservação de `tax_basis` em dias de perda ou recuperação parcial.
     - Modo sem *loss carryforward* (`false`): tributação independente de qualquer ganho diário $V_{\text{pré-IR}} > V_t$.
   - **Passo 6 — Falência / Reset**: comportamento com `BANKRUPTCY_THRESHOLD` e `RESET_CASH_THRESHOLD` (inclusive reset do `tax_basis` no `experiment_runner.cpp`).
3. **Exemplo numérico passo a passo**: demonstrando um rebalanceamento com taxa two-sided de 1% e cálculo do profit tax de 1% com *high-water mark* (incluindo um dia de queda seguido de recuperação).
4. **Versão diferenciável (`applyDifferentiableTradingTaxes` em `src/agents/agent_utils.hpp`)**: explicando como `online_linear` e `direct_sharpe` embutem as taxas diretamente na função de perda (com deriva diferenciável e imposto sobre retornos diários positivos sem carry-forward).
5. **Sobrescrita em tempo de execução**: flags de linha de comando (`--fixed-tax`, `--fixed-tax-bps`, `--profit-tax`, `--two-sided-tax`, `--one-sided-tax`, `--loss-carryforward`, `--no-loss-carryforward`) e variáveis de ambiente `QUANTSEARCH_*`.

## Verification Plan

### Automated Tests

1. Build C++ project after editing `src/config.hpp`:

   ```bash
   cmake --build build -j
   ```

   Verify exit code `0` and zero build errors.
2. Verify `--help` / config constants reflect `PROFIT_TAX_RATE = 0.01` and `TWO_SIDED_TRADING_TAX = true`.

### Manual Verification

- Review `docs/agents.md` § 1.6 against `src/environment/portfolio.cpp`, `src/agents/agent_utils.hpp`, `src/agents/experiment_runner.cpp`, and `src/config.hpp` to ensure 100% fidelity to the implementation.

AFTER DE THE IMPLEMENTATION DO NOT RUN THE TEST, GIMME THE COMMANDS TO BUILD AND RUN
