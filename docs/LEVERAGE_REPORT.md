# Leveraged carry: backtest

Capital $50,000. Leverage = spot held / equity (the desk today holds 0.9x). The USDT borrowed is charged at **OKX's published USDT lending rate, hour by hour** (average 3.7% a year over the period, peaks of 104% a year), and again at 1.5x that as a stress case. Funding before 2026-08-26 is **estimated**. Margin is checked every hour; below 100% the account is liquidated at market with a 0.5% penalty. Assumptions: collateral discount 98%, maintenance 0.4–0.5% on the perp and 1% on the USDT borrowed. OKX allows at most 10x on BTC-USDT spot.

## Conclusion

- **On real funding (the last ~95 days), leverage adds almost nothing.** 0.9x made 3.5% a year, 3x 4.2% and 10x 5.2%. Interest ate nearly all of the extra funding, because real funding (about 4% a year on the position) has barely exceeded what USDT costs to borrow (3.5–4%).
- **If borrowing costs 1.5x the published rate, leverage loses money:** 3x makes about 0%, 5x −3% and 10x −11% a year. Borrowing costs tend to rise when funding does, and they spiked to 46–104% a year for hours in 2025.
- **The large gains (10x: 50–88% a year) come only from the estimated-funding period.** That funding is reconstructed and roughly twice the real level. It is not evidence.
- **Risk grows with leverage.** At 10x with the rebalance band, the whole-period drawdown under the stress case was 10.8%, more than twice the 5% limit. Nothing was liquidated in this test, but it uses hourly prices and a simplified margin model, so a squeeze inside the hour and OKX's real margin tiers are not seen.
- **Recommendation:** start LIVE at 0.9x as planned. Leverage is worth revisiting only as a conditional rule: borrow up to 1.5–2x only while recent real funding exceeds the recent borrowing rate by a clear margin. That rule would need its own backtest, and it would be OFF until approved.

## Borrowing cost as published

### Apr 2025 – Mar 2026 (estimated funding)

| Leverage | Kept steady? | Net a year | Funding | Interest | Fees | Basis | Max drawdown | Days ≥ 5% down | Liquidated | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.9x | drifts | **11.1%** | $5,575 | −$0 | −$65 | $24 | 0.19% | 0 | no | 10.8 |
| 1.5x | drifts | **16.8%** | $9,293 | −$825 | −$109 | $41 | 0.31% | 0 | no | 10.1 |
| 2x | drifts | **21.0%** | $12,391 | −$1,820 | −$145 | $55 | 0.40% | 0 | no | 9.5 |
| 3x | drifts | **29.3%** | $18,586 | −$3,810 | −$217 | $83 | 0.58% | 0 | no | 9.0 |
| 5x | drifts | **45.9%** | $30,977 | −$7,790 | −$362 | $139 | 0.86% | 0 | no | 8.6 |
| 10x | drifts | **87.5%** | $61,954 | −$17,740 | −$725 | $277 | 1.45% | 0 | no | 8.3 |
| 0.9x | 25% band | **8.3%** | $4,295 | −$1 | −$136 | $14 | 0.13% | 0 | no | 11.5 |
| 1.5x | 25% band | **12.8%** | $7,079 | −$424 | −$270 | $34 | 0.22% | 0 | no | 10.7 |
| 2x | 25% band | **16.0%** | $9,533 | −$1,201 | −$365 | $49 | 0.29% | 0 | no | 10.0 |
| 3x | 25% band | **22.0%** | $14,489 | −$3,026 | −$520 | $48 | 0.44% | 0 | no | 9.2 |
| 5x | 25% band | **34.9%** | $25,113 | −$6,911 | −$785 | $44 | 0.74% | 0 | no | 8.6 |
| 10x | 25% band | **77.7%** | $62,937 | −$22,232 | −$2,051 | $194 | 1.99% | 0 | no | 7.9 |

### Apr 2026 – 2026-11-30 (estimated, then real)

| Leverage | Kept steady? | Net a year | Funding | Interest | Fees | Basis | Max drawdown | Days ≥ 5% down | Liquidated | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.9x | drifts | **3.7%** | $1,304 | −$0 | −$65 | $-7 | 0.13% | 0 | no | 11.9 |
| 1.5x | drifts | **4.7%** | $2,173 | −$486 | −$109 | $-12 | 0.22% | 0 | no | 9.2 |
| 2x | drifts | **5.3%** | $2,898 | −$985 | −$145 | $-14 | 0.30% | 0 | no | 7.8 |
| 3x | drifts | **6.4%** | $4,347 | −$1,985 | −$217 | $-22 | 0.47% | 0 | no | 6.3 |
| 5x | drifts | **8.7%** | $7,245 | −$3,983 | −$362 | $-37 | 0.81% | 0 | no | 5.1 |
| 10x | drifts | **14.4%** | $14,489 | −$8,980 | −$725 | $-72 | 1.77% | 0 | no | 4.2 |
| 0.9x | 25% band | **3.6%** | $1,303 | −$2 | −$101 | $-9 | 0.13% | 0 | no | 11.4 |
| 1.5x | 25% band | **4.5%** | $2,172 | −$484 | −$169 | $-14 | 0.22% | 0 | no | 8.7 |
| 2x | 25% band | **5.0%** | $2,899 | −$986 | −$226 | $-16 | 0.30% | 0 | no | 7.2 |
| 3x | 25% band | **6.0%** | $4,350 | −$1,984 | −$337 | $-33 | 0.47% | 0 | no | 5.8 |
| 5x | 25% band | **8.0%** | $7,243 | −$3,982 | −$568 | $-38 | 0.84% | 0 | no | 4.6 |
| 10x | 25% band | **12.5%** | $14,173 | −$8,850 | −$1,107 | $-119 | 1.85% | 0 | no | 3.6 |

### 2026-08-26 – 2026-11-30 (real funding only)

| Leverage | Kept steady? | Net a year | Funding | Interest | Fees | Basis | Max drawdown | Days ≥ 5% down | Liquidated | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.9x | drifts | **3.5%** | $520 | −$0 | −$65 | $-5 | 0.12% | 0 | no | 10.6 |
| 1.5x | drifts | **4.0%** | $866 | −$239 | −$109 | $-5 | 0.20% | 0 | no | 7.3 |
| 2x | drifts | **4.0%** | $1,155 | −$480 | −$145 | $-7 | 0.26% | 0 | no | 5.6 |
| 3x | drifts | **4.2%** | $1,732 | −$964 | −$217 | $-11 | 0.40% | 0 | no | 3.9 |
| 5x | drifts | **4.5%** | $2,887 | −$1,930 | −$362 | $-18 | 0.67% | 0 | no | 2.5 |
| 10x | drifts | **5.2%** | $5,774 | −$4,347 | −$725 | $-35 | 1.37% | 0 | no | 1.5 |
| 0.9x | 25% band | **3.3%** | $524 | −$6 | −$82 | $-5 | 0.12% | 0 | no | 9.8 |
| 1.5x | 25% band | **3.6%** | $873 | −$262 | −$137 | $-6 | 0.20% | 0 | no | 6.4 |
| 2x | 25% band | **3.6%** | $1,164 | −$512 | −$182 | $-8 | 0.31% | 0 | no | 4.8 |
| 3x | 25% band | **3.5%** | $1,746 | −$1,011 | −$274 | $-13 | 0.52% | 0 | no | 3.1 |
| 5x | 25% band | **3.3%** | $2,911 | −$2,010 | −$457 | $-21 | 0.94% | 0 | no | 1.8 |
| 10x | 25% band | **2.7%** | $5,822 | −$4,511 | −$917 | $-42 | 2.03% | 0 | no | 0.8 |

### Whole period

| Leverage | Kept steady? | Net a year | Funding | Interest | Fees | Basis | Max drawdown | Days ≥ 5% down | Liquidated | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.9x | drifts | **7.9%** | $6,788 | −$0 | −$65 | $16 | 0.19% | 0 | no | 9.6 |
| 1.5x | drifts | **11.7%** | $11,315 | −$1,140 | −$109 | $29 | 0.31% | 0 | no | 8.8 |
| 2x | drifts | **14.2%** | $15,087 | −$2,593 | −$145 | $40 | 0.40% | 0 | no | 8.2 |
| 3x | drifts | **19.2%** | $22,631 | −$5,498 | −$217 | $60 | 0.58% | 0 | no | 7.6 |
| 5x | drifts | **28.7%** | $37,718 | −$11,308 | −$362 | $100 | 0.86% | 0 | no | 7.1 |
| 10x | drifts | **50.8%** | $75,437 | −$25,833 | −$725 | $199 | 1.45% | 0 | no | 6.8 |
| 0.9x | 25% band | **6.4%** | $5,668 | −$26 | −$195 | $1 | 0.13% | 0 | no | 10.8 |
| 1.5x | 25% band | **9.3%** | $9,431 | −$1,109 | −$353 | $18 | 0.22% | 0 | no | 9.5 |
| 2x | 25% band | **11.3%** | $12,762 | −$2,539 | −$477 | $24 | 0.30% | 0 | no | 8.7 |
| 3x | 25% band | **15.0%** | $19,576 | −$5,904 | −$590 | $9 | 0.46% | 0 | no | 7.8 |
| 5x | 25% band | **22.7%** | $34,569 | −$13,006 | −$1,206 | $-50 | 1.06% | 0 | no | 7.1 |
| 10x | 25% band | **45.9%** | $87,451 | −$40,289 | −$3,287 | $-51 | 2.72% | 0 | no | 6.3 |

## Borrowing cost stress: 1.5x the rate

### Apr 2025 – Mar 2026 (estimated funding)

| Leverage | Kept steady? | Net a year | Funding | Interest | Fees | Basis | Max drawdown | Days ≥ 5% down | Liquidated | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.9x | drifts | **11.1%** | $5,575 | −$0 | −$65 | $24 | 0.19% | 0 | no | 10.8 |
| 1.5x | drifts | **15.9%** | $9,293 | −$1,252 | −$109 | $41 | 0.31% | 0 | no | 9.7 |
| 2x | drifts | **19.1%** | $12,391 | −$2,761 | −$145 | $55 | 0.42% | 0 | no | 8.8 |
| 3x | drifts | **25.3%** | $18,586 | −$5,778 | −$217 | $83 | 0.61% | 0 | no | 8.0 |
| 5x | drifts | **37.9%** | $30,977 | −$11,814 | −$362 | $139 | 1.15% | 0 | no | 7.3 |
| 10x | drifts | **69.2%** | $61,954 | −$26,902 | −$725 | $277 | 3.12% | 0 | no | 6.9 |
| 0.9x | 25% band | **8.3%** | $4,295 | −$1 | −$136 | $14 | 0.13% | 0 | no | 11.5 |
| 1.5x | 25% band | **12.4%** | $7,073 | −$636 | −$270 | $32 | 0.22% | 0 | no | 10.3 |
| 2x | 25% band | **14.8%** | $9,510 | −$1,798 | −$364 | $49 | 0.33% | 0 | no | 9.3 |
| 3x | 25% band | **18.8%** | $14,411 | −$4,512 | −$561 | $53 | 0.87% | 0 | no | 8.0 |
| 5x | 25% band | **26.5%** | $24,661 | −$10,625 | −$883 | $83 | 2.94% | 0 | no | 6.8 |
| 10x | 25% band | **58.0%** | $60,206 | −$29,280 | −$2,163 | $231 | 6.70% | 39 | no | 6.3 |

### Apr 2026 – 2026-11-30 (estimated, then real)

| Leverage | Kept steady? | Net a year | Funding | Interest | Fees | Basis | Max drawdown | Days ≥ 5% down | Liquidated | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.9x | drifts | **3.7%** | $1,304 | −$0 | −$65 | $-7 | 0.13% | 0 | no | 11.9 |
| 1.5x | drifts | **4.0%** | $2,173 | −$732 | −$109 | $-12 | 0.23% | 0 | no | 7.8 |
| 2x | drifts | **3.8%** | $2,898 | −$1,485 | −$145 | $-14 | 0.32% | 0 | no | 5.6 |
| 3x | drifts | **3.4%** | $4,347 | −$2,992 | −$217 | $-22 | 0.60% | 0 | no | 3.3 |
| 5x | drifts | **2.5%** | $7,245 | −$6,005 | −$362 | $-37 | 1.22% | 0 | no | 1.5 |
| 10x | drifts | **0.5%** | $14,489 | −$13,538 | −$725 | $-72 | 3.27% | 0 | no | 0.2 |
| 0.9x | 25% band | **3.6%** | $1,303 | −$3 | −$101 | $-10 | 0.13% | 0 | no | 11.4 |
| 1.5x | 25% band | **3.8%** | $2,170 | −$728 | −$169 | $-14 | 0.23% | 0 | no | 7.3 |
| 2x | 25% band | **3.5%** | $2,893 | −$1,479 | −$225 | $-18 | 0.34% | 0 | no | 5.1 |
| 3x | 25% band | **3.0%** | $4,337 | −$2,977 | −$336 | $-33 | 0.64% | 0 | no | 2.9 |
| 5x | 25% band | **1.4%** | $6,808 | −$5,645 | −$645 | $-56 | 1.38% | 0 | no | 0.8 |
| 10x | 25% band | **-1.7%** | $13,492 | −$12,651 | −$1,298 | $-103 | 3.96% | 0 | no | -0.5 |

### 2026-08-26 – 2026-11-30 (real funding only)

| Leverage | Kept steady? | Net a year | Funding | Interest | Fees | Basis | Max drawdown | Days ≥ 5% down | Liquidated | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.9x | drifts | **3.5%** | $520 | −$0 | −$65 | $-5 | 0.12% | 0 | no | 10.6 |
| 1.5x | drifts | **3.0%** | $866 | −$359 | −$109 | $-5 | 0.20% | 0 | no | 5.7 |
| 2x | drifts | **2.2%** | $1,155 | −$722 | −$145 | $-7 | 0.27% | 0 | no | 3.1 |
| 3x | drifts | **0.4%** | $1,732 | −$1,449 | −$217 | $-11 | 0.48% | 0 | no | 0.4 |
| 5x | drifts | **-3.0%** | $2,887 | −$2,902 | −$362 | $-18 | 1.05% | 0 | no | -1.7 |
| 10x | drifts | **-11.1%** | $5,774 | −$6,536 | −$725 | $-35 | 3.04% | 0 | no | -3.4 |
| 0.9x | 25% band | **3.3%** | $524 | −$8 | −$82 | $-5 | 0.12% | 0 | no | 9.8 |
| 1.5x | 25% band | **2.6%** | $873 | −$394 | −$136 | $-6 | 0.24% | 0 | no | 4.6 |
| 2x | 25% band | **1.6%** | $1,165 | −$769 | −$183 | $-9 | 0.38% | 0 | no | 2.1 |
| 3x | 25% band | **-0.4%** | $1,748 | −$1,518 | −$273 | $-14 | 0.70% | 0 | no | -0.4 |
| 5x | 25% band | **-4.4%** | $2,915 | −$3,022 | −$458 | $-22 | 1.44% | 0 | no | -2.4 |
| 10x | 25% band | **-12.9%** | $5,773 | −$6,688 | −$821 | $-42 | 3.56% | 0 | no | -3.8 |

### Whole period

| Leverage | Kept steady? | Net a year | Funding | Interest | Fees | Basis | Max drawdown | Days ≥ 5% down | Liquidated | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.9x | drifts | **7.9%** | $6,788 | −$0 | −$65 | $16 | 0.19% | 0 | no | 9.6 |
| 1.5x | drifts | **11.0%** | $11,315 | −$1,740 | −$109 | $29 | 0.31% | 0 | no | 8.4 |
| 2x | drifts | **12.7%** | $15,087 | −$3,955 | −$145 | $40 | 0.42% | 0 | no | 7.5 |
| 3x | drifts | **16.1%** | $22,631 | −$8,383 | −$217 | $60 | 0.61% | 0 | no | 6.5 |
| 5x | drifts | **22.6%** | $37,718 | −$17,240 | −$362 | $100 | 1.43% | 0 | no | 5.8 |
| 10x | drifts | **38.0%** | $75,437 | −$39,383 | −$725 | $199 | 4.00% | 0 | no | 5.3 |
| 0.9x | 25% band | **6.4%** | $5,667 | −$39 | −$195 | $1 | 0.13% | 0 | no | 10.8 |
| 1.5x | 25% band | **8.7%** | $9,415 | −$1,665 | −$351 | $18 | 0.23% | 0 | no | 8.8 |
| 2x | 25% band | **9.8%** | $12,700 | −$3,789 | −$474 | $31 | 0.37% | 0 | no | 7.6 |
| 3x | 25% band | **11.7%** | $19,425 | −$8,636 | −$679 | $13 | 1.19% | 0 | no | 6.2 |
| 5x | 25% band | **14.7%** | $33,191 | −$19,222 | −$1,123 | $29 | 4.49% | 0 | no | 4.8 |
| 10x | 25% band | **28.8%** | $81,104 | −$52,186 | −$2,779 | $63 | 10.76% | 282 | no | 4.2 |

