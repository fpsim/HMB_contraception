# HMB Contraception Model

A modeling framework for analyzing the impact of hormonal IUD, oral contraceptive pills,
tranexamic acid and NSAIDs on heavy menstrual bleeding (HMB), which in turn affects
schooling attendance and anemia outcomes.

## Overview

This package extends [Starsim](https://github.com/starsimhub/starsim) and
[FPsim](https://github.com/fpsim/fpsim) to model heavy menstrual bleeding and
interventions to reduce it. The model tracks:

- Heavy menstrual bleeding states and transitions
- Care-seeking behaviour, and how it changes under demand-creation scenarios
- Treatment with NSAIDs, tranexamic acid, oral contraceptive pills and hormonal IUD
- Anemia among women with HMB
- Educational impacts of HMB
- Population-level outcomes

## Treatment model: weighted pool

Treatment assignment is **pool-based**, implemented in `interventions_pool.py` by the
`HMBPool` orchestrator.

When a woman seeks care she draws **once** from a weighted distribution across all four
treatments, rather than being walked through a fixed sequence. Options she is not eligible
for are zeroed out and the remaining weights are renormalized per person before the draw.
A woman is ineligible for a treatment if she has already tried it and it failed, or — for
Pill and hIUD — if she has fertility intent.

Access is controlled by a single global `prob_offer` gate, applied **once before** the
treatment draw, so it sets the fraction of care-seekers who receive any treatment at all.
With `prob_offer = 0.70`, 30% of seekers leave untreated. The relationship is simply:

```
P(woman gets treatment i) = prob_offer x tx_weight_i
```

where `tx_weights` are percentages of those *offered* treatment and sum to ~100.

> **Note:** this replaced an earlier sequential cascade (NSAID -> TXA -> Pill -> hIUD).
> The old implementation still exists as `interventions.py` / `HMBCascade` and is kept
> for reference and for the older `run_cascade.py` and `run_care_*_sensitivity.py`
> scripts, but it is **not** the current model. New work should use `HMBPool`.

### Pre/post intervention switching

`tx_weights`, `prob_offer` and the care-seeking parameters each have a `_pre` and `_post`
form, switching at `intv_year` (default 2026). Every simulation therefore runs **identical
status quo parameters** before the switch and diverges to scenario-specific parameters
after, which makes scenarios directly comparable against a common history.

Status quo (pre-2026): 10% ever-seek, 70% offered treatment, weights 50/25/25
NSAID/TXA/Pill, no hIUD.

### Care-seeking architecture

Care-seeking is layered, so that "access" and "readiness" can be varied independently:

| Layer | State | Meaning |
|---|---|---|
| 0 | `seektime` | Has she been symptomatic long enough to be "due" for care? |
| 1 | `ever_seeker` | Access gate — will she ever seek care at all? (`p_ever_seek`) |
| 2 | monthly arrival | Timing, with condition-specific rates for anemia and pain |
| 3 | `care_episodes` | Episode cap, default max 3 visits |

At the episode cap a woman either stops seeking care (90%) or is routed to hysterectomy
(`p_hysterectomy_at_cap`, 10%).

### Care treatment pathway

```mermaid
flowchart TD
    A[Heavy Menstrual Bleeding] --> S{Symptomatic long enough?<br/>Layer 0: seektime}
    S -->|No| Z[No treatment]
    S -->|Yes| B{Ever-seeker?<br/>Layer 1: p_ever_seek}
    B -->|No| Z
    B -->|Yes| C{Seeks care this month?<br/>Layer 2: monthly arrival}
    C -->|No| C
    C -->|Yes| D{Offered any treatment?<br/>prob_offer}

    D -->|No| Y[Visit used, untreated]
    D -->|Yes| E[Zero out ineligible options<br/>tried-and-failed, fertility intent]
    E --> F[Renormalize weights<br/>and draw ONE treatment]

    F --> G[On NSAID]
    F --> H[On TXA]
    F --> I[On Pill]
    F --> J[On hIUD]

    G --> K{Effective after 3 months?}
    H --> K
    I --> K
    J --> K

    K -->|No| L[Stop treatment<br/>mark as tried-and-failed]
    K -->|Yes| M{Adherent?}
    M -->|No| L
    M -->|Yes| N[Continue treatment]

    N --> O{Duration ends?}
    O -->|No| N
    O -->|Yes| P{Episode cap reached?<br/>Layer 3: max 3}
    L --> P
    Y --> P

    P -->|No| C
    P -->|Yes| Q{Hysterectomy?<br/>10%}
    Q -->|Yes| R[Hysterectomy]
    Q -->|No| T[Gave up seeking care]

    style A fill:#ffcccc
    style G fill:#ccffcc
    style H fill:#ccffcc
    style I fill:#ccffcc
    style J fill:#ccffcc
    style N fill:#ccffcc
    style Z fill:#ffeecc
    style T fill:#ffeecc
    style R fill:#ffddcc
```

### Default treatment parameters

| Treatment | Efficacy | Adherence | Fertility intent blocks? |
|---|---|---|---|
| NSAID | 0.33 | 0.80 | No |
| TXA | 0.45 | 0.70 | No |
| Pill | 0.59 | 0.80 | Yes |
| hIUD | 0.88 | 1.00 | Yes |

Effectiveness is assessed 3 months after starting (`time_to_assess`). Women whose
treatment stops can re-enter the pathway if HMB persists, subject to the episode cap, and
a treatment that worked is continued rather than being swapped.

## Repository structure

### Core modules

| File | Purpose |
|---|---|
| `menstruation.py` | HMB natural history and menstrual states |
| `education.py` | Schooling module |
| `interventions_pool.py` | **Current treatment model** — `HMBPool`, `HMBCounterfactual` |
| `analyzers.py` | Result tracking, incl. `track_hmb_anemia` |
| `utils.py` | Shared helpers |
| `interventions.py` | *Legacy* sequential cascade (`HMBCascade`) — superseded |

### Analysis scripts

Run these from the repository root; they use bare imports and write output to paths
relative to the working directory.

| Script | What it does | Output |
|---|---|---|
| `run_scenarios.py` | 3 care-seeking levels (10/20/35% ever-seek) x 3 hIUD uptake levels, plus counterfactual | `figures_scenarios/`, `results_scenarios/` |
| `run_scenarios_care_hiud.py` | Counterfactual + 6 interventions (3 care levels x with/without 40% hIUD), all at 90% offer rate | `figures_scenarios/care_hiud/` |
| `stats_interventions2.py` | Treatment usage: care visits, treatment mix, durations, person-months | `figures_treatment_usage/` |
| `run_anemia_risk_sensitivity.py` | Sensitivity to RR of anemia given HMB (3 levels) x hIUD uptake (3 levels) | `figures_anemia_sa/` |
| `SA_episode_cap.py` | Sensitivity to the Layer 3 episode cap | `figures_episode_sa/` |
| `calibrate_p_hmb.py` | Calibrates HMB prevalence so that under status quo treatment, observed prevalence is ~48% | — |

Figures and results are gitignored and not committed.

Typical settings across the scenario scripts: 10 seeds, 2017-2035, intervention year 2026,
`n_agents=10000` scaled to a total population of 55M.

## Getting started

This is a set of analysis scripts, not a library — there is nothing to import from
elsewhere. Clone the repository, install the dependencies, and run the scripts from the
repository root:

```bash
git clone https://github.com/fpsim/HMB_contraception.git
cd HMB_contraception
pip install -r requirements.txt
```

Then run any of the analysis scripts listed above, for example:

```bash
python run_scenarios.py
```

**Run from the repository root.** The scripts use bare imports (`from interventions_pool
import HMBPool`) and write their output to paths relative to the working directory, so
they will not work from another folder.

To run the tests, you will also need `pytest`:

```bash
pip install pytest
pytest tests/
```

## Requirements

- Python 3.9-3.13
- starsim, fpsim
- numpy, pandas, sciris, matplotlib, seaborn

## Usage

### Running a pool simulation

```python
import fpsim as fp
import sciris as sc
from menstruation import Menstruation
from education import Education
from interventions_pool import HMBPool
from analyzers import track_hmb_anemia

pool = HMBPool(pars=dict(
    intv_year=2026,

    # Status quo before 2026
    prob_offer_pre=0.70,
    tx_weights_pre=sc.objdict(nsaid=0.50, txa=0.25, pill=0.25, hiud=0.0),

    # Scenario after 2026: more access, hIUD available
    prob_offer_post=0.90,
    tx_weights_post=sc.objdict(nsaid=27.78, txa=13.89, pill=13.89, hiud=44.44),
    care_behavior_post=sc.objdict(
        p_ever_seek=0.20,
        p_monthly_first=1/36,
        p_monthly_first_anemic=1/12,
        p_monthly_first_pain=1/24,
        p_monthly_repeat=1/6,
    ),
))

sim = fp.Sim(
    start=2017,
    stop=2035,
    n_agents=10000,
    total_pop=55_000_000,
    location='kenya',
    education_module=Education(),
    connectors=[Menstruation()],
    interventions=[pool],
    analyzers=[track_hmb_anemia()],
)
sim.run()
```

### Counterfactual

`HMBCounterfactual` subclasses `HMBPool` and holds status quo parameters throughout, so it
never switches at `intv_year`. Use it as the comparison arm:

```python
from interventions_pool import HMBCounterfactual

cf = HMBCounterfactual()
```

### Convenience builder

`interventions_pool.make_pool_sim(seed=0, pool_pars=None, counterfactual=False)` builds a
configured sim directly, which is what the scenario scripts use internally.
