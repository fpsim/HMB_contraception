"""
Care-seeking and hIUD uptake scenarios (NEW)

Structure:
- 1 counterfactual (10% care, 70% offer, no hIUD) - stays same throughout
- 6 interventions (3 care levels × 2 hIUD options)

Pre-2026: ALL scenarios run status quo (10% care, 70% offer, no hIUD)
Post-2026: Each scenario switches to its intervention parameters

Care levels: 20%, 30%, 40%
hIUD options: Without (0%) and With (40%)
All interventions: 90% treatment offer rate
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import fpsim as fp
import os
import matplotlib.pyplot as plt

from menstruation import Menstruation
from education import Education
from interventions_pool import HMBPool
from analyzers import track_hmb_anemia

# Output folders
PLOTFOLDER = 'figures_scenarios/care_hiud/'
OUTFOLDER = 'results_scenarios/care_hiud/'
for d in [PLOTFOLDER, OUTFOLDER]:
    os.makedirs(d, exist_ok=True)

# Settings
P_BASE = 0.215
P_HMB_PRONE = 0.53
RR_MID = 1.73
N_SEEDS = 10
START = 2017
STOP = 2035
INTV_YEAR = 2026
PLOT_START = 2020

# Pre-intervention parameters (same for ALL scenarios until 2026)
CARE_PRE = sc.objdict(
    p_ever_seek=0.10,
    p_monthly_first=1/36,
    p_monthly_first_anemic=1/12,
    p_monthly_first_pain=1/24,
    p_monthly_repeat=1/6,
)

TX_WEIGHTS_PRE = sc.objdict(nsaid=50.0, txa=25.0, pill=25.0, hiud=0.0)
PROB_OFFER_PRE = 0.70

# Plotting order: group by hIUD status, then by care level
PLOT_ORDER = [
    'care20_no_hiud', 'care30_no_hiud', 'care40_no_hiud', 'care50_no_hiud',
    'care20_with_hiud', 'care30_with_hiud', 'care40_with_hiud', 'care50_with_hiud',
]

# Post-intervention scenario definitions
SCENARIOS = {
    'care20_no_hiud': {
        'label': '20% care, no hIUD',
        'care': sc.objdict(
            p_ever_seek=0.20,
            p_monthly_first=1/36,
            p_monthly_first_anemic=1/12,
            p_monthly_first_pain=1/24,
            p_monthly_repeat=1/6,
        ),
        'prob_offer': 0.90,
        'tx_weights': sc.objdict(nsaid=50.0, txa=25.0, pill=25.0, hiud=0.0),
        'color': '#90EE90',
    },
    'care20_with_hiud': {
        'label': '20% care + 40% hIUD',
        'care': sc.objdict(
            p_ever_seek=0.20,
            p_monthly_first=1/36,
            p_monthly_first_anemic=1/12,
            p_monthly_first_pain=1/24,
            p_monthly_repeat=1/6,
        ),
        'prob_offer': 0.90,
        'tx_weights': sc.objdict(nsaid=27.78, txa=13.89, pill=13.89, hiud=44.44),
        'color': '#228B22',
    },
    'care30_no_hiud': {
        'label': '30% care, no hIUD',
        'care': sc.objdict(
            p_ever_seek=0.30,
            p_monthly_first=1/36,
            p_monthly_first_anemic=1/12,
            p_monthly_first_pain=1/24,
            p_monthly_repeat=1/6,
        ),
        'prob_offer': 0.90,
        'tx_weights': sc.objdict(nsaid=50.0, txa=25.0, pill=25.0, hiud=0.0),
        'color': '#87CEEB',
    },
    'care30_with_hiud': {
        'label': '30% care + 40% hIUD',
        'care': sc.objdict(
            p_ever_seek=0.30,
            p_monthly_first=1/36,
            p_monthly_first_anemic=1/12,
            p_monthly_first_pain=1/24,
            p_monthly_repeat=1/6,
        ),
        'prob_offer': 0.90,
        'tx_weights': sc.objdict(nsaid=27.78, txa=13.89, pill=13.89, hiud=44.44),
        'color': '#1E90FF',
    },
    'care40_no_hiud': {
        'label': '40% care, no hIUD',
        'care': sc.objdict(
            p_ever_seek=0.40,
            p_monthly_first=1/36,
            p_monthly_first_anemic=1/12,
            p_monthly_first_pain=1/24,
            p_monthly_repeat=1/6,
        ),
        'prob_offer': 0.90,
        'tx_weights': sc.objdict(nsaid=50.0, txa=25.0, pill=25.0, hiud=0.0),
        'color': '#FFB6C1',
    },
    'care40_with_hiud': {
        'label': '40% care + 40% hIUD',
        'care': sc.objdict(
            p_ever_seek=0.40,
            p_monthly_first=1/36,
            p_monthly_first_anemic=1/12,
            p_monthly_first_pain=1/24,
            p_monthly_repeat=1/6,
        ),
        'prob_offer': 0.90,
        'tx_weights': sc.objdict(nsaid=27.78, txa=13.89, pill=13.89, hiud=44.44),
        'color': '#FF1493',
    },
    'care50_no_hiud': {
        'label': '50% care, no hIUD',
        'care': sc.objdict(
            p_ever_seek=0.50,
            p_monthly_first=1/36,
            p_monthly_first_anemic=1/12,
            p_monthly_first_pain=1/24,
            p_monthly_repeat=1/6,
        ),
        'prob_offer': 0.90,
        'tx_weights': sc.objdict(nsaid=50.0, txa=25.0, pill=25.0, hiud=0.0),
        'color': '#FFD700',
    },
    'care50_with_hiud': {
        'label': '50% care + 40% hIUD',
        'care': sc.objdict(
            p_ever_seek=0.50,
            p_monthly_first=1/36,
            p_monthly_first_anemic=1/12,
            p_monthly_first_pain=1/24,
            p_monthly_repeat=1/6,
        ),
        'prob_offer': 0.90,
        'tx_weights': sc.objdict(nsaid=27.78, txa=13.89, pill=13.89, hiud=44.44),
        'color': '#FF8C00',
    },
}


def rr_to_logistic_coeff(rr, p_base=P_BASE):
    """Convert relative risk to logistic coefficient"""
    p_hmb = np.clip(p_base * rr, 1e-6, 1 - 1e-6)
    return (-np.log(1 / p_hmb - 1)) - (-np.log(1 / p_base - 1))


def make_menstruation():
    """Create menstruation module"""
    coeff = rr_to_logistic_coeff(RR_MID)
    return Menstruation(pars={
        'p_hmb_prone': ss.bernoulli(p=P_HMB_PRONE),
        'hmb_seq': sc.objdict(
            poor_mh=sc.objdict(base=0.4, hmb=1.0),
            anemic=sc.objdict(base=P_BASE, hmb=coeff),
            pain=sc.objdict(base=0.1, hmb=3.36),
        )
    })


def make_intervention(scenario_key):
    """
    Build intervention for a scenario.
    Pre-2026: status quo. Post-2026: scenario-specific.
    """
    scenario = SCENARIOS[scenario_key]

    return HMBPool(pars=dict(
        year=START,
        intv_year=INTV_YEAR,

        care_behavior_pre=CARE_PRE,
        care_behavior_post=scenario['care'],

        prob_offer_pre=PROB_OFFER_PRE,
        prob_offer_post=scenario['prob_offer'],

        tx_weights_pre=TX_WEIGHTS_PRE,
        tx_weights_post=scenario['tx_weights'],

        nsaid=sc.objdict(efficacy=0.33, adherence=0.80),
        txa=sc.objdict(efficacy=0.45, adherence=0.70),
        pill=sc.objdict(efficacy=0.59, adherence=0.80),
        hiud=sc.objdict(efficacy=0.88, adherence=1.00),
    ))


def make_counterfactual():
    """Counterfactual: status quo throughout (no change at 2026)"""
    return HMBPool(pars=dict(
        year=START,
        intv_year=INTV_YEAR,

        care_behavior_pre=CARE_PRE,
        care_behavior_post=CARE_PRE,

        prob_offer_pre=PROB_OFFER_PRE,
        prob_offer_post=PROB_OFFER_PRE,

        tx_weights_pre=TX_WEIGHTS_PRE,
        tx_weights_post=TX_WEIGHTS_PRE,

        nsaid=sc.objdict(efficacy=0.33, adherence=0.80),
        txa=sc.objdict(efficacy=0.45, adherence=0.70),
        pill=sc.objdict(efficacy=0.59, adherence=0.80),
        hiud=sc.objdict(efficacy=0.88, adherence=1.00),
    ))


def make_sim(scenario_key, seed=0):
    """Create simulation for specified scenario"""
    mens = make_menstruation()
    edu = Education()

    if scenario_key == 'counterfactual':
        intervention = make_counterfactual()
    else:
        intervention = make_intervention(scenario_key)

    return fp.Sim(
        start=START, stop=STOP,
        n_agents=10000, total_pop=55_000_000,
        location='kenya',
        education_module=edu,
        connectors=[mens],
        interventions=[intervention],
        analyzers=[track_hmb_anemia()],
        rand_seed=seed, verbose=0,
    )


def _annualize(monthly_arr, how='sum'):
    """Convert monthly to annual data"""
    arr = np.asarray(monthly_arr)
    n_y = len(arr) // 12
    arr = arr[:12 * n_y].reshape(n_y, 12)
    return arr.sum(axis=1) if how == 'sum' else arr[:, -1]


def run_all_scenarios():
    """Run all scenarios"""
    raw = {}

    print("="*80)
    print("RUNNING CARE-SEEKING + hIUD SCENARIOS")
    print("="*80)
    print("\nPre-2026: All scenarios use status quo (10% care, 70% offer, no hIUD)")
    print("Post-2026: Scenarios switch to intervention parameters\n")

    # Run counterfactual
    print("Counterfactual (status quo)")
    print("-"*80)
    raw['counterfactual'] = {
        'hmb_prev_monthly': [],
        'anemia_hmb_monthly': [],
        'anemia_total_monthly': [],
        'n_menstruating_monthly': [],
        'hmb_prev_annual': [],
        'anemia_hmb_annual': [],
        'anemia_total_annual': [],
        'n_menstruating_annual': [],
    }

    for seed in range(N_SEEDS):
        print(f"  Seed {seed}...", end=" ", flush=True)
        sim = make_sim('counterfactual', seed=seed)
        sim.run()

        # Monthly data
        hmb_prev = np.asarray(sim.results.menstruation['hmb_prev'])
        anemia_hmb = np.asarray(sim.results.track_hmb_anemia['n_anemia_with_hmb'])
        anemia_total = np.asarray(sim.results.track_hmb_anemia['n_anemia_total'])
        n_menst = np.asarray(sim.results.menstruation['n_menstruating'])

        raw['counterfactual']['hmb_prev_monthly'].append(hmb_prev)
        raw['counterfactual']['anemia_hmb_monthly'].append(anemia_hmb)
        raw['counterfactual']['anemia_total_monthly'].append(anemia_total)
        raw['counterfactual']['n_menstruating_monthly'].append(n_menst)

        # Annual data
        raw['counterfactual']['hmb_prev_annual'].append(_annualize(hmb_prev, how='last'))
        raw['counterfactual']['anemia_hmb_annual'].append(_annualize(anemia_hmb, how='sum'))
        raw['counterfactual']['anemia_total_annual'].append(_annualize(anemia_total, how='sum'))
        raw['counterfactual']['n_menstruating_annual'].append(_annualize(n_menst, how='last'))

        print("done")

    # Run intervention scenarios
    for scenario_key, scenario_info in SCENARIOS.items():
        print(f"\n{scenario_info['label']}")
        print("-"*80)

        raw[scenario_key] = {
            'hmb_prev_monthly': [],
            'anemia_hmb_monthly': [],
            'anemia_total_monthly': [],
            'n_menstruating_monthly': [],
            'hmb_prev_annual': [],
            'anemia_hmb_annual': [],
            'anemia_total_annual': [],
            'n_menstruating_annual': [],
        }

        for seed in range(N_SEEDS):
            print(f"  Seed {seed}...", end=" ", flush=True)
            sim = make_sim(scenario_key, seed=seed)
            sim.run()

            # Monthly data
            hmb_prev = np.asarray(sim.results.menstruation['hmb_prev'])
            anemia_hmb = np.asarray(sim.results.track_hmb_anemia['n_anemia_with_hmb'])
            anemia_total = np.asarray(sim.results.track_hmb_anemia['n_anemia_total'])
            n_menst = np.asarray(sim.results.menstruation['n_menstruating'])

            raw[scenario_key]['hmb_prev_monthly'].append(hmb_prev)
            raw[scenario_key]['anemia_hmb_monthly'].append(anemia_hmb)
            raw[scenario_key]['anemia_total_monthly'].append(anemia_total)
            raw[scenario_key]['n_menstruating_monthly'].append(n_menst)

            # Annual data
            raw[scenario_key]['hmb_prev_annual'].append(_annualize(hmb_prev, how='last'))
            raw[scenario_key]['anemia_hmb_annual'].append(_annualize(anemia_hmb, how='sum'))
            raw[scenario_key]['anemia_total_annual'].append(_annualize(anemia_total, how='sum'))
            raw[scenario_key]['n_menstruating_annual'].append(_annualize(n_menst, how='last'))

            print("done")

    # Save results
    sc.save(OUTFOLDER + 'care_hiud_raw.obj', raw)
    print(f"\n✓ Saved: {OUTFOLDER}care_hiud_raw.obj")

    return raw


def compute_pct_reduction(raw, scenario_key, outcome='hmb_prev_monthly'):
    """Compute % reduction vs counterfactual with CI"""
    cf = np.array(raw['counterfactual'][outcome])
    intv = np.array(raw[scenario_key][outcome])

    # Avoid division by zero
    cf = np.where(cf == 0, 1e-9, cf)

    pct = ((cf - intv) / cf) * 100

    mean = pct.mean(axis=0)
    lower = np.percentile(pct, 2.5, axis=0)
    upper = np.percentile(pct, 97.5, axis=0)

    return {'mean': mean, 'lower': lower, 'upper': upper}


def plot_trajectories(raw, years_monthly):
    """Plot HMB prevalence and anemia trajectories"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Mask for pre-intervention period
    pre_intv_mask = years_monthly < INTV_YEAR

    # Panel 1: HMB prevalence
    ax = axes[0]

    # Counterfactual
    cf_data = np.array(raw['counterfactual']['hmb_prev_monthly'])
    cf_mean = cf_data.mean(axis=0)
    cf_lower = np.percentile(cf_data, 2.5, axis=0)
    cf_upper = np.percentile(cf_data, 97.5, axis=0)

    ax.plot(years_monthly, cf_mean, color='#6c757d', lw=3, label='Status quo', linestyle='--')
    ax.fill_between(years_monthly, cf_lower, cf_upper, color='#6c757d', alpha=0.2)

    # Interventions (only show from 2026 onwards)
    for key, scenario in SCENARIOS.items():
        data = np.array(raw[key]['hmb_prev_monthly'])
        mean = data.mean(axis=0)
        lower = np.percentile(data, 2.5, axis=0)
        upper = np.percentile(data, 97.5, axis=0)

        # Mask pre-intervention data
        mean_masked = np.where(pre_intv_mask, np.nan, mean)
        lower_masked = np.where(pre_intv_mask, np.nan, lower)
        upper_masked = np.where(pre_intv_mask, np.nan, upper)

        ax.plot(years_monthly, mean_masked, color=scenario['color'], lw=2.5, label=scenario['label'], alpha=0.9)
        ax.fill_between(years_monthly, lower_masked, upper_masked, color=scenario['color'], alpha=0.15)

    ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5, alpha=0.5)
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('HMB Prevalence', fontsize=12, fontweight='bold')
    ax.set_title('HMB Prevalence by Scenario', fontsize=14, fontweight='bold')
    ax.set_xlim([PLOT_START, STOP])
    ax.set_ylim([0, 0.6])
    ax.legend(frameon=True, fontsize=9, loc='best', ncol=2)
    ax.grid(alpha=0.3, ls=':')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel 2: Anemia in HMB women
    ax = axes[1]

    # Counterfactual
    cf_data = np.array(raw['counterfactual']['anemia_hmb_monthly'])
    cf_mean = cf_data.mean(axis=0)
    cf_lower = np.percentile(cf_data, 2.5, axis=0)
    cf_upper = np.percentile(cf_data, 97.5, axis=0)

    ax.plot(years_monthly, cf_mean, color='#6c757d', lw=3, label='Status quo', linestyle='--')
    ax.fill_between(years_monthly, cf_lower, cf_upper, color='#6c757d', alpha=0.2)

    # Interventions (only show from 2026 onwards)
    for key, scenario in SCENARIOS.items():
        data = np.array(raw[key]['anemia_hmb_monthly'])
        mean = data.mean(axis=0)
        lower = np.percentile(data, 2.5, axis=0)
        upper = np.percentile(data, 97.5, axis=0)

        # Mask pre-intervention data
        mean_masked = np.where(pre_intv_mask, np.nan, mean)
        lower_masked = np.where(pre_intv_mask, np.nan, lower)
        upper_masked = np.where(pre_intv_mask, np.nan, upper)

        ax.plot(years_monthly, mean_masked, color=scenario['color'], lw=2.5, label=scenario['label'], alpha=0.9)
        ax.fill_between(years_monthly, lower_masked, upper_masked, color=scenario['color'], alpha=0.15)

    ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5, alpha=0.5)
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Anemia Cases (HMB women)', fontsize=12, fontweight='bold')
    ax.set_title('Anemia Among HMB Women by Scenario', fontsize=14, fontweight='bold')
    ax.set_xlim([PLOT_START, STOP])
    ax.legend(frameon=True, fontsize=9, loc='best', ncol=2)
    ax.grid(alpha=0.3, ls=':')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    sc.SIticks(ax=ax)

    plt.tight_layout()
    plt.savefig(PLOTFOLDER + 'trajectories_all.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {PLOTFOLDER}trajectories_all.png")
    plt.close()


def plot_pct_reduction(raw, years_monthly):
    """Plot % reduction vs counterfactual"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    post_mask = years_monthly >= INTV_YEAR

    # Panel 1: HMB prevalence % reduction
    ax = axes[0]
    for key in PLOT_ORDER:
        scenario = SCENARIOS[key]
        s = compute_pct_reduction(raw, key, outcome='hmb_prev_monthly')
        mean = np.where(post_mask, s['mean'], np.nan)
        lower = np.where(post_mask, s['lower'], np.nan)
        upper = np.where(post_mask, s['upper'], np.nan)

        ax.plot(years_monthly, mean, color=scenario['color'], lw=2.5, label=scenario['label'])
        ax.fill_between(years_monthly, lower, upper, color=scenario['color'], alpha=0.15)

    ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5, alpha=0.5)
    ax.axhline(0, color='k', ls='-', lw=1, alpha=0.3)
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('% Reduction vs Status Quo', fontsize=12, fontweight='bold')
    ax.set_title('HMB Prevalence: % Reduction', fontsize=14, fontweight='bold')
    ax.set_xlim([PLOT_START, STOP])
    ax.set_ylim([0, 25])
    ax.legend(frameon=True, fontsize=9, loc='best', ncol=2)
    ax.grid(alpha=0.3, ls=':')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel 2: Anemia % reduction
    ax = axes[1]
    for key in PLOT_ORDER:
        scenario = SCENARIOS[key]
        s = compute_pct_reduction(raw, key, outcome='anemia_hmb_monthly')
        mean = np.where(post_mask, s['mean'], np.nan)
        lower = np.where(post_mask, s['lower'], np.nan)
        upper = np.where(post_mask, s['upper'], np.nan)

        ax.plot(years_monthly, mean, color=scenario['color'], lw=2.5, label=scenario['label'])
        ax.fill_between(years_monthly, lower, upper, color=scenario['color'], alpha=0.15)

    ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5, alpha=0.5)
    ax.axhline(0, color='k', ls='-', lw=1, alpha=0.3)
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('% Reduction vs Status Quo', fontsize=12, fontweight='bold')
    ax.set_title('Anemia (HMB women): % Reduction', fontsize=14, fontweight='bold')
    ax.set_xlim([PLOT_START, STOP])
    ax.set_ylim([0, 25])
    ax.legend(frameon=True, fontsize=9, loc='best', ncol=2)
    ax.grid(alpha=0.3, ls=':')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(PLOTFOLDER + 'pct_reduction_all.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {PLOTFOLDER}pct_reduction_all.png")
    plt.close()


def plot_cumulative_impact(raw, years_annual):
    """Plot cumulative impact (2026-2035)"""
    post_mask = years_annual >= INTV_YEAR

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Calculate cumulative impacts
    scenario_names = []
    hmb_averted = []
    anemia_averted = []

    cf_n_menst = np.array(raw['counterfactual']['n_menstruating_annual'])
    cf_prev = np.array(raw['counterfactual']['hmb_prev_annual'])
    cf_anemia = np.array(raw['counterfactual']['anemia_hmb_annual'])

    for key in PLOT_ORDER:
        # HMB cases averted (using dynamic population)
        intv_prev = np.array(raw[key]['hmb_prev_annual'])
        intv_n_menst = np.array(raw[key]['n_menstruating_annual'])

        cf_hmb = cf_prev * cf_n_menst
        intv_hmb = intv_prev * intv_n_menst

        hmb_diff = (cf_hmb - intv_hmb)[:, post_mask]
        cumulative_hmb = np.sum(hmb_diff, axis=1)  # Already in person-years (annual data)

        # Anemia averted
        intv_anemia = np.array(raw[key]['anemia_hmb_annual'])
        anemia_diff = (cf_anemia - intv_anemia)[:, post_mask]
        cumulative_anemia = np.sum(anemia_diff, axis=1) / 12  # Convert woman-months to person-years

        scenario_names.append(SCENARIOS[key]['label'])
        hmb_averted.append(cumulative_hmb.mean() / 1e6)
        anemia_averted.append(cumulative_anemia.mean() / 1e6)

    # Panel 1: HMB cases averted
    ax = axes[0]
    x = np.arange(len(scenario_names))
    colors = [SCENARIOS[k]['color'] for k in PLOT_ORDER]

    bars = ax.bar(x, hmb_averted, color=colors, edgecolor='black', linewidth=1.5)

    for i, (bar, val) in enumerate(zip(bars, hmb_averted)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{val:.1f}M', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel('Cumulative HMB Cases Averted (M person-years)',
                  fontsize=12, fontweight='bold')
    ax.set_title('Cumulative HMB Cases Averted (2026-2035)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names, rotation=45, ha='right', fontsize=9)
    ax.grid(alpha=0.3, ls=':', axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim([0, max(hmb_averted) * 1.2])

    # Panel 2: Anemia cases averted
    ax = axes[1]
    bars = ax.bar(x, anemia_averted, color=colors, edgecolor='black', linewidth=1.5)

    for i, (bar, val) in enumerate(zip(bars, anemia_averted)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.2f}M', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel('Cumulative Anemia Averted (M person-years)',
                  fontsize=12, fontweight='bold')
    ax.set_title('Cumulative Anemia Averted Among HMB Women (2026-2035)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names, rotation=45, ha='right', fontsize=9)
    ax.grid(alpha=0.3, ls=':', axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim([0, max(anemia_averted) * 1.2])

    plt.tight_layout()
    plt.savefig(PLOTFOLDER + 'cumulative_impact.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {PLOTFOLDER}cumulative_impact.png")
    plt.close()


def plot_cumulative_averted_barplot(raw, years_annual):
    """Bar plot showing cumulative cases averted (HMB and anemia) with 95% CI.
    Compares each scenario against status quo from 2026-2035."""
    post_mask = years_annual >= INTV_YEAR

    # Prepare data structures
    scenario_keys = PLOT_ORDER
    n_scenarios = len(scenario_keys)

    hmb_cumulative = []
    hmb_ci_lower = []
    hmb_ci_upper = []
    anemia_cumulative = []
    anemia_ci_lower = []
    anemia_ci_upper = []
    labels = []
    colors = []

    # Calculate cumulative averted for each scenario
    for key in scenario_keys:
        # HMB prevalence: convert to absolute numbers using DYNAMIC population
        cf_hmb_prev = np.array(raw['counterfactual']['hmb_prev_annual'])
        intv_hmb_prev = np.array(raw[key]['hmb_prev_annual'])

        # Get model's actual menstruating population
        cf_n_menst = np.array(raw['counterfactual']['n_menstruating_annual'])
        intv_n_menst = np.array(raw[key]['n_menstruating_annual'])

        # Convert prevalence to person-years using time-varying population
        cf_hmb_cases = cf_hmb_prev * cf_n_menst
        intv_hmb_cases = intv_hmb_prev * intv_n_menst

        # Calculate averted person-years
        hmb_averted_per_year = cf_hmb_cases - intv_hmb_cases
        hmb_cumulative_per_seed = np.sum(hmb_averted_per_year[:, post_mask], axis=1)

        hmb_cumulative.append(np.mean(hmb_cumulative_per_seed))
        hmb_ci_lower.append(np.percentile(hmb_cumulative_per_seed, 2.5))
        hmb_ci_upper.append(np.percentile(hmb_cumulative_per_seed, 97.5))

        # Anemia: convert from woman-months to person-years
        cf_anemia = np.array(raw['counterfactual']['anemia_hmb_annual'])
        intv_anemia = np.array(raw[key]['anemia_hmb_annual'])

        anemia_averted_per_year = (cf_anemia - intv_anemia) / 12
        anemia_cumulative_per_seed = np.sum(anemia_averted_per_year[:, post_mask], axis=1)

        anemia_cumulative.append(np.mean(anemia_cumulative_per_seed))
        anemia_ci_lower.append(np.percentile(anemia_cumulative_per_seed, 2.5))
        anemia_ci_upper.append(np.percentile(anemia_cumulative_per_seed, 97.5))

        # Labels and colors
        labels.append(SCENARIOS[key]['label'])
        colors.append(SCENARIOS[key]['color'])

    # Convert to millions for plotting
    hmb_cumulative = np.array(hmb_cumulative) / 1e6
    hmb_ci_lower = np.array(hmb_ci_lower) / 1e6
    hmb_ci_upper = np.array(hmb_ci_upper) / 1e6
    anemia_cumulative = np.array(anemia_cumulative) / 1e6
    anemia_ci_lower = np.array(anemia_ci_lower) / 1e6
    anemia_ci_upper = np.array(anemia_ci_upper) / 1e6

    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(f'Cumulative Cases Averted vs Status Quo ({INTV_YEAR}–{STOP})\n'
                 f'Mid RR ({RR_MID})', fontsize=14, fontweight='bold')

    x = np.arange(n_scenarios)
    width = 0.7

    # Plot HMB cases averted
    ax = axes[0]
    bars = ax.bar(x, hmb_cumulative, width, color=colors, edgecolor='black', linewidth=1)
    ax.errorbar(x, hmb_cumulative,
                yerr=[hmb_cumulative - hmb_ci_lower, hmb_ci_upper - hmb_cumulative],
                fmt='none', ecolor='black', capsize=4, linewidth=1.5)
    ax.set_xlabel('Scenario', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cumulative HMB Person-Years Averted (millions)', fontsize=12, fontweight='bold')
    ax.set_title('HMB Burden Averted', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3, ls=':', axis='y')
    sc.SIticks(ax=ax)

    # Plot anemia person-years averted
    ax = axes[1]
    bars = ax.bar(x, anemia_cumulative, width, color=colors, edgecolor='black', linewidth=1)
    ax.errorbar(x, anemia_cumulative,
                yerr=[anemia_cumulative - anemia_ci_lower, anemia_ci_upper - anemia_cumulative],
                fmt='none', ecolor='black', capsize=4, linewidth=1.5)
    ax.set_xlabel('Scenario', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cumulative Anemia Person-Years Averted (millions)', fontsize=12, fontweight='bold')
    ax.set_title('Anemia Among HMB Women Averted', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3, ls=':', axis='y')
    sc.SIticks(ax=ax)

    plt.tight_layout()
    plt.savefig(PLOTFOLDER + 'cumulative_averted_barplot.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {PLOTFOLDER}cumulative_averted_barplot.png")
    plt.close()


def calculate_anemia_impact_fraction(raw, years_annual):
    """Calculate anemia averted as % of total burden"""
    post_mask = years_annual >= INTV_YEAR

    print("\n" + "="*80)
    print("ANEMIA IMPACT AS % OF TOTAL BURDEN")
    print("="*80)

    results = []

    # Get counterfactual anemia burden
    cf_anemia_hmb = np.array(raw['counterfactual']['anemia_hmb_annual'])
    cf_anemia_total = np.array(raw['counterfactual']['anemia_total_annual'])

    # Convert to person-years
    cf_anemia_hmb_py = cf_anemia_hmb / 12
    cf_anemia_total_py = cf_anemia_total / 12

    for key in PLOT_ORDER:
        scenario = SCENARIOS[key]
        # Get intervention anemia
        intv_anemia_hmb = np.array(raw[key]['anemia_hmb_annual'])
        intv_anemia_hmb_py = intv_anemia_hmb / 12

        # Cumulative anemia averted (2026-2035)
        anemia_averted_per_year = cf_anemia_hmb_py - intv_anemia_hmb_py
        cumulative_averted = np.sum(anemia_averted_per_year[:, post_mask], axis=1)

        # Mean and CI
        mean_averted = cumulative_averted.mean()
        ci_averted = np.percentile(cumulative_averted, [2.5, 97.5])

        # Total anemia burden in counterfactual (2026-2035)
        total_anemia_hmb = np.sum(cf_anemia_hmb_py[:, post_mask], axis=1).mean()
        total_anemia_all = np.sum(cf_anemia_total_py[:, post_mask], axis=1).mean()

        # Calculate percentages
        pct_of_hmb_anemia = (mean_averted / total_anemia_hmb) * 100
        pct_of_all_anemia = (mean_averted / total_anemia_all) * 100

        results.append({
            'Scenario': scenario['label'],
            'Anemia averted (M)': f'{mean_averted/1e6:.2f}',
            'Anemia averted (95% CI)': f'({ci_averted[0]/1e6:.2f}-{ci_averted[1]/1e6:.2f})',
            '% of HMB-anemia': f'{pct_of_hmb_anemia:.1f}%',
            '% of all anemia': f'{pct_of_all_anemia:.1f}%',
        })

    # Create DataFrame
    df = pd.DataFrame(results)

    print("\n" + "="*100)
    print("ANEMIA IMPACT TABLE")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100)

    # Save to CSV
    df.to_csv(OUTFOLDER + 'anemia_impact_as_percent_burden.csv', index=False)
    print(f"\n✓ Saved: {OUTFOLDER}anemia_impact_as_percent_burden.csv")

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    scenarios = [r['Scenario'] for r in results]
    pct_hmb_list = [float(r['% of HMB-anemia'].rstrip('%')) for r in results]
    pct_all_list = [float(r['% of all anemia'].rstrip('%')) for r in results]

    short_labels = [s.replace('care', '').replace(' + 40% hIUD', '+hIUD').replace(', no hIUD', '').strip() for s in scenarios]
    colors = [SCENARIOS[k]['color'] for k in PLOT_ORDER]

    # Panel 1: % of HMB-anemia
    ax = axes[0]
    bars = ax.bar(range(len(scenarios)), pct_hmb_list, color=colors, edgecolor='black', linewidth=1)

    ax.set_ylabel('% of anemia in HMB women averted', fontsize=12, fontweight='bold')
    ax.set_title('Impact Among HMB Women\n(Targeted population)', fontsize=13, fontweight='bold')
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(short_labels, fontsize=9, rotation=45, ha='right')
    ax.set_ylim([0, max(pct_hmb_list) * 1.2])
    ax.grid(alpha=0.3, ls=':', axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for i, (bar, val) in enumerate(zip(bars, pct_hmb_list)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Panel 2: % of all anemia
    ax = axes[1]
    bars = ax.bar(range(len(scenarios)), pct_all_list, color=colors, edgecolor='black', linewidth=1)

    ax.set_ylabel('% of total anemia burden averted', fontsize=12, fontweight='bold')
    ax.set_title('Impact Among All Women\n(Population-level)', fontsize=13, fontweight='bold')
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(short_labels, fontsize=9, rotation=45, ha='right')
    ax.set_ylim([0, max(pct_all_list) * 1.2])
    ax.grid(alpha=0.3, ls=':', axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for i, (bar, val) in enumerate(zip(bars, pct_all_list)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(PLOTFOLDER + 'anemia_impact_as_percent_burden.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {PLOTFOLDER}anemia_impact_as_percent_burden.png")
    plt.close()


if __name__ == '__main__':
    print("="*80)
    print("CARE-SEEKING + hIUD SCENARIO ANALYSIS")
    print("="*80)
    print(f"\n9 Scenarios:")
    print(f"  • Counterfactual (status quo throughout)")
    for key, info in SCENARIOS.items():
        print(f"  • {info['label']}")
    print(f"\nPre-2026: All use status quo (10% care, 70% offer, no hIUD)")
    print(f"Post-2026: Switch to intervention parameters")
    print(f"\nRunning {N_SEEDS} seeds per scenario...")
    print(f"Time period: {START}-{STOP}, intervention year: {INTV_YEAR}")

    # Run simulations
    raw = run_all_scenarios()

    # Create time axes
    n_timesteps_monthly = len(raw['counterfactual']['hmb_prev_monthly'][0])
    n_timesteps_annual = len(raw['counterfactual']['hmb_prev_annual'][0])
    years_monthly = np.linspace(START, STOP, n_timesteps_monthly)
    years_annual = np.arange(START, START + n_timesteps_annual)

    # Create plots
    print("\n" + "="*80)
    print("GENERATING PLOTS")
    print("="*80)

    plot_trajectories(raw, years_monthly)
    plot_pct_reduction(raw, years_monthly)
    plot_cumulative_impact(raw, years_annual)
    plot_cumulative_averted_barplot(raw, years_annual)
    calculate_anemia_impact_fraction(raw, years_annual)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nOutputs saved to:")
    print(f"  - Results: {OUTFOLDER}")
    print(f"  - Figures: {PLOTFOLDER}")
